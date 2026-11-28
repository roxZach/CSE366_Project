"""
metaheuristics.py - Feature selection as an optimisation problem
(course topics: Metaheuristics I-III - Hill Climbing, Genetic Algorithm,
Simulated Annealing).

Search space : every binary mask m ∈ {0,1}^d   (m_j = 1  -> feature j is used)
               |space| = 2^d  (2^76 ≈ 7.6e22, far too large for exhaustive search)
Objective    : fitness(m) = F1_macro(model trained on features m, validation set)
                            - λ * (number of selected features / d)
               The λ term rewards smaller, cheaper feature sets.

All three algorithms get the same budget of fitness evaluations so their
convergence can be compared fairly.
"""
import math
import time

import numpy as np


class FitnessCounter:
    """Wraps a fitness function: caches results and records best-so-far curve."""

    def __init__(self, fn, budget):
        self.fn, self.budget = fn, budget
        self.cache = {}
        self.evals = 0
        self.best = -np.inf
        self.best_mask = None
        self.curve = []          # best-so-far fitness after each evaluation

    def __call__(self, mask):
        key = mask.tobytes()
        if key not in self.cache:
            self.cache[key] = self.fn(mask)
        f = self.cache[key]
        self.evals += 1
        if f > self.best:
            self.best, self.best_mask = f, mask.copy()
        self.curve.append(self.best)
        return f

    @property
    def exhausted(self):
        return self.evals >= self.budget


def _repair(mask, rng, max_features=None):
    """Make sure a mask is valid: at least 1 and at most max_features genes on."""
    if mask.sum() == 0:
        mask[rng.integers(len(mask))] = 1
    if max_features is not None and mask.sum() > max_features:
        on = np.flatnonzero(mask)
        mask[rng.choice(on, len(on) - max_features, replace=False)] = 0
    return mask


def _random_mask(d, rng, p_on=0.5, max_features=None):
    return _repair((rng.random(d) < p_on).astype(np.int8), rng, max_features)


# ---------------------------------------------------------------------------
# Genetic Algorithm
# ---------------------------------------------------------------------------
def genetic_algorithm(fitness, d, budget=1200, pop_size=30, p_crossover=0.8,
                      p_mutation=None, elitism=2, max_features=None, p_on=0.5, seed=0):
    """
    Encoding  : chromosome = binary mask of length d
    Selection : fitness-proportionate (roulette wheel)
    Crossover : two-point crossover with probability p_crossover
    Mutation  : independent bit-flip with probability p_mutation (default 1/d)
    Elitism   : the best `elitism` chromosomes are copied unchanged
    """
    rng = np.random.default_rng(seed)
    p_mutation = p_mutation or 1.0 / d
    F = FitnessCounter(fitness, budget)
    pop = np.array([_random_mask(d, rng, p_on, max_features) for _ in range(pop_size)])
    fit = np.array([F(m) for m in pop])
    gen_best, gen_mean = [fit.max()], [fit.mean()]
    t0 = time.time()
    while not F.exhausted:
        # --- roulette-wheel selection (shift so all weights are positive)
        w = fit - fit.min() + 1e-6
        probs = w / w.sum()
        elite = pop[np.argsort(fit)[-elitism:]]
        children = [e.copy() for e in elite]
        while len(children) < pop_size:
            p1, p2 = pop[rng.choice(pop_size, 2, p=probs)]
            c1, c2 = p1.copy(), p2.copy()
            if rng.random() < p_crossover:                 # two-point crossover
                a, b = sorted(rng.choice(np.arange(1, d), 2, replace=False))
                c1[a:b], c2[a:b] = p2[a:b], p1[a:b]
            for c in (c1, c2):                             # bit-flip mutation
                flip = rng.random(d) < p_mutation
                c[flip] = 1 - c[flip]
                children.append(_repair(c, rng, max_features))
        pop = np.array(children[:pop_size])
        fit = np.array([F(m) for m in pop])
        gen_best.append(fit.max()); gen_mean.append(fit.mean())
    return {"best_mask": F.best_mask, "best_fitness": F.best, "curve": F.curve,
            "gen_best": gen_best, "gen_mean": gen_mean, "time": time.time() - t0,
            "unique_evals": len(F.cache)}


# ---------------------------------------------------------------------------
# Simulated Annealing
# ---------------------------------------------------------------------------
def simulated_annealing(fitness, d, budget=1200, T0=0.02, alpha=None,
                        max_features=None, p_on=0.5, seed=0):
    """
    Neighbour  : flip one random bit of the current mask
    Acceptance : always accept a better neighbour; accept a worse one with
                 probability  P = exp(ΔE / T)   (ΔE < 0)
    Cooling    : geometric  T_{k+1} = alpha * T_k
                 (alpha chosen so that T falls to ~T0/1000 by the end of the budget)
    """
    rng = np.random.default_rng(seed)
    alpha = alpha or (1e-3) ** (1.0 / budget)
    F = FitnessCounter(fitness, budget)
    cur = _random_mask(d, rng, p_on, max_features)
    f_cur = F(cur)
    T = T0
    temps, accepted_worse = [], 0
    t0 = time.time()
    while not F.exhausted:
        nb = cur.copy()
        j = rng.integers(d)
        nb[j] = 1 - nb[j]
        nb = _repair(nb, rng, max_features)
        f_nb = F(nb)
        dE = f_nb - f_cur
        if dE >= 0 or rng.random() < math.exp(dE / max(T, 1e-12)):
            if dE < 0:
                accepted_worse += 1
            cur, f_cur = nb, f_nb
        T *= alpha
        temps.append(T)
    return {"best_mask": F.best_mask, "best_fitness": F.best, "curve": F.curve,
            "temps": temps, "accepted_worse": accepted_worse,
            "time": time.time() - t0, "unique_evals": len(F.cache)}


# ---------------------------------------------------------------------------
# Random-restart stochastic Hill Climbing
# ---------------------------------------------------------------------------
def hill_climbing(fitness, d, budget=1200, max_no_improve=60, max_features=None,
                  p_on=0.5, seed=0):
    """
    Stochastic hill climbing: try a random one-bit-flip neighbour and move only if
    it is strictly better. If no improvement is found for `max_no_improve` tries
    we assume a local maximum / plateau and restart from a new random mask.
    """
    rng = np.random.default_rng(seed)
    F = FitnessCounter(fitness, budget)
    restarts = 0
    t0 = time.time()
    while not F.exhausted:
        cur = _random_mask(d, rng, p_on, max_features)
        f_cur = F(cur)
        stall = 0
        while stall < max_no_improve and not F.exhausted:
            nb = cur.copy()
            j = rng.integers(d)
            nb[j] = 1 - nb[j]
            nb = _repair(nb, rng, max_features)
            f_nb = F(nb)
            if f_nb > f_cur:
                cur, f_cur, stall = nb, f_nb, 0
            else:
                stall += 1
        restarts += 1
    return {"best_mask": F.best_mask, "best_fitness": F.best, "curve": F.curve,
            "restarts": restarts, "time": time.time() - t0, "unique_evals": len(F.cache)}
