"""
run_all.py - Runs the whole CSE366 project pipeline end to end.

    python run_all.py                       # download from Hugging Face (muzom/CIC-IDS2017)
    python run_all.py --data path/to/folder # use local CSV / parquet files
    python run_all.py --quick               # smaller sample, finishes in a few minutes

Outputs
    results/results.json   every number used in the report
    figures/*.png          every figure used in the report
    models/                trained models used by the Streamlit app (app.py)
    data/demo_*.parquet    small samples so the app works without the full dataset

Experiments
    E1  Standard evaluation (random stratified split): Naive Bayes, MLP, Autoencoder, Q-learning
    E2  Metaheuristic feature selection: Genetic Algorithm vs Simulated Annealing vs Hill Climbing
    E3  Unseen ("zero-day") attacks: leave-one-attack-family-out
    E4  Changing traffic patterns: train Monday-Wednesday, test Thursday-Friday
    E5  Reinforcement-learning analysis: reward penalty, discount factor, unseen-state policy
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import plots
from src.data import (FAMILIES, Preprocessor, capped_sample, load_cicids, stratified_split)
from src.metaheuristics import genetic_algorithm, hill_climbing, simulated_annealing
from src.metrics import binary_report, confusion_matrix, macro_f1, per_class_prf, roc_auc
from src.mlp import MLP
from src.naive_bayes import CategoricalNaiveBayes, GaussianNaiveBayes
from src.rl_agent import ALERT, ALLOW, QLearningAgent, StateEncoder

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="hf", help='"hf" or a local folder with CSV/parquet files')
ap.add_argument("--quick", action="store_true", help="smaller sample and budgets")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

SEED = args.seed
Q = args.quick
CFG = {
    "benign_cap": 60_000 if Q else 250_000,
    "big_attack_cap": 10_000 if Q else 30_000,       # DoS and DDoS are capped, rare families kept whole
    "split": [0.6, 0.2, 0.2],
    "fitness_train": 20_000 if Q else 50_000,
    "fitness_val": 10_000 if Q else 25_000,
    "lambda_size": 0.02,
    "meta_budget": 400 if Q else 1200,
    "meta_seeds": [0, 1] if Q else [0, 1, 2],
    "ga": {"pop_size": 30, "p_crossover": 0.8, "elitism": 2},
    "sa": {"T0": 0.02},
    "hc": {"max_no_improve": 60},
    "q_state_features": 5, "q_bins": 6, "q_ga_budget": 300 if Q else 600,
    "mlp_hidden": [128, 64], "mlp_epochs": 15 if Q else 40, "mlp_lr": 1e-3, "mlp_l2": 1e-5,
    "mlp_batch": 512, "mlp_patience": 5,
    "ae_hidden": [48, 16, 48], "ae_epochs": 12 if Q else 30, "ae_quantile": 0.95,
    "q_episodes": 1000 if Q else 3000, "q_episode_len": 200, "q_alpha": 0.1, "q_gamma": 0.0,
    "q_fn_penalty": 5.0, "q_fp_penalty": 1.0,
    "fold_meta_budget": 300 if Q else 600,
}
for d in ("results", "figures", "models", "data"):
    os.makedirs(d, exist_ok=True)
R = {"config": CFG}
T_START = time.time()


def log(msg):
    print(f"[{time.time() - T_START:7.1f}s] {msg}", flush=True)


def save_results():
    with open("results/results.json", "w") as f:
        json.dump(R, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


# =============================================================================
# Helper functions shared by the experiments
# =============================================================================
def class_weights(y, k=len(FAMILIES)):
    """Moderate inverse-frequency weights  w_c = sqrt(N / (K * n_c))  (absent classes -> 0)."""
    n = np.bincount(y, minlength=k).astype(float)
    w = np.zeros(k)
    present = n > 0
    w[present] = np.sqrt(n.sum() / (present.sum() * n[present]))
    return w


def natural_subsample(idx, n, seed):
    rng = np.random.default_rng(seed)
    return idx if len(idx) <= n else rng.choice(idx, n, replace=False)


def make_nb_fitness(Xtr, ytr, Xva, yva, lam):
    """
    Fitness for feature selection: macro-F1 of (categorical) Naive Bayes on the
    validation flows minus  λ * fraction of features used.
    Because NB multiplies independent per-feature likelihoods, the per-feature log
    tables are computed once; scoring a subset is then just a sum over its rows.
    """
    d = Xtr.shape[1]
    nb = CategoricalNaiveBayes(NB_BINS, NB_ALPHA).fit(Xtr, ytr, n_classes=len(FAMILIES))
    C = nb.feature_contributions(Xva)                  # (d, n_val, k)
    prior = nb.log_prior_.astype(np.float32)
    counts = np.bincount(yva, minlength=len(FAMILIES))
    valid = np.flatnonzero(counts >= 20)   # ignore classes with <20 validation flows (too noisy)

    def fitness(mask):
        cols = np.flatnonzero(mask)
        pred = np.argmax(prior + C[cols].sum(axis=0), axis=1)
        cm = confusion_matrix(yva, pred, len(FAMILIES))
        f1 = per_class_prf(cm)[2][valid].mean()
        return float(f1 - lam * len(cols) / d)
    return fitness


def make_state_fitness(Xtr, ybtr, Xva, ybva, n_bins, fn_penalty, fp_penalty):
    """
    Fitness for choosing the RL agent's state features: build the lookup table that
    Q-learning converges to (alert when P(attack | s) > (1+fp)/(2+fp+fn)) and score its F1.
    """
    enc_all = StateEncoder(n_bins).fit(Xtr)
    Btr = np.stack([np.digitize(Xtr[:, j], e) for j, e in enumerate(enc_all.edges)], 1)
    Bva = np.stack([np.digitize(Xva[:, j], e) for j, e in enumerate(enc_all.edges)], 1)
    radix = np.array(enc_all.radix)
    thr = (1 + fp_penalty) / (2 + fp_penalty + fn_penalty)

    def encode(B, cols):
        s = np.zeros(len(B), dtype=np.int64); mult = 1
        for j in cols:
            s += B[:, j] * mult; mult *= radix[j]
        return s, mult

    def fitness(mask):
        cols = np.flatnonzero(mask)
        s_tr, nS = encode(Btr, cols)
        s_va, _ = encode(Bva, cols)
        n1 = np.bincount(s_tr, weights=ybtr, minlength=nS)
        n = np.bincount(s_tr, minlength=nS)
        p = np.divide(n1, n, out=np.ones(nS), where=n > 0)     # unseen -> alert
        pred = (p[s_va] > thr).astype(int)
        return binary_report(ybva, pred)["f1"]
    return fitness


def train_supervised(X, y, tr, va, cols, name, verbose=False):
    """Train Naive Bayes (on `cols`) and MLP (all features)."""
    out = {}
    t0 = time.time()
    nb = CategoricalNaiveBayes(NB_BINS, NB_ALPHA).fit(X[tr][:, cols], y[tr], n_classes=len(FAMILIES))
    out["nb_time"] = time.time() - t0
    t0 = time.time()
    mlp = MLP([X.shape[1]] + CFG["mlp_hidden"] + [len(FAMILIES)], lr=CFG["mlp_lr"], l2=CFG["mlp_l2"],
              batch_size=CFG["mlp_batch"], epochs=CFG["mlp_epochs"], patience=CFG["mlp_patience"],
              seed=SEED, verbose=verbose)
    mlp.fit(X[tr], y[tr], X[va], y[va], class_weight=class_weights(y[tr]))
    out["mlp_time"] = time.time() - t0
    return nb, mlp, out


def train_autoencoder(X, benign_tr, benign_va, verbose=False):
    d = X.shape[1]
    t0 = time.time()
    ae = MLP([d] + CFG["ae_hidden"] + [d], task="regression", lr=CFG["mlp_lr"], l2=0.0,
             batch_size=CFG["mlp_batch"], epochs=CFG["ae_epochs"], patience=CFG["mlp_patience"],
             seed=SEED, verbose=verbose)
    ae.fit(X[benign_tr], X[benign_tr], X[benign_va], X[benign_va])
    thr = float(np.quantile(ae.reconstruction_error(X[benign_va]), CFG["ae_quantile"]))
    return ae, thr, time.time() - t0


def select_state_features(X, yb, tr, va, seed, budget):
    ftr = natural_subsample(tr, CFG["fitness_train"], seed)
    fva = natural_subsample(va, CFG["fitness_val"], seed + 1)
    fit = make_state_fitness(X[ftr], yb[ftr], X[fva], yb[fva], CFG["q_bins"],
                             CFG["q_fn_penalty"], CFG["q_fp_penalty"])
    res = genetic_algorithm(fit, X.shape[1], budget=budget, pop_size=20,
                            max_features=CFG["q_state_features"], p_on=0.06, seed=seed)
    return np.flatnonzero(res["best_mask"]), res


def train_q_agent(X, yb, tr, qcols, episodes=None, **kw):
    enc = StateEncoder(CFG["q_bins"]).fit(X[tr][:, qcols])
    params = dict(fn_penalty=CFG["q_fn_penalty"], fp_penalty=CFG["q_fp_penalty"],
                  alpha=CFG["q_alpha"], gamma=CFG["q_gamma"], unseen_action=ALERT, seed=SEED)
    params.update(kw)
    agent = QLearningAgent(enc.n_states, **params)
    t0 = time.time()
    agent.train(enc.transform(X[tr][:, qcols]), yb[tr], episodes=episodes or CFG["q_episodes"],
                episode_len=CFG["q_episode_len"])
    return agent, enc, time.time() - t0


def select_nb_features(X, y, tr, va, seed, budget):
    ftr = natural_subsample(tr, CFG["fitness_train"], seed)
    fva = natural_subsample(va, CFG["fitness_val"], seed + 1)
    fit = make_nb_fitness(X[ftr], y[ftr], X[fva], y[fva], CFG["lambda_size"])
    fn, kw = META_ALGS[BEST_ALG]
    res = fn(fit, X.shape[1], budget=budget, seed=seed, **kw)
    return np.flatnonzero(res["best_mask"]), res


def timed(fn):
    t0 = time.time(); out = fn(); return out, time.time() - t0


# =============================================================================
# 0. Data
# =============================================================================
log("Loading CIC-IDS2017 ...")
df = load_cicids(args.data, cache="data/cicids_clean.parquet")
fam_counts = df["Family"].value_counts().reindex(FAMILIES).astype(int).to_dict()
day_table = pd.crosstab(df["Family"], df["Day"]).reindex(columns=["Monday", "Tuesday", "Wednesday",
                                                                  "Thursday", "Friday"], fill_value=0)
R["eda"] = {"rows_clean": int(len(df)), "family_counts": fam_counts,
            "label_counts": df["Label"].value_counts().to_dict(),
            "family_by_day": {f: day_table.loc[f].astype(int).to_dict() for f in FAMILIES}}
plots.class_distribution(fam_counts, "figures/fig1_class_distribution.png")
log(f"Clean rows: {len(df):,}")

# =============================================================================
# 1. Pooled sample for E1, E2, E3, E5
# =============================================================================
caps = {"BENIGN": CFG["benign_cap"], "DoS": CFG["big_attack_cap"], "DDoS": CFG["big_attack_cap"]}
pool = capped_sample(df, caps, default_cap=10**9, seed=SEED)
y = pool["Family"].cat.codes.to_numpy().astype(np.int64)
yb = (y != 0).astype(np.int64)
tr, va, te = stratified_split(y, CFG["split"], seed=SEED)
pre = Preprocessor().fit(pool.iloc[tr])
X = pre.transform(pool)
FEATS = pre.features
d = X.shape[1]
R["pool"] = {"rows": int(len(pool)), "features_used": d, "dropped_constant":
             [f for f in pool.columns[:76] if f not in FEATS],
             "family_counts": pool["Family"].value_counts().reindex(FAMILIES).astype(int).to_dict(),
             "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)}}
log(f"Pooled sample: {len(pool):,} rows, {d} usable features (train/val/test = {len(tr)}/{len(va)}/{len(te)})")

# =============================================================================
# E1a. Naive Bayes design: Gaussian vs discretised, number of bins, smoothing α
#      (chosen on the VALIDATION split, all features)
# =============================================================================
log("E1a: Naive Bayes - bins and smoothing (validation split)")
nb_grid = []
g = GaussianNaiveBayes().fit(X[tr], y[tr])
nb_grid.append({"model": "Gaussian", "bins": None, "alpha": None,
                "val_macro_f1": macro_f1(y[va], g.predict(X[va]), len(FAMILIES))})
for bins in [5, 10, 20, 40]:
    for alpha in [0.001, 0.01, 0.1, 1.0]:
        m = CategoricalNaiveBayes(bins, alpha).fit(X[tr], y[tr], n_classes=len(FAMILIES))
        nb_grid.append({"model": "Categorical", "bins": bins, "alpha": alpha,
                        "val_macro_f1": macro_f1(y[va], m.predict(X[va]), len(FAMILIES))})
best_nb = max([r for r in nb_grid if r["model"] == "Categorical"], key=lambda r: r["val_macro_f1"])
NB_BINS, NB_ALPHA = best_nb["bins"], best_nb["alpha"]
R["E1a_nb_grid"] = nb_grid
R["nb_choice"] = {"bins": NB_BINS, "alpha": NB_ALPHA}
log(f"   Gaussian NB val macro-F1={nb_grid[0]['val_macro_f1']:.4f}; best categorical: bins={NB_BINS}, "
    f"alpha={NB_ALPHA}, val macro-F1={best_nb['val_macro_f1']:.4f}")

# =============================================================================
# E2. Metaheuristic feature selection: GA vs SA vs HC
# =============================================================================
log("E2: feature selection with GA / SA / Hill Climbing")
ftr = natural_subsample(tr, CFG["fitness_train"], SEED)
fva = natural_subsample(va, CFG["fitness_val"], SEED + 1)
nb_fitness = make_nb_fitness(X[ftr], y[ftr], X[fva], y[fva], CFG["lambda_size"])
all_mask = np.ones(d, dtype=np.int8)
R["E2"] = {"fitness_all_features": nb_fitness(all_mask), "runs": {}}
curves = {"GA": [], "SA": [], "Hill Climbing": []}
best_overall = (-np.inf, None, None)
META_ALGS = {"GA": (genetic_algorithm, CFG["ga"]), "SA": (simulated_annealing, CFG["sa"]),
             "Hill Climbing": (hill_climbing, CFG["hc"])}
for alg, (fn, kw) in META_ALGS.items():
    R["E2"]["runs"][alg] = []
    for s in CFG["meta_seeds"]:
        res = fn(nb_fitness, d, budget=CFG["meta_budget"], seed=s, **kw)
        curves[alg].append(np.array(res["curve"]))
        k = int(res["best_mask"].sum())
        R["E2"]["runs"][alg].append({"seed": s, "best_fitness": res["best_fitness"], "n_features": k,
                                     "time_s": res["time"], "unique_evals": res["unique_evals"],
                                     "evals_to_99pct": int(np.argmax(np.array(res["curve"]) >= 0.99 * res["best_fitness"]) + 1),
                                     "features": [FEATS[j] for j in np.flatnonzero(res["best_mask"])]})
        log(f"   {alg:13s} seed={s}: fitness={res['best_fitness']:.4f}  features={k}  ({res['time']:.0f}s)")
        if res["best_fitness"] > best_overall[0]:
            best_overall = (res["best_fitness"], alg, res["best_mask"])
plots.convergence(curves, "figures/fig2_metaheuristic_convergence.png",
                  "Feature selection: best fitness vs. evaluations (Naive Bayes wrapper)")
# The algorithm with the best mean fitness is used downstream; its best run gives
# the "selected features" (SEL_COLS) used by Naive Bayes and the MLP variant.
mean_fit = {a: float(np.mean([r["best_fitness"] for r in R["E2"]["runs"][a]])) for a in META_ALGS}
BEST_ALG = max(mean_fit, key=mean_fit.get)
best_run = max(R["E2"]["runs"][BEST_ALG], key=lambda r: r["best_fitness"])
GA_COLS = np.array([FEATS.index(f) for f in best_run["features"]])
R["E2"]["mean_best_fitness"] = mean_fit
R["E2"]["winner"] = BEST_ALG
R["E2"]["selected_features"] = best_run["features"]
log(f"   winner: {BEST_ALG} (mean fitness {mean_fit[BEST_ALG]:.4f}); {len(GA_COLS)} features selected")

log("E2a: GA population-size sensitivity (same evaluation budget)")
R["E2"]["ga_pop_sensitivity"] = {}
for pop in [15, 30, 60]:
    if pop == CFG["ga"]["pop_size"]:
        vals = [r["best_fitness"] for r in R["E2"]["runs"]["GA"]]
    else:
        vals = [genetic_algorithm(nb_fitness, d, budget=CFG["meta_budget"], seed=s_,
                                  **{**CFG["ga"], "pop_size": pop})["best_fitness"] for s_ in CFG["meta_seeds"]]
    R["E2"]["ga_pop_sensitivity"][pop] = {"mean": float(np.mean(vals)), "runs": vals,
                                         "generations": CFG["meta_budget"] // pop}
    log(f"   GA pop={pop}: mean best fitness={np.mean(vals):.4f}")

log("E2b: GA chooses the Q-learning agent's state features (max 5)")
Q_COLS, qres = select_state_features(X, yb, tr, va, SEED, CFG["q_ga_budget"])
R["E2"]["q_state_features"] = [FEATS[j] for j in Q_COLS]
R["E2"]["q_state_fitness_f1"] = qres["best_fitness"]
log(f"   Q state features: {R['E2']['q_state_features']}  (lookup F1={qres['best_fitness']:.4f})")
save_results()

# =============================================================================
# E1. Standard evaluation on a random stratified split
# =============================================================================
log("E1: training models on the pooled training split")
E1 = {"models": {}}
t0 = time.time(); nb_gauss = GaussianNaiveBayes().fit(X[tr], y[tr]); nb_gauss_t = time.time() - t0
t0 = time.time(); nb_all = CategoricalNaiveBayes(NB_BINS, NB_ALPHA).fit(X[tr], y[tr], len(FAMILIES)); nb_all_t = time.time() - t0
t0 = time.time()
nb_ga = CategoricalNaiveBayes(NB_BINS, NB_ALPHA).fit(X[tr][:, GA_COLS], y[tr], len(FAMILIES))
nb_ga_t = time.time() - t0
log("   MLP (all features)")
t0 = time.time()
mlp_all = MLP([d] + CFG["mlp_hidden"] + [len(FAMILIES)], lr=CFG["mlp_lr"], l2=CFG["mlp_l2"],
              batch_size=CFG["mlp_batch"], epochs=CFG["mlp_epochs"], patience=CFG["mlp_patience"], seed=SEED)
mlp_all.fit(X[tr], y[tr], X[va], y[va], class_weight=class_weights(y[tr])); mlp_all_t = time.time() - t0
log("   MLP (selected features)")
t0 = time.time()
mlp_ga = MLP([len(GA_COLS)] + CFG["mlp_hidden"] + [len(FAMILIES)], lr=CFG["mlp_lr"], l2=CFG["mlp_l2"],
             batch_size=CFG["mlp_batch"], epochs=CFG["mlp_epochs"], patience=CFG["mlp_patience"],
             seed=SEED, verbose=False)
mlp_ga.fit(X[tr][:, GA_COLS], y[tr], X[va][:, GA_COLS], y[va], class_weight=class_weights(y[tr]))
mlp_ga_t = time.time() - t0
log("   Autoencoder (benign traffic only)")
btr, bva = tr[y[tr] == 0], va[y[va] == 0]
ae, ae_thr, ae_t = train_autoencoder(X, btr, bva, verbose=True)
log("   Q-learning agent")
agent, enc, q_t = train_q_agent(X, yb, tr, Q_COLS)
plots.loss_curve(mlp_all.history, "figures/fig3_mlp_loss.png")
plots.rl_learning_curve(agent.history["episode_reward"], agent.history["episode_epsilon"],
                        "figures/fig8_rl_learning_curve.png")

Xte = X[te]
def per_100k(sec, n): return sec / n * 100_000

multiclass = {}
for name, model, cols, ttrain in [("Gaussian Naive Bayes (all features)", nb_gauss, None, nb_gauss_t),
                                  ("Naive Bayes (all features)", nb_all, None, nb_all_t),
                                  ("Naive Bayes (selected features)", nb_ga, GA_COLS, nb_ga_t),
                                  ("MLP (all features)", mlp_all, None, mlp_all_t),
                                  ("MLP (selected features)", mlp_ga, GA_COLS, mlp_ga_t)]:
    Xm = Xte if cols is None else Xte[:, cols]
    proba, tinf = timed(lambda: model.predict_proba(Xm))
    pred = np.argmax(proba, 1) if isinstance(model, MLP) else model.classes_[np.argmax(proba, 1)]
    cm = confusion_matrix(y[te], pred, len(FAMILIES))
    p, r_, f = per_class_prf(cm)
    b = binary_report(yb[te], (pred != 0).astype(int))
    b["auc"] = roc_auc(yb[te], 1 - proba[:, 0])
    multiclass[name] = {"accuracy": float(np.trace(cm) / cm.sum()), "macro_f1": macro_f1(y[te], pred, len(FAMILIES)),
                        "per_class": {FAMILIES[i]: {"precision": p[i], "recall": r_[i], "f1": f[i],
                                                    "support": int(cm[i].sum())} for i in range(len(FAMILIES))},
                        "confusion": cm.tolist(), "binary": b, "train_time_s": ttrain,
                        "infer_s_per_100k": per_100k(tinf, len(te)),
                        "n_features": int(d if cols is None else len(cols))}
    log(f"   {name:28s} acc={multiclass[name]['accuracy']:.4f} macroF1={multiclass[name]['macro_f1']:.4f} "
        f"| binary F1={b['f1']:.4f} recall={b['recall']:.4f} FPR={b['fpr']:.4f}")
E1["multiclass"] = multiclass
plots.confusion(np.array(multiclass["MLP (all features)"]["confusion"]), FAMILIES,
                "figures/fig4_confusion_mlp.png", "MLP (all features) - row-normalised confusion matrix")
plots.confusion(np.array(multiclass["Naive Bayes (selected features)"]["confusion"]), FAMILIES,
                "figures/fig5_confusion_nb_sel.png", "Naive Bayes (selected features) - row-normalised confusion matrix")

err_te, tinf = timed(lambda: ae.reconstruction_error(Xte))
b = binary_report(yb[te], (err_te > ae_thr).astype(int)); b["auc"] = roc_auc(yb[te], err_te)
E1["autoencoder"] = {"binary": b, "threshold": ae_thr, "train_time_s": ae_t,
                     "infer_s_per_100k": per_100k(tinf, len(te)), "epochs_run": len(ae.history["val_loss"]),
                     "recall_per_family": {FAMILIES[c]: float((err_te[y[te] == c] > ae_thr).mean())
                                           for c in range(1, len(FAMILIES)) if (y[te] == c).any()}}
err_va_benign = ae.reconstruction_error(X[bva])
E1["autoencoder"]["operating_points"] = []
for q in [0.90, 0.95, 0.98, 0.99, 0.995]:
    th = float(np.quantile(err_va_benign, q))
    bb = binary_report(yb[te], (err_te > th).astype(int))
    E1["autoencoder"]["operating_points"].append({"benign_quantile": q, "threshold": th, "recall": bb["recall"],
                                                  "fpr": bb["fpr"], "precision": bb["precision"], "f1": bb["f1"]})
plots.ae_hist({FAMILIES[c]: err_te[y[te] == c] for c in range(7) if (y[te] == c).sum() > 50}, ae_thr,
              "figures/fig7_autoencoder_errors.png")
s_te = enc.transform(Xte[:, Q_COLS])
qpred, tinf = timed(lambda: agent.predict(s_te))
b = binary_report(yb[te], qpred); b["auc"] = roc_auc(yb[te], agent.score(s_te))
E1["q_agent"] = {"binary": b, "train_time_s": q_t, "infer_s_per_100k": per_100k(tinf, len(te)),
                 "n_states": int(enc.n_states), "states_visited": int((agent.visits > 0).sum()),
                 "test_unseen_state_fraction": float((agent.visits[s_te] == 0).mean()),
                 "recall_per_family": {FAMILIES[c]: float(qpred[y[te] == c].mean())
                                       for c in range(1, len(FAMILIES)) if (y[te] == c).any()},
                 "final_avg_reward": float(np.mean(agent.history["episode_reward"][-100:]))}
mlp_te_attack = (np.argmax(mlp_all.predict_proba(Xte), 1) != 0)
hyb = (mlp_te_attack | (err_te > ae_thr)).astype(int)
E1["hybrid"] = {"binary": binary_report(yb[te], hyb),
                "recall_per_family": {FAMILIES[c]: float(hyb[y[te] == c].mean())
                                      for c in range(1, len(FAMILIES)) if (y[te] == c).any()}}
E1["mlp_recall_per_family"] = {FAMILIES[c]: float(mlp_te_attack[y[te] == c].mean())
                               for c in range(1, len(FAMILIES)) if (y[te] == c).any()}
E1["majority_baseline"] = binary_report(yb[te], np.zeros(len(te), dtype=int))
E1["majority_baseline"]["accuracy_multiclass"] = float((y[te] == 0).mean())
E1["mlp_epochs_run"] = len(mlp_all.history["val_loss"])
E1["mlp_history"] = mlp_all.history
for nm, key in [("Autoencoder", "autoencoder"), ("Q-learning agent", "q_agent"), ("Hybrid MLP+AE", "hybrid")]:
    bb = E1[key]["binary"]
    log(f"   {nm:28s} binary F1={bb['f1']:.4f} recall={bb['recall']:.4f} FPR={bb['fpr']:.4f}")
R["E1"] = E1
save_results()

# ---- save models + demo data for the Streamlit app --------------------------------------------
nb_ga.to_dict()
with open("models/preprocessor.json", "w") as f: json.dump(pre.to_dict(), f)
with open("models/naive_bayes.json", "w") as f:
    json.dump({**nb_ga.to_dict(), "features": [FEATS[j] for j in GA_COLS]}, f)
mlp_all.save("models/mlp_all.npz")
ae.save("models/autoencoder.npz")
agent.save("models/q_agent.npz")
with open("models/meta.json", "w") as f:
    json.dump({"families": FAMILIES, "features": FEATS, "selected_features": [FEATS[j] for j in GA_COLS], "selected_by": BEST_ALG,
               "q_features": [FEATS[j] for j in Q_COLS], "ae_threshold": ae_thr,
               "encoder": enc.to_dict(), "cfg": CFG}, f)
rng = np.random.default_rng(SEED)
demo_idx = np.concatenate([rng.choice(te[y[te] == c], min(2000 if c == 0 else 300, (y[te] == c).sum()),
                                      replace=False) for c in range(len(FAMILIES)) if (y[te] == c).any()])
pool.iloc[demo_idx].reset_index(drop=True).to_parquet("data/demo_flows.parquet", index=False)
np.savez_compressed("data/demo_q_train.npz", states=enc.transform(X[tr][:, Q_COLS]), labels=yb[tr],
                    test_states=s_te, test_labels=yb[te], test_family=y[te])
gtr = natural_subsample(tr, 8000, SEED + 7); gva = natural_subsample(va, 4000, SEED + 8)
np.savez_compressed("data/demo_ga.npz", Xtr=X[gtr], ytr=y[gtr], Xva=X[gva], yva=y[gva],
                    features=np.array(FEATS))
log("Saved models and demo data")

# =============================================================================
# E5. Reinforcement-learning analysis
# =============================================================================
log("E5: RL ablations")
E5 = {"fn_penalty": [], "gamma": [], "unseen": []}
s_tr = enc.transform(X[tr][:, Q_COLS])
ep_abl = max(500, CFG["q_episodes"] * 2 // 3)
for P in [1, 2, 5, 10, 20]:
    a = QLearningAgent(enc.n_states, fn_penalty=P, alpha=CFG["q_alpha"], gamma=0.0, seed=SEED)
    a.train(s_tr, yb[tr], episodes=ep_abl, episode_len=CFG["q_episode_len"])
    bb = binary_report(yb[te], a.predict(s_te)); bb["penalty"] = P
    E5["fn_penalty"].append(bb)
    log(f"   FN penalty {P:2d}: recall={bb['recall']:.4f} FPR={bb['fpr']:.4f} F1={bb['f1']:.4f}")
for g in [0.0, 0.5, 0.9]:
    a = QLearningAgent(enc.n_states, fn_penalty=CFG["q_fn_penalty"], alpha=CFG["q_alpha"], gamma=g, seed=SEED)
    a.train(s_tr, yb[tr], episodes=ep_abl, episode_len=CFG["q_episode_len"])
    bb = binary_report(yb[te], a.predict(s_te)); bb["gamma"] = g
    pol_agree = float((a.policy()[agent.visits > 0] == agent.policy()[agent.visits > 0]).mean())
    bb["policy_agreement_with_gamma0"] = pol_agree
    E5["gamma"].append(bb)
    log(f"   gamma {g}: recall={bb['recall']:.4f} FPR={bb['fpr']:.4f} F1={bb['f1']:.4f} agree={pol_agree:.3f}")
for ua, nm in [(ALERT, "ALERT"), (ALLOW, "ALLOW")]:
    a = QLearningAgent.load("models/q_agent.npz"); a.unseen_action = ua
    bb = binary_report(yb[te], a.predict(s_te)); bb["unseen_action"] = nm
    E5["unseen"].append(bb)
plots.tradeoff([r["penalty"] for r in E5["fn_penalty"]], [r["recall"] for r in E5["fn_penalty"]],
               [r["fpr"] for r in E5["fn_penalty"]], "figures/fig9_rl_penalty_tradeoff.png",
               "Missed-attack penalty P (reward for FN = -P)",
               "Changing the reward changes the learned policy")
R["E5"] = E5
save_results()

# =============================================================================
# E3. Unseen attacks: leave-one-family-out
# =============================================================================
log("E3: leave-one-attack-family-out")
E3 = {}
held_out = ["DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot"]
for F in held_out:
    c = FAMILIES.index(F)
    trF, vaF = tr[y[tr] != c], va[y[va] != c]
    preF = Preprocessor().fit(pool.iloc[trF])
    XF = preF.transform(pool)
    colsF, _ = select_nb_features(XF, y, trF, vaF, SEED, CFG["fold_meta_budget"])
    nbF, mlpF, _ = train_supervised(XF, y, trF, vaF, colsF, F)
    aeF, thrF, _ = train_autoencoder(XF, trF[y[trF] == 0], vaF[y[vaF] == 0])
    qcolsF, _ = select_state_features(XF, yb, trF, vaF, SEED, CFG["fold_meta_budget"] // 2)
    agF, encF, _ = train_q_agent(XF, yb, trF, qcolsF, episodes=ep_abl)
    unseen_rows = np.flatnonzero(y == c)
    ben_te = te[y[te] == 0]
    res = {}
    for name, fn in [("Naive Bayes", lambda Z: (nbF.predict(Z[:, colsF]) != 0).astype(int)),
                     ("MLP", lambda Z: (mlpF.predict(Z) != 0).astype(int)),
                     ("Autoencoder", lambda Z: (aeF.reconstruction_error(Z) > thrF).astype(int)),
                     ("Q-learning agent", lambda Z: agF.predict(encF.transform(Z[:, qcolsF])))]:
        res[name] = {"recall_unseen": float(fn(XF[unseen_rows]).mean()),
                     "fpr": float(fn(XF[ben_te]).mean())}
    hyb = lambda Z: ((mlpF.predict(Z) != 0) | (aeF.reconstruction_error(Z) > thrF)).astype(int)
    res["Hybrid (MLP + AE)"] = {"recall_unseen": float(hyb(XF[unseen_rows]).mean()), "fpr": float(hyb(XF[ben_te]).mean())}
    res["seen_reference"] = {
        "Naive Bayes": multiclass["Naive Bayes (selected features)"]["per_class"][F]["recall"],
        "MLP": multiclass["MLP (all features)"]["per_class"][F]["recall"]}
    # for the binary view of the seen reference, use "predicted as any attack"
    seen_rows = te[y[te] == c]
    res["seen_reference_binary"] = {
        "Naive Bayes": float((nb_ga.predict(X[seen_rows][:, GA_COLS]) != 0).mean()),
        "MLP": float((mlp_all.predict(X[seen_rows]) != 0).mean()),
        "Autoencoder": float((ae.reconstruction_error(X[seen_rows]) > ae_thr).mean()),
        "Q-learning agent": float(agent.predict(enc.transform(X[seen_rows][:, Q_COLS])).mean())}
    res["n_unseen"] = int(len(unseen_rows))
    E3[F] = res
    log("   held-out %-10s " % F + "  ".join(f"{m}: {res[m]['recall_unseen']:.3f}" for m in
                                               ["Naive Bayes", "MLP", "Autoencoder", "Q-learning agent"]))
    R["E3"] = E3
    save_results()
models4 = ["Naive Bayes", "MLP", "Autoencoder", "Q-learning agent"]
models5 = models4 + ["Hybrid (MLP + AE)"]
plots.grouped_bars(held_out, {m: [E3[F][m]["recall_unseen"] for F in held_out] for m in models5},
                   "figures/fig6_unseen_attacks.png",
                   "Detection rate on an attack family that was never seen in training",
                   "Detection rate (recall)")

# =============================================================================
# E4. Changing traffic patterns: Monday-Wednesday -> Thursday-Friday
# =============================================================================
log("E4: temporal evaluation (train Mon-Wed, test Thu-Fri)")
A = capped_sample(df[df["Day"].isin(["Monday", "Tuesday", "Wednesday"])], caps, 10**9, seed=SEED)
B = capped_sample(df[df["Day"].isin(["Thursday", "Friday"])],
                  {"BENIGN": CFG["benign_cap"] * 3 // 5, "DDoS": CFG["big_attack_cap"]}, 10**9, seed=SEED)
yA = A["Family"].cat.codes.to_numpy().astype(np.int64); ybA = (yA != 0).astype(np.int64)
yB = B["Family"].cat.codes.to_numpy().astype(np.int64); ybB = (yB != 0).astype(np.int64)
trA, vaA, teA = stratified_split(yA, CFG["split"], seed=SEED)
preA = Preprocessor().fit(A.iloc[trA])
XA, XB = preA.transform(A), preA.transform(B)
colsA, _ = select_nb_features(XA, yA, trA, vaA, SEED, CFG["fold_meta_budget"])
nbA, mlpA, _ = train_supervised(XA, yA, trA, vaA, colsA, "temporal")
aeA, thrA, _ = train_autoencoder(XA, trA[yA[trA] == 0], vaA[yA[vaA] == 0])
qcolsA, _ = select_state_features(XA, ybA, trA, vaA, SEED, CFG["fold_meta_budget"] // 2)
agA, encA, _ = train_q_agent(XA, ybA, trA, qcolsA)
E4 = {"train_counts": A["Family"].value_counts().reindex(FAMILIES).astype(int).to_dict(),
      "test_counts": B["Family"].value_counts().reindex(FAMILIES).astype(int).to_dict(), "models": {}}
scorers = {
    "Naive Bayes": (lambda Z: (nbA.predict(Z[:, colsA]) != 0).astype(int),
                    lambda Z: 1 - nbA.predict_proba(Z[:, colsA])[:, 0]),
    "MLP": (lambda Z: (mlpA.predict(Z) != 0).astype(int), lambda Z: 1 - mlpA.predict_proba(Z)[:, 0]),
    "Autoencoder": (lambda Z: (aeA.reconstruction_error(Z) > thrA).astype(int), aeA.reconstruction_error),
    "Q-learning agent": (lambda Z: agA.predict(encA.transform(Z[:, qcolsA])),
                         lambda Z: agA.score(encA.transform(Z[:, qcolsA]))),
    "Hybrid (MLP + AE)": (lambda Z: ((mlpA.predict(Z) != 0) | (aeA.reconstruction_error(Z) > thrA)).astype(int),
                          None),
}
for m, (pf, sf) in scorers.items():
    same = binary_report(ybA[teA], pf(XA[teA]))
    pB = pf(XB)
    later = binary_report(ybB, pB)
    if sf is not None:
        same["auc"] = roc_auc(ybA[teA], sf(XA[teA])); later["auc"] = roc_auc(ybB, sf(XB))
    later["recall_per_family"] = {FAMILIES[c]: float(pB[yB == c].mean()) for c in range(1, len(FAMILIES))
                                  if (yB == c).any()}
    E4["models"][m] = {"same_period": same, "later_days": later}
    log(f"   {m:17s} same-period F1={same['f1']:.3f} FPR={same['fpr']:.4f} | Thu-Fri F1={later['f1']:.3f} "
        f"recall={later['recall']:.3f} FPR={later['fpr']:.4f}")
R["E4"] = E4
plots.temporal_panels(models5, [E4["models"][m]["same_period"]["f1"] for m in models5],
                      [E4["models"][m]["later_days"]["f1"] for m in models5],
                      [E4["models"][m]["same_period"]["fpr"] for m in models5],
                      [E4["models"][m]["later_days"]["fpr"] for m in models5], "figures/fig10_temporal.png")
save_results()

# =============================================================================
# E1r. Repeated runs: 5 different random splits, everything retrained (robustness)
# =============================================================================
log("E1r: repeated runs over 5 random splits")
rep = {m: [] for m in ["Naive Bayes", "MLP", "Autoencoder", "Q-learning agent", "Hybrid (MLP + AE)"]}
rep_macro = {"Naive Bayes": [], "MLP": []}
for s_ in ([SEED + i for i in range(5)] if not Q else [SEED, SEED + 1]):
    trS, vaS, teS = stratified_split(y, CFG["split"], seed=s_)
    XS = Preprocessor().fit(pool.iloc[trS]).transform(pool)
    colsS, _ = select_nb_features(XS, y, trS, vaS, s_, CFG["meta_budget"])
    nbS, mlpS, _ = train_supervised(XS, y, trS, vaS, colsS, "rep")
    aeS, thrS, _ = train_autoencoder(XS, trS[y[trS] == 0], vaS[y[vaS] == 0])
    qcS, _ = select_state_features(XS, yb, trS, vaS, s_, CFG["q_ga_budget"])
    agS, encS, _ = train_q_agent(XS, yb, trS, qcS)
    Z = XS[teS]
    pn = nbS.predict(Z[:, colsS]); pm = mlpS.predict(Z); ea = aeS.reconstruction_error(Z) > thrS
    rep_macro["Naive Bayes"].append(macro_f1(y[teS], pn, len(FAMILIES)))
    rep_macro["MLP"].append(macro_f1(y[teS], pm, len(FAMILIES)))
    for m, p in [("Naive Bayes", pn != 0), ("MLP", pm != 0), ("Autoencoder", ea),
                 ("Q-learning agent", agS.predict(encS.transform(Z[:, qcS])) == 1),
                 ("Hybrid (MLP + AE)", (pm != 0) | ea)]:
        rep[m].append(binary_report(yb[teS], p.astype(int)))
    log(f"   split seed {s_}: MLP F1={rep['MLP'][-1]['f1']:.4f}  NB F1={rep['Naive Bayes'][-1]['f1']:.4f}")
R["E1r"] = {m: {k: {"mean": float(np.mean([r[k] for r in v])), "std": float(np.std([r[k] for r in v]))}
                for k in ["precision", "recall", "f1", "fpr", "accuracy"]} for m, v in rep.items()}
R["E1r_macro_f1"] = {m: {"mean": float(np.mean(v)), "std": float(np.std(v))} for m, v in rep_macro.items()}
R["E1r_n_runs"] = len(rep_macro["MLP"])
R["total_runtime_s"] = time.time() - T_START
save_results()
log("Done. Results in results/results.json, figures in figures/")
