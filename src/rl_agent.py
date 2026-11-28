"""
rl_agent.py - A tabular Q-learning intrusion-response agent
(course topics: Reinforcement Learning I & II - MDP, Q-learning, ε-greedy).

MDP formulation
---------------
State  s : the current network flow, described by k important features
           (chosen by the Genetic Algorithm), each discretised into quantile bins.
           s = (bin_1, ..., bin_k)  ->  encoded as one integer index.
Action a : 0 = ALLOW the flow, 1 = ALERT (raise an intrusion alarm).
Reward r : given by the analyst / ground truth after the decision
                        ALLOW        ALERT
           benign flow   +1 (TN)     -1 (FP, false alarm)
           attack flow   -P (FN)     +1 (TP)
           P (the missed-attack penalty) is > 1 because a missed intrusion is far
           more costly than a false alarm. Changing P changes the learned policy.
Transition: the next state is the next flow arriving on the network.

Q-learning update (off-policy temporal-difference learning, Bellman equation):
    Q(s,a) <- Q(s,a) + α [ r + γ max_a' Q(s',a') - Q(s,a) ]

Exploration: ε-greedy - with probability ε take a random action, otherwise the
action with the largest Q value. ε decays from ε_start to ε_end during training.

Note: in this environment the next flow does not depend on the agent's action,
so the γ max Q(s',·) term adds (in expectation) the same value to both actions.
The greedy policy therefore depends mainly on the immediate reward (this is the
"contextual bandit" special case of an MDP). We keep γ as a parameter and test
its effect experimentally.
"""
import numpy as np

ALLOW, ALERT = 0, 1


class StateEncoder:
    """Discretise k continuous features into quantile bins -> one integer state."""

    def __init__(self, n_bins=6):
        self.n_bins = n_bins
        self.edges = []
        self.radix = []

    def fit(self, X):
        self.edges, self.radix = [], []
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        for j in range(X.shape[1]):
            e = np.unique(np.quantile(X[:, j], qs))
            self.edges.append(e)
            self.radix.append(len(e) + 1)
        self.n_states = int(np.prod(self.radix))
        return self

    def transform(self, X):
        s = np.zeros(len(X), dtype=np.int64)
        mult = 1
        for j, (e, r) in enumerate(zip(self.edges, self.radix)):
            s += np.digitize(X[:, j], e) * mult
            mult *= r
        return s

    def to_dict(self):
        return {"n_bins": self.n_bins, "edges": [e.tolist() for e in self.edges],
                "radix": self.radix}

    @classmethod
    def from_dict(cls, d):
        enc = cls(d["n_bins"])
        enc.edges = [np.array(e) for e in d["edges"]]
        enc.radix = d["radix"]
        enc.n_states = int(np.prod(enc.radix))
        return enc


class QLearningAgent:
    def __init__(self, n_states, fn_penalty=5.0, fp_penalty=1.0, alpha=0.1, gamma=0.0,
                 eps_start=1.0, eps_end=0.05, unseen_action=ALERT, seed=0):
        self.n_states = n_states
        self.Q = np.zeros((n_states, 2))
        self.visits = np.zeros(n_states, dtype=np.int64)
        self.alpha, self.gamma = alpha, gamma
        self.eps_start, self.eps_end = eps_start, eps_end
        self.unseen_action = unseen_action
        self.rng = np.random.default_rng(seed)
        # R[true_label, action]
        self.R = np.array([[+1.0, -fp_penalty],
                           [-fn_penalty, +1.0]])
        self.history = {"episode_reward": [], "episode_epsilon": []}

    def act(self, s, eps):
        if self.rng.random() < eps:
            return int(self.rng.integers(2))
        q = self.Q[s]
        return int(np.argmax(q)) if q[0] != q[1] else int(self.rng.integers(2))

    def train(self, states, labels, episodes=3000, episode_len=200):
        """states: int state index per training flow; labels: 0 benign / 1 attack."""
        n = len(states)
        Q, R, V = self.Q, self.R, self.visits
        alpha, gamma = self.alpha, self.gamma
        rng = self.rng
        for ep in range(episodes):
            # linear ε decay over the first 80 % of episodes
            frac = min(1.0, ep / (0.8 * episodes))
            eps = self.eps_start + frac * (self.eps_end - self.eps_start)
            idx = rng.integers(0, n, episode_len + 1)     # flows arriving in this episode
            S, Y = states[idx], labels[idx]
            explore = rng.random(episode_len) < eps
            rand_a = rng.integers(0, 2, episode_len)
            total = 0.0
            for t in range(episode_len):
                s = S[t]
                if explore[t]:
                    a = rand_a[t]
                else:
                    q0, q1 = Q[s, 0], Q[s, 1]
                    a = (1 if q1 > q0 else 0) if q0 != q1 else rand_a[t]
                r = R[Y[t], a]
                total += r
                if t < episode_len - 1:
                    target = r + gamma * max(Q[S[t + 1], 0], Q[S[t + 1], 1])
                else:
                    target = r                                # terminal step
                Q[s, a] += alpha * (target - Q[s, a])
                V[s] += 1
            self.history["episode_reward"].append(total / episode_len)
            self.history["episode_epsilon"].append(eps)
        return self

    def policy(self):
        """Greedy action per state (unvisited states -> unseen_action)."""
        p = np.argmax(self.Q, axis=1)
        p[self.visits == 0] = self.unseen_action
        return p

    def predict(self, states):
        return self.policy()[states]

    def score(self, states):
        """Continuous 'attack score' = Q(s,ALERT) - Q(s,ALLOW) (for ROC-style plots)."""
        sc = self.Q[states, 1] - self.Q[states, 0]
        sc[self.visits[states] == 0] = np.inf if self.unseen_action == ALERT else -np.inf
        return sc

    def save(self, path):
        np.savez_compressed(path, Q=self.Q, visits=self.visits, R=self.R,
                            unseen_action=self.unseen_action)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        a = cls(d["Q"].shape[0], unseen_action=int(d["unseen_action"]))
        a.Q, a.visits, a.R = d["Q"], d["visits"], d["R"]
        return a
