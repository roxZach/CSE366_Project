"""
naive_bayes.py - Gaussian Naive Bayes written from scratch (course topic:
Reasoning with Uncertainty / Naive Bayes classifier).

Bayes' rule with the "naive" conditional-independence assumption:

    P(c | x1..xd)  ∝  P(c) * Π_j P(x_j | c)

Each P(x_j | c) is modelled as a 1-D Gaussian N(mu_cj, var_cj).
We work in log space to avoid numerical underflow:

    log P(c | x) = log P(c) + Σ_j [ -0.5*log(2π var_cj) - (x_j - mu_cj)^2 / (2 var_cj) ] - log Z
"""
import numpy as np


class GaussianNaiveBayes:
    def __init__(self, var_smoothing: float = 1e-9):
        # var_smoothing adds a small fraction of the largest variance to every
        # variance, so a feature that is constant inside one class does not
        # create a division by zero (same idea as Laplace smoothing for counts).
        self.var_smoothing = var_smoothing

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        self.classes_ = np.unique(y)
        k, d = len(self.classes_), X.shape[1]
        self.mu_ = np.zeros((k, d))
        self.var_ = np.zeros((k, d))
        self.log_prior_ = np.zeros(k)
        eps = self.var_smoothing * X.var(axis=0).max()
        for i, c in enumerate(self.classes_):
            Xc = X[y == c]
            self.mu_[i] = Xc.mean(axis=0)
            self.var_[i] = Xc.var(axis=0) + eps
            self.log_prior_[i] = np.log(len(Xc) / len(X))
        return self

    def joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        jll = np.empty((X.shape[0], len(self.classes_)))
        for i in range(len(self.classes_)):
            log_norm = -0.5 * np.sum(np.log(2.0 * np.pi * self.var_[i]))
            sq = ((X - self.mu_[i]) ** 2 / self.var_[i]).sum(axis=1)
            jll[:, i] = self.log_prior_[i] + log_norm - 0.5 * sq
        return jll

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        jll = self.joint_log_likelihood(X)
        jll -= jll.max(axis=1, keepdims=True)          # log-sum-exp trick
        p = np.exp(jll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.joint_log_likelihood(X), axis=1)]

    # --- save / load -------------------------------------------------------
    def to_dict(self):
        return {"classes": self.classes_.tolist(), "mu": self.mu_.tolist(),
                "var": self.var_.tolist(), "log_prior": self.log_prior_.tolist()}

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.classes_ = np.array(d["classes"]); m.mu_ = np.array(d["mu"])
        m.var_ = np.array(d["var"]); m.log_prior_ = np.array(d["log_prior"])
        return m


class CategoricalNaiveBayes:
    """
    Naive Bayes on discretised features (the version used in the project).

    Network-flow features are heavy-tailed and multi-modal, so a single Gaussian per
    class fits them badly. Instead every feature is cut into `n_bins` quantile bins
    (bin edges learned from the training data) and P(bin | class) is estimated by
    counting, with additive (Laplace / Lidstone) smoothing:

        P(x_j = v | c) = (count(x_j = v, c) + α) / (count(c) + α * V_j)

    α = 1 is classic Laplace smoothing; smaller α trusts the counts more.
    Classification:  argmax_c  log P(c) + Σ_j log P(x_j | c)
    """

    def __init__(self, n_bins: int = 20, alpha: float = 0.01):
        self.n_bins, self.alpha = n_bins, alpha

    # ---- discretisation ---------------------------------------------------
    def _fit_bins(self, X):
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges_ = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]

    def discretise(self, X):
        return np.stack([np.digitize(X[:, j], e) for j, e in enumerate(self.edges_)], axis=1)

    # ---- training: counting + smoothing -----------------------------------
    def fit(self, X, y, n_classes=None):
        self._fit_bins(X)
        B = self.discretise(X)
        k = n_classes or int(y.max()) + 1
        counts = np.bincount(y, minlength=k).astype(float)
        self.classes_ = np.arange(k)
        self.log_prior_ = np.where(counts > 0, np.log(np.maximum(counts, 1) / counts.sum()), -np.inf)
        self.log_lik_ = []                     # one (k, V_j) table per feature
        for j in range(B.shape[1]):
            V = len(self.edges_[j]) + 1
            cnt = np.zeros((k, V))
            np.add.at(cnt, (y, B[:, j]), 1)
            self.log_lik_.append(np.log((cnt + self.alpha) /
                                        (cnt.sum(axis=1, keepdims=True) + self.alpha * V)))
        return self

    def feature_contributions(self, X):
        """Array (d, n, k): log P(x_j | c) for every feature j - lets the GA score any
        feature subset by simply summing the selected rows (very fast fitness)."""
        B = self.discretise(X)
        return np.stack([self.log_lik_[j][:, B[:, j]].T for j in range(B.shape[1])]).astype(np.float32)

    def joint_log_likelihood(self, X, cols=None):
        B = self.discretise(X)
        cols = range(B.shape[1]) if cols is None else cols
        jll = np.tile(self.log_prior_, (len(X), 1))
        for j in cols:
            jll += self.log_lik_[j][:, B[:, j]].T
        return jll

    def predict_proba(self, X):
        jll = self.joint_log_likelihood(X)
        jll -= jll.max(axis=1, keepdims=True)
        p = np.exp(jll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(self.joint_log_likelihood(X), axis=1)

    def to_dict(self):
        return {"n_bins": self.n_bins, "alpha": self.alpha, "edges": [e.tolist() for e in self.edges_],
                "log_prior": self.log_prior_.tolist(), "log_lik": [t.tolist() for t in self.log_lik_]}

    @classmethod
    def from_dict(cls, d):
        m = cls(d["n_bins"], d["alpha"])
        m.edges_ = [np.array(e) for e in d["edges"]]
        m.log_prior_ = np.array(d["log_prior"]); m.classes_ = np.arange(len(m.log_prior_))
        m.log_lik_ = [np.array(t) for t in d["log_lik"]]
        return m
