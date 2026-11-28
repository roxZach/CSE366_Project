"""
sanity_checks.py - quick proofs that the from-scratch code is correct.
    python tests/sanity_checks.py
1. Backpropagation gradient == numerical (finite-difference) gradient
2. Gaussian Naive Bayes == scikit-learn's GaussianNB (only if scikit-learn is installed)
3. Our ROC AUC == scikit-learn's roc_auc_score (only if scikit-learn is installed)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.mlp import MLP
from src.naive_bayes import GaussianNaiveBayes
from src.metrics import roc_auc

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 10)); y = (X[:, 0] + X[:, 1] ** 2 > 1).astype(int) + (X[:, 2] > 1)

# 1. gradient check
m = MLP([10, 8, 3], l2=0.0, verbose=False)
m.W = [W.astype(np.float64) for W in m.W]; m.b = [b.astype(np.float64) for b in m.b]
Xs, Y, w = X[:7], m._targets(y[:7]).astype(np.float64), np.ones(7)
acts, pre = m._forward(Xs); gW, _ = m._backward(acts, pre, Y, w)
eps, worst = 1e-6, 0.0
for (i, j) in [(0, 0), (3, 2), (9, 7)]:
    m.W[0][i, j] += eps; lp = m._loss(m._forward(Xs)[0][-1], Y, w)
    m.W[0][i, j] -= 2 * eps; lm = m._loss(m._forward(Xs)[0][-1], Y, w); m.W[0][i, j] += eps
    worst = max(worst, abs(gW[0][i, j] - (lp - lm) / (2 * eps)))
print(f"1. backprop vs numerical gradient, max difference: {worst:.2e}  ->", "OK" if worst < 1e-6 else "FAIL")

try:
    from sklearn.naive_bayes import GaussianNB
    from sklearn.metrics import roc_auc_score
    d = np.abs(GaussianNaiveBayes().fit(X, y).predict_proba(X) - GaussianNB().fit(X, y).predict_proba(X)).max()
    print(f"2. Gaussian NB vs scikit-learn, max probability difference: {d:.2e}  ->", "OK" if d < 1e-8 else "FAIL")
    s = rng.random(500); t = (rng.random(500) < s).astype(int)
    print(f"3. ROC AUC ours={roc_auc(t, s):.6f}  sklearn={roc_auc_score(t, s):.6f}")
except ImportError:
    print("2-3. scikit-learn not installed - skipped")
