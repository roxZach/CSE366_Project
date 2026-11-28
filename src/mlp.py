"""
mlp.py - Multi-Layer Perceptron trained with back-propagation, written from
scratch in NumPy (course topic: Learning in AI / Neural Networks).

Forward pass for layer l (ReLU in hidden layers):
    z_l = a_{l-1} W_l + b_l
    a_l = ReLU(z_l) = max(0, z_l)
Output layer:
    classification -> softmax(z_L)          loss = weighted cross-entropy
    regression     -> z_L (linear)          loss = mean squared error  (used by the autoencoder)

Backward pass (chain rule):
    dL/dz_L = (softmax - one_hot) * sample_weight / Σ weight      (cross-entropy + softmax)
    dL/dW_l = a_{l-1}^T dL/dz_l + λ W_l                            (λ = L2 regularisation)
    dL/db_l = Σ dL/dz_l
    dL/da_{l-1} = dL/dz_l W_l^T
    dL/dz_{l-1} = dL/da_{l-1} ⊙ 1[z_{l-1} > 0]                     (ReLU derivative)

Weights are updated with the Adam optimiser (gradient descent with momentum and
per-weight adaptive step sizes). Training stops early when the validation loss has
not improved for `patience` epochs, and the best weights are restored.
"""
import time

import numpy as np


class MLP:
    def __init__(self, layer_sizes, task="classification", lr=1e-3, l2=1e-5,
                 batch_size=512, epochs=30, patience=5, seed=0, verbose=True):
        self.sizes = list(layer_sizes)
        self.task = task
        self.lr, self.l2 = lr, l2
        self.batch_size, self.epochs, self.patience = batch_size, epochs, patience
        self.seed, self.verbose = seed, verbose
        rng = np.random.default_rng(seed)
        # He initialisation: good default for ReLU layers
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)).astype(np.float32)
                  for a, b in zip(self.sizes[:-1], self.sizes[1:])]
        self.b = [np.zeros(b, dtype=np.float32) for b in self.sizes[1:]]
        self.history = {"train_loss": [], "val_loss": [], "epoch_time": []}

    # ------------------------------------------------------------------ forward
    def _forward(self, X):
        acts, pre = [X], []
        a = X
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            pre.append(z)
            if l < len(self.W) - 1:
                a = np.maximum(z, 0.0)          # ReLU
            else:
                a = self._softmax(z) if self.task == "classification" else z
            acts.append(a)
        return acts, pre

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    # --------------------------------------------------------------------- loss
    def _loss(self, out, Y, w):
        if self.task == "classification":
            ce = -np.log(np.clip((out * Y).sum(axis=1), 1e-12, 1.0))
            return float((ce * w).sum() / w.sum())
        return float(((out - Y) ** 2).mean())

    # ----------------------------------------------------------------- backward
    def _backward(self, acts, pre, Y, w):
        out = acts[-1]
        n = out.shape[0]
        if self.task == "classification":
            dz = (out - Y) * (w / w.sum())[:, None]
        else:
            dz = 2.0 * (out - Y) / (n * out.shape[1])
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for l in range(len(self.W) - 1, -1, -1):
            gW[l] = acts[l].T @ dz + self.l2 * self.W[l]
            gb[l] = dz.sum(axis=0)
            if l > 0:
                dz = (dz @ self.W[l].T) * (pre[l - 1] > 0)   # ReLU derivative
        return gW, gb

    # -------------------------------------------------------------------- Adam
    def _adam_init(self):
        self._m = [np.zeros_like(p) for p in self.W + self.b]
        self._v = [np.zeros_like(p) for p in self.W + self.b]
        self._t = 0

    def _adam_step(self, grads, beta1=0.9, beta2=0.999, eps=1e-8):
        self._t += 1
        params = self.W + self.b
        for i, (p, g) in enumerate(zip(params, grads)):
            self._m[i] = beta1 * self._m[i] + (1 - beta1) * g
            self._v[i] = beta2 * self._v[i] + (1 - beta2) * g * g
            m_hat = self._m[i] / (1 - beta1 ** self._t)
            v_hat = self._v[i] / (1 - beta2 ** self._t)
            p -= (self.lr * m_hat / (np.sqrt(v_hat) + eps)).astype(p.dtype)

    # --------------------------------------------------------------------- fit
    def _targets(self, y):
        if self.task == "classification":
            Y = np.zeros((len(y), self.sizes[-1]), dtype=np.float32)
            Y[np.arange(len(y)), y] = 1.0
            return Y
        return y

    def fit(self, X, y, X_val=None, y_val=None, class_weight=None):
        """y: integer class ids (classification) or target matrix (regression)."""
        rng = np.random.default_rng(self.seed)
        X = X.astype(np.float32)
        Y = self._targets(y)
        if self.task == "classification" and class_weight is not None:
            w = np.asarray(class_weight, dtype=np.float32)[y]
        else:
            w = np.ones(len(X), dtype=np.float32)
        has_val = X_val is not None
        if has_val:
            Yv = self._targets(y_val)
            wv = (np.asarray(class_weight, dtype=np.float32)[y_val]
                  if self.task == "classification" and class_weight is not None
                  else np.ones(len(X_val), dtype=np.float32))
        self._adam_init()
        best, best_params, wait = np.inf, None, 0
        for ep in range(self.epochs):
            t0 = time.time()
            order = rng.permutation(len(X))
            for s in range(0, len(X), self.batch_size):
                idx = order[s:s + self.batch_size]
                acts, pre = self._forward(X[idx])
                gW, gb = self._backward(acts, pre, Y[idx], w[idx])
                self._adam_step(gW + gb)
            tr_loss = self._loss(self._forward(X[:50000])[0][-1], Y[:50000], w[:50000])
            self.history["train_loss"].append(tr_loss)
            self.history["epoch_time"].append(time.time() - t0)
            if has_val:
                vl = self._loss(self._forward(X_val)[0][-1], Yv, wv)
                self.history["val_loss"].append(vl)
                if vl < best - 1e-5:
                    best, wait = vl, 0
                    best_params = ([W.copy() for W in self.W], [b.copy() for b in self.b])
                else:
                    wait += 1
                if self.verbose:
                    print(f"    epoch {ep + 1:2d}  train_loss={tr_loss:.4f}  val_loss={vl:.4f}")
                if wait >= self.patience:
                    if self.verbose:
                        print(f"    early stopping at epoch {ep + 1}")
                    break
        if best_params is not None:
            self.W, self.b = best_params
        return self

    # ----------------------------------------------------------------- predict
    def predict_proba(self, X, batch=65536):
        outs = [self._forward(X[i:i + batch].astype(np.float32))[0][-1]
                for i in range(0, len(X), batch)]
        return np.vstack(outs)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def reconstruction_error(self, X):
        """Autoencoder anomaly score = mean squared reconstruction error per flow."""
        R = self.predict_proba(X)
        return ((R - X) ** 2).mean(axis=1)

    # ------------------------------------------------------------ save / load
    def save(self, path):
        arrs = {f"W{i}": W for i, W in enumerate(self.W)}
        arrs.update({f"b{i}": b for i, b in enumerate(self.b)})
        np.savez_compressed(path, sizes=np.array(self.sizes),
                            task=np.array(self.task), **arrs)

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        m = cls(d["sizes"].tolist(), task=str(d["task"]), verbose=False)
        m.W = [d[f"W{i}"] for i in range(len(m.sizes) - 1)]
        m.b = [d[f"b{i}"] for i in range(len(m.sizes) - 1)]
        return m
