"""metrics.py - Evaluation metrics written with NumPy only."""
import numpy as np


def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_prf(cm):
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(axis=0), out=np.zeros_like(tp), where=cm.sum(axis=0) > 0)
    rec = np.divide(tp, cm.sum(axis=1), out=np.zeros_like(tp), where=cm.sum(axis=1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return prec, rec, f1


def macro_f1(y_true, y_pred, n_classes):
    cm = confusion_matrix(y_true, y_pred, n_classes)
    present = cm.sum(axis=1) > 0
    return float(per_class_prf(cm)[2][present].mean())


def binary_report(y_true, y_pred):
    """y = 1 means attack. Returns accuracy, precision, recall (detection rate), F1, FPR."""
    y_true = np.asarray(y_true).astype(int); y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    acc = (tp + tn) / max(1, len(y_true))
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "fpr": fpr,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def roc_auc(y_true, score):
    """Area under the ROC curve via the rank-sum (Mann-Whitney) formula."""
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    finite_max = np.nanmax(score[np.isfinite(score)]) if np.isfinite(score).any() else 0
    score = np.where(np.isposinf(score), finite_max + 1, score)
    score = np.where(np.isneginf(score), -abs(finite_max) - 1, score)
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s_sorted = score[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1 = y_true.sum(); n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y_true == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
