"""plots.py - Figure helpers (matplotlib) with one consistent, colour-blind-checked palette."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Fixed categorical order (validated palette). Colour follows the entity, never its rank.
MODEL_COLORS = {"Naive Bayes": "#2a78d6", "MLP": "#eb6834", "Autoencoder": "#1baf7a",
                "Q-learning agent": "#6250d6", "Hybrid (MLP + AE)": "#e87ba4"}
ALG_COLORS = {"GA": "#2a78d6", "SA": "#eb6834", "Hill Climbing": "#1baf7a"}
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue_seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110,
    "savefig.dpi": 170, "savefig.bbox": "tight", "legend.frameon": False,
})


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def class_distribution(counts: dict, path, title="Flows per traffic family (after cleaning)"):
    names = list(counts.keys()); vals = np.array(list(counts.values()))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(names[::-1], vals[::-1], color="#2a78d6", height=0.6)
    ax.set_xscale("log"); ax.set_xlabel("Number of flows (log scale)")
    for i, v in enumerate(vals[::-1]):
        ax.text(v * 1.1, i, f"{v:,}", va="center", color=TEXT, fontsize=9)
    ax.set_xlim(right=vals.max() * 8); ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left")
    save(fig, path)


def convergence(curves: dict, path, title):
    """curves: {alg: list of best-so-far arrays (one per seed)}"""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for alg, runs in curves.items():
        L = min(len(r) for r in runs)
        A = np.array([r[:L] for r in runs])
        x = np.arange(1, L + 1)
        c = ALG_COLORS[alg]
        ax.plot(x, A.mean(0), color=c, lw=2, label=f"{alg} (mean of {len(runs)} runs)")
        ax.fill_between(x, A.min(0), A.max(0), color=c, alpha=0.15, lw=0)
    ax.set_xlabel("Fitness evaluations"); ax.set_ylabel("Best fitness so far")
    ax.set_title(title, loc="left"); ax.legend(loc="lower right")
    save(fig, path)


def loss_curve(hist, path, title="MLP training: cross-entropy loss per epoch"):
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    x = np.arange(1, len(hist["train_loss"]) + 1)
    ax.plot(x, hist["train_loss"], color="#2a78d6", lw=2, marker="o", ms=4, label="Training")
    ax.plot(x[:len(hist["val_loss"])], hist["val_loss"], color="#eb6834", lw=2, marker="o", ms=4,
            label="Validation")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title(title, loc="left")
    ax.legend()
    save(fig, path)


def confusion(cm, labels, path, title):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(cmn, cmap=SEQ_CMAP, vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted family"); ax.set_ylabel("True family"); ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i].sum() and (cmn[i, j] >= 0.01 or i == j):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 0.55 else TEXT)
    ax.set_title(title, loc="left")
    save(fig, path)


def grouped_bars(groups, series: dict, path, title, ylabel, colors=MODEL_COLORS, ylim=(0, 1.08),
                 fmt="{:.2f}", figsize=(8.5, 3.9)):
    """series: {name: values per group}"""
    n = len(series); x = np.arange(len(groups)); w = 0.8 / n
    fig, ax = plt.subplots(figsize=figsize)
    for k, (name, vals) in enumerate(series.items()):
        pos = x - 0.4 + w * (k + 0.5)
        ax.bar(pos, vals, width=w * 0.92, color=colors.get(name, "#888"), label=name)
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.015, fmt.format(v), ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel); ax.set_title(title, loc="left"); ax.grid(axis="x", visible=False)
    ax.legend(ncol=n, loc="upper left", bbox_to_anchor=(0, -0.12))
    save(fig, path)


def rl_learning_curve(rewards, eps, path):
    r = np.array(rewards); k = 50
    ma = np.convolve(r, np.ones(k) / k, mode="valid")
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    ax.plot(np.arange(len(r)), r, color="#cde2fb", lw=0.8, label="Average reward per decision (each episode)")
    ax.plot(np.arange(k - 1, len(r)), ma, color="#2a78d6", lw=2, label=f"{k}-episode moving average")
    ax.set_ylabel("Average reward"); ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Q-learning: reward rises as ε-greedy exploration decays", loc="left")
    ax2.plot(eps, color="#52514e", lw=1.5)
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("ε")
    ax2.set_xlabel("Episode (200 flows each)")
    fig.tight_layout()
    save(fig, path)


def tradeoff(xs, recall, fpr, path, xlabel, title):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3))
    for ax, vals, lab, c in [(axes[0], recall, "Detection rate (recall)", "#2a78d6"),
                             (axes[1], fpr, "False-positive rate", "#eb6834")]:
        ax.plot([str(x) for x in xs], vals, color=c, lw=2, marker="o", ms=7)
        for i, v in enumerate(vals):
            ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=8, color=MUTED)
        ax.set_xlabel(xlabel); ax.set_title(lab, loc="left")
        lo, hi = min(vals), max(vals); pad = (hi - lo) * 0.25 + 1e-3
        ax.set_ylim(lo - pad, hi + pad * 1.6)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, path)


def ae_hist(err_by_family: dict, threshold, path):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bins = np.logspace(np.log10(max(1e-4, min(np.percentile(v, 0.5) for v in err_by_family.values()))),
                       np.log10(max(np.percentile(v, 99.5) for v in err_by_family.values())), 60)
    order = ["BENIGN", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot"]
    cols = ["#52514e", "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
    for fam, c in zip(order, cols):
        if fam in err_by_family:
            ax.hist(err_by_family[fam], bins=bins, histtype="step", lw=1.8, color=c,
                    density=True, label=fam)
    ax.axvline(threshold, color=TEXT, ls="--", lw=1.2)
    ax.text(threshold * 1.08, ax.get_ylim()[1] * 0.92, "threshold\n(95th pct of benign)",
            fontsize=8, color=TEXT, va="top")
    ax.set_xscale("log"); ax.set_xlabel("Reconstruction error (log scale)"); ax.set_ylabel("Density")
    ax.set_title("Autoencoder: attacks reconstruct worse than benign traffic", loc="left")
    ax.legend(ncol=4, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.15))
    save(fig, path)


def temporal_panels(models, f1_same, f1_later, fpr_same, fpr_later, path):
    """Two panels: F1 and false-positive rate, same-period test vs. later days, per model."""
    x = np.arange(len(models)); w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, a, b, lab, f in [(axes[0], f1_same, f1_later, "F1-score (higher is better)", "{:.2f}"),
                             (axes[1], fpr_same, fpr_later, "False-positive rate (lower is better)", "{:.1%}")]:
        ax.bar(x - w / 2, a, w * 0.92, color="#2a78d6", label="Test on Mon-Wed (same period)")
        ax.bar(x + w / 2, b, w * 0.92, color="#eb6834", label="Test on Thu-Fri (later days)")
        top = max(max(a), max(b))
        for xi, v in list(zip(x - w / 2, a)) + list(zip(x + w / 2, b)):
            ax.text(xi, v + top * 0.015, f.format(v), ha="center", va="bottom", fontsize=6.5, color=MUTED)
        ax.set_xticks(x); ax.set_xticklabels([m.replace(" (", "\n(").replace("Q-learning agent", "Q-learning\nagent")
                                              for m in models], fontsize=8)
        ax.set_ylim(0, top * 1.15); ax.set_title(lab, loc="left"); ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
    fig.suptitle("Train on Monday-Wednesday, test on Thursday-Friday", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, path)
