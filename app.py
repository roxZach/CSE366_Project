"""
app.py - Interactive prototype for the CSE366 project.

    streamlit run app.py

Pages
  1. Overview              - problem, data, headline results
  2. Classify flows        - run all four detectors on sample or uploaded flows
  3. Live traffic monitor  - replay traffic and watch alerts appear
  4. Metaheuristics lab    - run GA / SA / Hill Climbing feature selection live
  5. Reinforcement-learning lab - retrain the Q-learning agent with your own rewards
  6. Experiment results    - every figure and table from run_all.py
  7. Attack simulator      - live SOC view: launch recorded attacks and watch the AI detect/block
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from src.data import CANON_FEATURES, FAMILIES, Preprocessor, _standardise_columns, label_to_family
from src.metaheuristics import genetic_algorithm, hill_climbing, simulated_annealing
from src.metrics import binary_report, per_class_prf, confusion_matrix
from src.mlp import MLP
from src.naive_bayes import CategoricalNaiveBayes
from src.rl_agent import ALERT, ALLOW, QLearningAgent, StateEncoder
from src import cyber_range as cr

st.set_page_config(page_title="AI Intrusion Detection - CSE366", page_icon="🛡️", layout="wide")
P = lambda *a: os.path.join(ROOT, *a)


# --------------------------------------------------------------------------- loading
@st.cache_resource
def load_models():
    meta = json.load(open(P("models", "meta.json")))
    pre = Preprocessor.from_dict(json.load(open(P("models", "preprocessor.json"))))
    nbd = json.load(open(P("models", "naive_bayes.json")))
    nb = CategoricalNaiveBayes.from_dict(nbd)
    mlp = MLP.load(P("models", "mlp_all.npz"))
    ae = MLP.load(P("models", "autoencoder.npz"))
    agent = QLearningAgent.load(P("models", "q_agent.npz"))
    enc = StateEncoder.from_dict(meta["encoder"])
    return meta, pre, nb, mlp, ae, agent, enc


@st.cache_data
def load_results():
    return json.load(open(P("results", "results.json")))


@st.cache_data
def load_demo():
    return pd.read_parquet(P("data", "demo_flows.parquet"))


def run_detectors(df_flows):
    meta, pre, nb, mlp, ae, agent, enc = load_models()
    X = pre.transform(df_flows)
    fi = {f: i for i, f in enumerate(pre.features)}
    sel = [fi[f] for f in meta["selected_features"]]
    qc = [fi[f] for f in meta["q_features"]]
    nb_pred = nb.predict(X[:, sel])
    proba = mlp.predict_proba(X)
    mlp_pred = proba.argmax(1)
    err = ae.reconstruction_error(X)
    q_states = enc.transform(X[:, qc])
    q_act = agent.predict(q_states)
    out = pd.DataFrame({
        "Naive Bayes": [FAMILIES[i] for i in nb_pred],
        "MLP": [FAMILIES[i] for i in mlp_pred],
        "MLP confidence": proba.max(1).round(3),
        "Autoencoder error": err.round(3),
        "Autoencoder": np.where(err > meta["ae_threshold"], "ANOMALY", "normal"),
        "Q-agent action": np.where(q_act == ALERT, "ALERT", "ALLOW"),
        "Q-agent state seen in training": agent.visits[q_states] > 0,
    })
    return out


def verdict_bits(res):
    return {
        "Naive Bayes": (res["Naive Bayes"] != "BENIGN").astype(int).to_numpy(),
        "MLP": (res["MLP"] != "BENIGN").astype(int).to_numpy(),
        "Autoencoder": (res["Autoencoder"] == "ANOMALY").astype(int).to_numpy(),
        "Q-learning agent": (res["Q-agent action"] == "ALERT").astype(int).to_numpy(),
    }


if not os.path.exists(P("models", "meta.json")):
    st.error("Models not found. Run `python run_all.py` first (see README.md).")
    st.stop()

R = load_results()
meta = load_models()[0]
page = st.sidebar.radio("Navigate", ["1. Overview", "2. Classify flows", "3. Live traffic monitor",
                                     "4. Metaheuristics lab", "5. Reinforcement-learning lab",
                                     "6. Experiment results", "7. Attack simulator (live)"])
st.sidebar.markdown("---")
st.sidebar.caption("CSE366 Artificial Intelligence - Mini project\n\nCIC-IDS2017 · Naive Bayes · MLP · "
                   "Autoencoder · GA/SA/Hill Climbing · Q-learning")

# =============================================================================== 1
if page.startswith("1"):
    st.title("🛡️ AI-based Network Intrusion Detection")
    st.markdown("**How well do AI intrusion detectors handle attacks they have never seen, and traffic "
                "that changes over time?**")
    c = st.columns(4)
    c[0].metric("Clean flows in CIC-IDS2017", f"{R['eda']['rows_clean']:,}")
    c[1].metric("Attack families", len(FAMILIES) - 1)
    c[2].metric("Features used", R["pool"]["features_used"])
    c[3].metric("Selected features", len(meta["selected_features"]), help=f"chosen by {meta['selected_by']}")
    st.subheader("How the course topics fit together")
    st.markdown(f"""
| Course topic | Where it is used in this project |
|---|---|
| Reasoning with uncertainty: **Naive Bayes** | Probabilistic classifier of traffic families (discretised features, Laplace/Lidstone smoothing) |
| Learning in AI: **MLP + backpropagation** | Feed-forward neural network classifier (written from scratch in NumPy) |
| Neural networks (unsupervised use) | **Autoencoder** trained on normal traffic only -> anomaly detector for unseen attacks |
| Metaheuristics: **GA, SA, Hill Climbing** | Search the 2^{R['pool']['features_used']} feature subsets for a small, accurate set |
| Reinforcement learning: **MDP + Q-learning** | Agent learns when to ALERT / ALLOW from rewards (missed attack = big penalty) |
""")
    st.subheader("Headline results (test split)")
    rows = []
    for name, v in R["E1"]["multiclass"].items():
        b = v["binary"]
        rows.append([name, v["accuracy"], v["macro_f1"], b["precision"], b["recall"], b["f1"], b["fpr"]])
    for name, key in [("Autoencoder (anomaly)", "autoencoder"), ("Q-learning agent", "q_agent")]:
        b = R["E1"][key]["binary"]
        rows.append([name, np.nan, np.nan, b["precision"], b["recall"], b["f1"], b["fpr"]])
    st.dataframe(pd.DataFrame(rows, columns=["Model", "Accuracy (8-class)", "Macro-F1 (8-class)",
                                             "Precision", "Recall", "F1", "False-positive rate"])
                 .style.format(precision=4), hide_index=True)
    st.image(P("figures", "fig1_class_distribution.png"), width=650)

# =============================================================================== 2
elif page.startswith("2"):
    st.title("Classify network flows")
    demo = load_demo()
    src = st.radio("Flows to analyse", ["Random flows from the test set", "Upload a CIC-IDS2017 CSV"],
                   horizontal=True)
    flows = None
    if src.startswith("Random"):
        c1, c2 = st.columns([2, 1])
        fams = c1.multiselect("Families to sample from", FAMILIES[:-1], default=FAMILIES[:-1])
        n = c2.slider("Number of flows", 5, 200, 25)
        if st.button("🎲 Pick random flows") or "pick" not in st.session_state:
            sub = demo[demo["Family"].isin(fams)]
            st.session_state["pick"] = sub.sample(min(n, len(sub)), random_state=np.random.randint(1e6)).index
        flows = demo.loc[st.session_state["pick"]].reset_index(drop=True)
    else:
        up = st.file_uploader("CSV in CIC-IDS2017 format (original MachineLearningCSV columns work)", type="csv")
        if up is not None:
            raw = pd.read_csv(up, encoding="latin-1", low_memory=False)
            if not any(str(c).strip() == "Label" for c in raw.columns):
                raw["Label"] = "unknown"
            flows = _standardise_columns(raw).replace([np.inf, -np.inf], np.nan).dropna()
            flows["Family"] = flows["Label"].map(label_to_family)
            flows.loc[flows["Label"] == "unknown", "Family"] = "?"
            st.caption(f"{len(flows):,} valid flows read")
    if flows is not None and len(flows):
        res = run_detectors(flows)
        table = pd.concat([flows[["Label", "Family"]].rename(columns={"Family": "True family"}), res], axis=1)
        known = table["True family"] != "?"
        if known.any():
            truth = (table.loc[known, "True family"] != "BENIGN").astype(int).to_numpy()
            bits = verdict_bits(res[known.values])
            c = st.columns(4)
            for i, (m, p) in enumerate(bits.items()):
                c[i].metric(f"{m} - correct attack/benign", f"{(p == truth).mean():.1%}")

        def hl(v):
            return "background-color: #fde2d9" if v in ("ALERT", "ANOMALY") or (
                isinstance(v, str) and v in FAMILIES[1:]) else ""
        st.dataframe(table.style.map(hl, subset=["Naive Bayes", "MLP", "Autoencoder", "Q-agent action"]),
                     height=500)
        with st.expander("Inspect one flow's features"):
            i = st.number_input("Row", 0, len(flows) - 1, 0)
            st.dataframe(flows.iloc[[i]][CANON_FEATURES].T.rename(columns={flows.index[i]: "value"}))

# =============================================================================== 3
elif page.startswith("3"):
    st.title("Live traffic monitor (replay)")
    st.caption("Flows from the held-out test set are replayed one batch at a time. Choose a detector and watch "
               "its alerts against the ground truth.")
    demo = load_demo()
    c1, c2, c3 = st.columns(3)
    detector = c1.selectbox("Detector", ["MLP", "Naive Bayes", "Autoencoder", "Q-learning agent"])
    n_batches = c2.slider("Batches", 10, 60, 30)
    attack_share = c3.slider("Share of attack traffic", 0.05, 0.6, 0.25)
    if st.button("▶ Start replay"):
        rng = np.random.default_rng()
        ben, att = demo[demo["Family"] == "BENIGN"], demo[demo["Family"] != "BENIGN"]
        batch = 40
        chart = st.empty(); stats = st.empty(); feed = st.empty()
        hist = []
        tot = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        for b in range(n_batches):
            # attacks arrive in bursts, like real campaigns
            burst = attack_share * (2.2 if (b // 5) % 2 else 0.3)
            na = int(min(batch, rng.binomial(batch, min(burst, 0.95))))
            fam = att["Family"].unique()[rng.integers(len(att["Family"].unique()))]
            pool_att = att[att["Family"] == fam] if rng.random() < 0.7 else att
            fl = pd.concat([ben.sample(batch - na), pool_att.sample(na, replace=True)]).reset_index(drop=True)
            pred = verdict_bits(run_detectors(fl))[detector]
            truth = (fl["Family"] != "BENIGN").astype(int).to_numpy()
            tot["TP"] += int(((pred == 1) & (truth == 1)).sum()); tot["FP"] += int(((pred == 1) & (truth == 0)).sum())
            tot["FN"] += int(((pred == 0) & (truth == 1)).sum()); tot["TN"] += int(((pred == 0) & (truth == 0)).sum())
            hist.append({"batch": b, "true attacks": int(truth.sum()), "alerts raised": int(pred.sum())})
            chart.line_chart(pd.DataFrame(hist).set_index("batch"), color=["#2a78d6", "#eb6834"])
            rec = tot["TP"] / max(1, tot["TP"] + tot["FN"]); fpr = tot["FP"] / max(1, tot["FP"] + tot["TN"])
            stats.markdown(f"**Detected attacks:** {tot['TP']} · **Missed:** {tot['FN']} · **False alarms:** "
                           f"{tot['FP']} · **Recall:** {rec:.1%} · **False-positive rate:** {fpr:.2%}")
            missed = fl[(pred == 0) & (truth == 1)]["Label"].value_counts()
            if len(missed):
                feed.warning("Missed in this batch: " + ", ".join(f"{k} ×{v}" for k, v in missed.items()))
            else:
                feed.success(f"Batch {b}: no missed attacks ({fam} campaign)")
            time.sleep(0.25)

# =============================================================================== 4
elif page.startswith("4"):
    st.title("Metaheuristics lab - feature selection")
    st.markdown(r"""Each candidate solution is a **binary mask** over the features. Fitness =
macro-F1 of Naive Bayes on validation flows $-\ \lambda \cdot \frac{\#\text{features}}{d}$.
This demo uses a small sample (8,000 train / 4,000 validation flows) so it runs in seconds.""")
    D = np.load(P("data", "demo_ga.npz"), allow_pickle=False)
    feats = D["features"].tolist(); d = len(feats)
    nbc = R["nb_choice"]
    c = st.columns(4)
    algs = c[0].multiselect("Algorithms", ["GA", "SA", "Hill Climbing"], default=["GA", "SA", "Hill Climbing"])
    budget = c[1].slider("Fitness evaluations", 100, 2000, 600, 100)
    lam = c[2].slider("λ (size penalty)", 0.0, 0.2, 0.02, 0.01)
    seed = c[3].number_input("Random seed", 0, 999, 0)
    with st.expander("Algorithm parameters"):
        a1, a2, a3 = st.columns(3)
        pop = a1.slider("GA population", 10, 80, 30); pc = a1.slider("GA crossover prob.", 0.0, 1.0, 0.8)
        pm = a2.slider("GA mutation prob. (× 1/d)", 0.5, 5.0, 1.0); elit = a2.slider("GA elitism", 0, 5, 2)
        T0 = a3.select_slider("SA initial temperature T0", [0.001, 0.005, 0.01, 0.02, 0.05, 0.1], 0.02)
        stall = a3.slider("Hill climbing: restart after N non-improving moves", 10, 200, 60)
    if st.button("Run search"):
        nb = CategoricalNaiveBayes(nbc["bins"], nbc["alpha"]).fit(D["Xtr"], D["ytr"], len(FAMILIES))
        C = nb.feature_contributions(D["Xva"]); prior = nb.log_prior_.astype(np.float32); yva = D["yva"]
        valid = np.flatnonzero(np.bincount(yva, minlength=len(FAMILIES)) >= 20)

        def fitness(mask):
            cols = np.flatnonzero(mask)
            pred = np.argmax(prior + C[cols].sum(0), 1)
            return float(per_class_prf(confusion_matrix(yva, pred, len(FAMILIES)))[2][valid].mean() - lam * len(cols) / d)
        st.metric("Fitness with ALL features", f"{fitness(np.ones(d, dtype=np.int8)):.4f}")
        curves, out = {}, []
        for a in algs:
            if a == "GA":
                r = genetic_algorithm(fitness, d, budget, pop_size=pop, p_crossover=pc, p_mutation=pm / d,
                                      elitism=elit, seed=seed)
            elif a == "SA":
                r = simulated_annealing(fitness, d, budget, T0=T0, seed=seed)
            else:
                r = hill_climbing(fitness, d, budget, max_no_improve=stall, seed=seed)
            curves[a] = r["curve"]
            out.append({"Algorithm": a, "Best fitness": r["best_fitness"], "# features": int(r["best_mask"].sum()),
                        "Time (s)": r["time"], "Features": ", ".join(feats[j] for j in np.flatnonzero(r["best_mask"]))})
        L = min(len(v) for v in curves.values())
        st.line_chart(pd.DataFrame({k: v[:L] for k, v in curves.items()}),
                      color=[{"GA": "#2a78d6", "SA": "#eb6834", "Hill Climbing": "#1baf7a"}[a] for a in curves],
                      x_label="Fitness evaluations", y_label="Best fitness so far")
        st.dataframe(pd.DataFrame(out).style.format({"Best fitness": "{:.4f}", "Time (s)": "{:.2f}"}),
                     hide_index=True)

# =============================================================================== 5
elif page.startswith("5"):
    st.title("Reinforcement-learning lab - Q-learning intrusion responder")
    st.markdown(f"""**State:** {len(meta['q_features'])} traffic features chosen by the GA
(`{', '.join(meta['q_features'])}`), each cut into {meta['cfg']['q_bins']} bins.
**Actions:** ALLOW or ALERT. **Update:** $Q(s,a) \\leftarrow Q(s,a) + \\alpha\\,[r + \\gamma \\max_{{a'}} Q(s',a') - Q(s,a)]$""")
    D = np.load(P("data", "demo_q_train.npz"))
    c = st.columns(3)
    fn_pen = c[0].slider("Penalty for a MISSED attack (FN)", 0.5, 30.0, 5.0, 0.5)
    fp_pen = c[0].slider("Penalty for a FALSE alarm (FP)", 0.5, 10.0, 1.0, 0.5)
    alpha = c[1].slider("Learning rate α", 0.01, 1.0, 0.1, 0.01)
    gamma = c[1].slider("Discount factor γ", 0.0, 0.99, 0.0, 0.01)
    episodes = c[2].slider("Training episodes (200 flows each)", 100, 3000, 1000, 100)
    unseen = c[2].radio("Action for never-seen states", ["ALERT", "ALLOW"], horizontal=True)
    st.markdown(f"""| | ALLOW | ALERT |
|---|---|---|
| benign flow | +1 | **−{fp_pen}** |
| attack flow | **−{fn_pen}** | +1 |""")
    if st.button("Train agent"):
        n_states = int(np.prod(meta["encoder"]["radix"]))
        ag = QLearningAgent(n_states, fn_penalty=fn_pen, fp_penalty=fp_pen, alpha=alpha, gamma=gamma,
                            unseen_action=ALERT if unseen == "ALERT" else ALLOW, seed=0)
        t0 = time.time()
        with st.spinner("Learning ..."):
            ag.train(D["states"], D["labels"], episodes=episodes, episode_len=200)
        rew = pd.Series(ag.history["episode_reward"]).rolling(25, min_periods=1).mean()
        st.line_chart(pd.DataFrame({"average reward per decision (25-episode moving avg)": rew}),
                      x_label="Episode", y_label="Reward")
        pred = ag.predict(D["test_states"])
        b = binary_report(D["test_labels"], pred)
        k = st.columns(5)
        k[0].metric("Recall (detection rate)", f"{b['recall']:.3f}"); k[1].metric("False-positive rate", f"{b['fpr']:.4f}")
        k[2].metric("Precision", f"{b['precision']:.3f}"); k[3].metric("F1", f"{b['f1']:.3f}")
        k[4].metric("Training time", f"{time.time() - t0:.1f}s")
        fam = D["test_family"]
        st.bar_chart(pd.DataFrame({"Detection rate": [pred[fam == c].mean() for c in range(1, len(FAMILIES))
                                                      if (fam == c).any()]},
                                  index=[FAMILIES[c] for c in range(1, len(FAMILIES)) if (fam == c).any()]),
                     color="#6250d6")
        st.caption("Try a larger missed-attack penalty: recall goes up but so do false alarms. "
                   "That trade-off is the main thing to point out in the presentation.")

# =============================================================================== 6
elif page.startswith("6"):
    st.title("Experiment results")
    tabs = st.tabs(["E1 Standard", "E2 Metaheuristics", "E3 Unseen attacks", "E4 Temporal drift", "E5 RL analysis"])
    with tabs[0]:
        st.image(P("figures", "fig4_confusion_mlp.png"), width=560)
        st.image(P("figures", "fig5_confusion_nb_sel.png"), width=560)
        st.image(P("figures", "fig3_mlp_loss.png"), width=600)
        st.image(P("figures", "fig7_autoencoder_errors.png"), width=650)
    with tabs[1]:
        st.image(P("figures", "fig2_metaheuristic_convergence.png"), width=700)
        rows = [{"Algorithm": a, "Seed": r["seed"], "Best fitness": r["best_fitness"], "# features": r["n_features"],
                 "Time (s)": r["time_s"]} for a, runs in R["E2"]["runs"].items() for r in runs]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.write("Selected features:", ", ".join(R["E2"]["selected_features"]))
    with tabs[2]:
        st.image(P("figures", "fig6_unseen_attacks.png"), width=800)
        st.dataframe(pd.DataFrame({F: {m: v[m]["recall_unseen"] for m in ["Naive Bayes", "MLP", "Autoencoder",
                                                                          "Q-learning agent"]}
                                   for F, v in R["E3"].items()}).T.style.format("{:.3f}"))
    with tabs[3]:
        st.image(P("figures", "fig10_temporal.png"), width=800)
    with tabs[4]:
        st.image(P("figures", "fig8_rl_learning_curve.png"), width=650)
        st.image(P("figures", "fig9_rl_penalty_tradeoff.png"), width=750)

# =============================================================================== 7
if page.startswith("7"):
    st.title("🛰️ Live attack simulator (Security Operations Centre)")
    st.caption("Recorded CIC-IDS2017 attack connections are replayed in real time past your trained detector. "
               "Every alert below is the real AI model reacting - nothing is scripted. No real network is touched.")
    demo = load_demo()
    ben_pool = demo[demo["Family"] == "BENIGN"]
    fam_pools = {f: demo[demo["Family"] == f] for f in cr.ATTACKERS if (demo["Family"] == f).any()}

    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 1, 1])
        chosen = c1.multiselect("Attacks to launch", list(fam_pools),
                                default=["DDoS", "PortScan"],
                                format_func=lambda f: f"{f}  ({cr.ATTACKERS[f]['name']})")
        detector = c2.selectbox("Defending detector", ["MLP", "Naive Bayes", "Autoencoder", "Q-learning agent"])
        intensity = c3.slider("Attack intensity", 1, 5, 3,
                              help="How many attack connections per second arrive")
        c4, c5 = st.columns(2)
        duration = c4.slider("Duration (seconds)", 10, 40, 20)
        auto_block = c5.checkbox("Let the agent auto-block an attacker after 6 alerts", True)
    go = st.button("🚨 Launch attacks", type="primary")

    map_box = st.empty()
    kpi_box = st.empty()
    gauge_box = st.empty()
    feed_box = st.empty()

    if not go:
        map_box.markdown(cr.network_map_svg(set(), set(), set(), 3), unsafe_allow_html=True)
        st.info("Pick one or more attacks and press **Launch attacks**. Watch the red links hit the server, "
                "the alert feed fill up, and - if auto-block is on - the agent cut the attacker off (🛡).")
        st.stop()
    if not chosen:
        st.warning("Select at least one attack to launch.")
        st.stop()

    active = set(chosen)
    blocked, feed = set(), []
    hits = {f: 0 for f in active}           # total alerts raised per attacker (for the table)
    det_ticks = {f: 0 for f in active}      # number of ticks in which it was detected (for blocking)
    first_detect_tick = {}                  # tick of first detection per attacker
    tot = {"attacks": 0, "detected": 0, "missed": 0, "false_alarms": 0, "benign": 0, "dropped": 0}
    ticks = duration * 2                     # 2 ticks per second
    block_after = max(6, ticks // 3)         # block an attacker after it has been caught this many ticks
    t0 = time.time()
    for tick in range(ticks):
        clock = f"{tick // 2:02d}:{(tick % 2) * 5:02d}"
        # A blocked attacker keeps trying, but the firewall drops it before it reaches the server.
        for f in blocked:
            tot["dropped"] += intensity
            if tick % 4 == 0:
                feed.insert(0, cr.alert_row(clock, f"{f} - firewall dropped {cr.ATTACKERS[f]['ip']}",
                                            cr.ATTACKERS[f]["ip"], "DROP", False))
        # Only non-blocked attackers' traffic reaches the detector.
        parts, tags = [ben_pool.sample(6, replace=True)], ["BENIGN"] * 6
        for f in active - blocked:
            parts.append(fam_pools[f].sample(intensity, replace=True)); tags += [f] * intensity
        batch = pd.concat(parts).reset_index(drop=True)
        tags = np.array(tags)
        res = run_detectors(batch)
        bit = verdict_bits(res)[detector]            # 1 = alerted as attack
        detected_now = set()
        for f in active - blocked:
            mask = tags == f
            d = int(bit[mask].sum()); a = int(mask.sum())
            tot["attacks"] += a; tot["detected"] += d; tot["missed"] += a - d
            if d:
                detected_now.add(f)
                hits[f] += d
                det_ticks[f] += 1
                first_detect_tick.setdefault(f, tick)
                ip = cr.ATTACKERS[f]["ip"]
                if auto_block and det_ticks[f] >= block_after:
                    blocked.add(f)
                    feed.insert(0, cr.alert_row(clock, f"{f} - AGENT BLOCKED {ip}", ip, "BLOCK", False))
                else:
                    feed.insert(0, cr.alert_row(clock, f, ip, "ALERT", False))
        bmask = tags == "BENIGN"
        fa = int(bit[bmask].sum())
        tot["benign"] += int(bmask.sum()); tot["false_alarms"] += fa
        if fa:
            feed.insert(0, cr.alert_row(clock, "normal user (false alarm)", "10.0.0.x", "ALERT", False))

        # ---- draw ----
        map_box.markdown(cr.network_map_svg(active, blocked, detected_now, intensity), unsafe_allow_html=True)
        det_rate = 100 * tot["detected"] / max(1, tot["attacks"])
        far = 100 * tot["false_alarms"] / max(1, tot["benign"])
        k = kpi_box.columns(5)
        k[0].metric("Attacks seen", tot["attacks"])
        k[1].metric("Detected", tot["detected"], f"-{tot['missed']} missed", delta_color="inverse")
        k[2].metric("Attackers blocked", len(blocked))
        k[3].metric("Firewall drops", tot["dropped"])
        k[4].metric("False alarms", tot["false_alarms"])
        gauge_box.markdown(
            cr.gauge_svg(det_rate, "Detection rate", "#1baf7a") +
            cr.gauge_svg(far, "False-alarm rate", "#eb6834", vmax=20),
            unsafe_allow_html=True)
        feed_box.markdown(
            "<div style='max-height:260px;overflow:auto'>" + "".join(feed[:14]) + "</div>",
            unsafe_allow_html=True)
        time.sleep(0.5)

    # ---- summary ----
    det_rate = 100 * tot["detected"] / max(1, tot["attacks"])
    st.success(f"Simulation finished in {time.time()-t0:.0f}s. The **{detector}** caught "
               f"**{det_rate:.0f}%** of {tot['attacks']} attack connections, blocked {len(blocked)} attacker(s) and "
               f"dropped {tot['dropped']} further attempts at the firewall, "
               f"with {tot['false_alarms']} false alarms on {tot['benign']} normal connections.")
    rows = []
    for f in active:
        seen = cr.ATTACKERS[f]
        tdet = first_detect_tick.get(f)
        rows.append({"Attack": f"{f} ({seen['name']})", "Source IP": seen["ip"],
                     "Alerts raised": hits[f],
                     "Time to first detection": f"{tdet*0.5:.1f} s" if tdet is not None else "never",
                     "Blocked": "🛡 yes" if f in blocked else "no"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Tip for the demo: run it once with the MLP, then switch the detector to **Autoencoder** and launch "
               "the same attacks - it also flags attack types it was never trained on, because it only knows "
               "what *normal* looks like.")
