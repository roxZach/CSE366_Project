# How to present the project (about 10–12 minutes + viva)

## The one-sentence story

> "Our AI intrusion detectors score 98% F1 on the usual random test, but they miss most attacks they have never seen and degrade on later days, so we show that combining a supervised model with an anomaly detector, and tuning an RL agent's rewards, gives a more honest and safer IDS."

Everything in the talk should support that sentence.

---

## Slide plan (split across 4 members)

| # | Slide | Content | Who |
|---|---|---|---|
| 1 | Title | Project title, names, course, instructor | Member 1 |
| 2 | Problem | What a NIDS does; why hard: imbalance (85% benign), unseen attacks, changing traffic, missed attack ≫ false alarm | Member 1 |
| 3 | Dataset | CIC-IDS2017, 5 days, 2.2M clean flows, 8 families; **Table 2 / Fig. 1**; each attack appears on one day only | Member 1 |
| 4 | Pipeline | **Fig. 2** (pipeline diagram); course topic for each box | Member 2 |
| 5 | Naive Bayes + MLP | Bayes rule + independence; why Gaussian fails (FPR 79%) and binning fixes it; MLP 68→128→64→8, backprop, Adam, early stopping | Member 2 |
| 6 | Metaheuristics | Binary mask encoding, fitness = macro-F1 − λ·size; **Fig. 7** convergence; SA best, HC fastest, GA needs more generations | Member 3 |
| 7 | Q-learning | State / actions / **reward table**; Bellman update; ε-greedy; **Fig. 10** learning curve | Member 3 |
| 8 | Results: standard | **Table 4/5**: MLP 0.980 F1, NB 0.967, Q 0.936; feature selection helps NB most | Member 4 |
| 9 | Results: unseen attacks | **Fig. 8**: MLP drops 99% → 37% on unseen DoS; autoencoder catches 83–94% of unseen DoS/DDoS/PortScan | Member 4 |
| 10 | Results: later days | **Fig. 9**: MLP F1 0.987 → 0.411; autoencoder false alarms 5% → 10% (benign drift) | Member 4 |
| 11 | RL reward trade-off | **Fig. 11**: penalty 1 → 20 gives recall 0.964 → 0.992 but FPR 2.4% → 16.3% | Member 3 |
| 12 | Live demo | see script below (2–3 min) | Member 2 |
| 13 | Error analysis + conclusion | slow DoS fools NB; Bot vs browsing; low-volume attacks invisible to AE; takeaway + future work (HMM over flow sequences) | Member 1 |

Tip: put the numbers on slides, the explanations in your voice. One figure per slide.

---

## Live demo script (run `streamlit run app.py` before the talk; keep the tab open)

**Lead with page 7 — the live attack simulator. It is the moment that lands.**

0. **Attack simulator (page 7, ~90 s) — do this first.**
   - Set attacks = **DDoS + PortScan**, detector = **MLP**, intensity 3, duration 20 s, auto-block **on**. Press **Launch attacks**.
   - Narrate while it runs: "These are real recorded attack connections hitting our server. The red links are the attack, the server is pulsing because it's under attack. Our AI is reading every connection — watch the alert feed fill up and the detection rate climb."
   - When the shields appear: "The reinforcement-learning agent has now seen enough and **blocked** both attackers — the firewall is dropping everything they send."
   - Then the punchline: change detector to **Autoencoder**, launch the **same** attacks again: "This detector was never trained on attacks at all — it only knows normal traffic — yet it still catches them. That's how you defend against brand-new attacks."
1. **Overview page** (15 s): "Here are the course topics and the headline results behind what you just saw."
2. **Classify flows** (30 s): 25 flows, *Pick random flows*. "Here are the raw decisions per connection next to the true label."
3. **RL lab** (45 s): train with missed-attack penalty 5 → note recall/FPR. Move penalty to 20, train again → "Recall goes up, false alarms jump. The reward is a policy dial a security team can set — this is the agent from the simulator."
4. **Metaheuristics lab** (optional, 30 s): budget 600, run all three → "SA and hill climbing climb fastest; the GA needs more generations."

Backup if the laptop struggles: the *Live traffic monitor* page and the *Experiment results* page show the same things with less animation.

**Safety line if the faculty asks "is this attacking something real?"** — No. It replays *recorded, labelled* attack traffic from the CIC-IDS2017 research dataset past our models; no live network is touched. That keeps the demo reproducible and safe.

---

## Likely viva questions and short answers

**Why didn't you use Random Forest / XGBoost?**
They are not in the CSE366 outline. We used course methods: Naive Bayes, MLP/backprop, metaheuristics and Q-learning, all coded from scratch.

**What is the "naive" assumption, and how did it affect you?**
Features are independent given the class. CIC-IDS2017 has many near-duplicate features, so NB double-counts evidence. Removing redundant features with SA raised NB F1 from 0.900 to 0.964.

**Why did Gaussian Naive Bayes fail?**
Flow features are heavy-tailed and multi-modal; one Gaussian per class fits badly (79% false alarms). Binning into 40 quantile bins lets the distribution take any shape.

**What does the smoothing parameter α do? Why is 0.001 better than Laplace (α = 1)?**
It prevents zero probabilities for unseen bins. With 40 bins, α = 1 adds 40 fake counts to a family with only ~30 real flows and flattens it; a small α still avoids zeros but trusts the data.

**Explain backpropagation in one minute.**
Forward pass computes activations. The output error for softmax + cross-entropy is ŷ − y. Gradient for W_l = a_{l−1}ᵀ δ_l; error passed back with δ_{l−1} = (δ_l W_lᵀ) ⊙ ReLU′(z_{l−1}). Adam then updates weights. We verified our gradient numerically (finite differences match to 7 digits).

**How did you prevent overfitting?**
L2 regularisation, early stopping on validation loss (patience 5, best weights restored at epoch 8), and a test set touched only once.

**Why class weights?**
85% of flows are benign; without weights the network can ignore small families. We used w_c = √(N / (K·n_c)), a softened inverse-frequency weight. Side effect: it pushed some benign flows into Bot (our error analysis).

**How does the autoencoder detect attacks it has never seen?**
It learns to reconstruct normal traffic only. Unusual flows reconstruct badly; error above the 95th percentile of normal → alert.

**GA vs SA vs Hill Climbing — which is best and why?**
With 1,200 evaluations SA was best and most consistent (0.9318), HC fastest, GA weakest at population 30 because it only had 40 generations; with population 15 (80 generations) GA matched SA. The landscape is fairly smooth so local search works well.

**Explain SA's acceptance probability.**
A worse move with ΔE < 0 is accepted with probability e^{ΔE/T}. High T early → explores; T decreases geometrically → settles into a good optimum.

**What are the state, action and reward of your RL agent?**
State: 5 GA-chosen features in 6 bins each (7,776 states). Actions: ALLOW / ALERT. Reward: +1 correct, −1 false alarm, −P missed attack (P = 5).

**Why is γ = 0? Isn't that not "real" RL?**
The next flow does not depend on our action, so future value is the same for both actions and γ cannot change the best action (contextual-bandit special case of an MDP). We tested γ = 0.5 and 0.9: F1 0.938 vs 0.930 — confirms the theory. Future work: actions that change the future (block host, change threshold) would make γ matter.

**Why does a bigger penalty give more false alarms?**
The optimal policy alerts when P(attack | state) > 2/(3 + P). Bigger P → lower threshold → more alerts.

**Why do results drop so much on Thursday–Friday?**
Those days contain attack families (DDoS, PortScan, Bot, web attacks) that never appear Monday–Wednesday, and normal traffic itself shifts (autoencoder false alarms 5.2% → 9.7%).

**Isn't 98% F1 good enough?**
Only for attacks you trained on. On held-out families the MLP caught 0–45% for five of six. That is the main lesson.

**Why did you drop Destination Port?**
It is a shortcut an attacker can change, and it is missing from one version of the dataset.

**What would you do next?**
HMM over each host's flow sequence (to catch brute force/Bot), a sequential RL agent, drift-aware re-training, cross-dataset tests (CIC-IDS2018, UNSW-NB15).

---

## Key numbers cheat sheet

| What | Number |
|---|---|
| Clean flows / families / features used | 2,199,002 / 8 / 68 (19 selected) |
| MLP F1 (5 runs) | 0.980 ± 0.005, FPR 0.9% |
| Naive Bayes (19 features) F1 | 0.967 ± 0.003, FPR 0.7% |
| Q-learning agent F1 | 0.936, recall 0.976 |
| Autoencoder F1 / AUC | 0.750 / 0.946 at 5% FPR |
| Unseen DoS: MLP vs autoencoder | 37% vs 83% |
| Mon–Wed → Thu–Fri MLP F1 | 0.987 → 0.411 |
| Hybrid recall on Thu–Fri | 0.89 (FPR 9.9%) |
| RL penalty 1 → 20 | recall 0.964 → 0.992, FPR 2.4% → 16.3% |
| Full pipeline runtime | ~6.5 min on a 2-core CPU |
