# AI-Based Network Intrusion Detection (CSE366 Mini Project)

Detecting attacks in **CIC-IDS2017** network traffic using only CSE366 course methods, all written from scratch in NumPy:

| Course topic | Used for |
|---|---|
| Naive Bayes (Reasoning with Uncertainty) | Probabilistic traffic classifier (discretised features + Laplace/Lidstone smoothing) |
| MLP + Backpropagation (Learning in AI) | Neural-network classifier |
| MLP autoencoder | Anomaly detector trained on normal traffic only (for unseen attacks) |
| Genetic Algorithm, Simulated Annealing, Hill Climbing (Metaheuristics) | Feature selection |
| MDP + Q-learning (Reinforcement Learning) | Agent that learns when to ALERT / ALLOW from rewards |

Experiments: E1 standard split · E2 GA vs SA vs HC · E3 unseen attack families · E4 train Mon–Wed, test Thu–Fri · E5 RL reward analysis.

---

## 1. Install

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

## 2. Try the demo straight away (no dataset needed)

The `models/`, `results/`, `figures/` and `data/demo_*` files from our run are included, so the app works immediately:

```bash
streamlit run app.py
```

A browser tab opens at http://localhost:8501.

## 3. Re-run all experiments yourself

```bash
python run_all.py                    # downloads muzom/CIC-IDS2017 from Hugging Face (~900 MB)
python run_all.py --data data/raw    # or: a folder with the CIC-IDS2017 CSV/parquet files
python run_all.py --quick            # small sample, about 2 minutes, for testing
```

* The first run downloads, cleans and caches the data in `data/cicids_clean.parquet` (needs about 4–6 GB of RAM the first time). Later runs start in seconds.
* The full run takes about 7 minutes on a normal laptop. It overwrites `results/results.json`, `figures/`, `models/` and the demo data.
* Your numbers may differ in the 3rd decimal from the report if you use a different copy of the dataset or library versions; the conclusions do not change. If they do differ, copy the new numbers from `results/results.json` into the report.
* **If the Hugging Face download fails:** download `MachineLearningCSV.zip` from the official site (https://www.unb.ca/cic/datasets/ids-2017.html) or Kaggle, put the zip or the 8 CSV files in `data/raw/`, then run `python run_all.py --data data/raw`.

### Google Colab

```python
!unzip -q ids_project.zip -d /content && %cd /content/ids_project
!pip install -q -r requirements.txt
!python run_all.py
```
Then download `results/`, `figures/` and `models/` and run the app on your laptop (Streamlit does not run well inside Colab).

## 4. Using the app

| Page | What to do | What it shows |
|---|---|---|
| 1. Overview | just look | Dataset size, how course topics map to the project, headline results |
| 2. Classify flows | pick families → **Pick random flows**, or upload a CIC-IDS2017 CSV | Each detector's verdict per flow next to the true label; red = alert |
| 3. Live traffic monitor | choose a detector → **Start replay** | Simulated traffic with attack bursts; alerts vs true attacks, missed attacks |
| 4. Metaheuristics lab | choose algorithms, budget, λ, GA/SA parameters → **Run search** | Live convergence curves and the selected features |
| 5. RL lab | move the reward sliders → **Train agent** | Learning curve, recall, false-positive rate, detection per family |
| 6. Experiment results | browse tabs | All figures/tables from the report |
| **7. Attack simulator (live)** | pick attacks + detector → **Launch attacks** | **Live SOC view: a network map, real-time alert feed, the AI detecting attacks and the agent auto-blocking attackers.** Best page to show your faculty |

### The live attack simulator (page 7) — the demo to impress

This replays **real recorded CIC-IDS2017 attack connections** in real time past your trained detector. It does **not** touch any real network, needs no admin rights, and works on any laptop.

What your faculty sees when you press **Launch attacks**:
- A dark **network map**: a central server with normal users (blue) and attacker machines (red/orange) firing at it; the server pulses red while under attack.
- A scrolling **alert feed** like a real Security Operations Centre, timestamped.
- Live counters: attacks seen, detected, attackers blocked, firewall drops, false alarms, plus detection-rate and false-alarm gauges.
- The agent **auto-blocks** an attacker after it has been caught enough times; its node turns grey with a shield (🛡) and the firewall keeps dropping its later attempts.
- A summary table with **time-to-first-detection** per attack.

Nice touch for the viva: run it with the **MLP**, then switch the detector to **Autoencoder** and launch the same attacks — it still flags attacks it was never trained on, because it only learned what *normal* looks like.

## 5. Project structure

```
run_all.py               all experiments -> results/, figures/, models/
app.py                   Streamlit prototype
src/data.py              loading (HF or local), cleaning, families, sampling, preprocessing
src/naive_bayes.py       Gaussian + categorical Naive Bayes
src/mlp.py               MLP with backprop + Adam (also the autoencoder)
src/metaheuristics.py    GA, SA, random-restart hill climbing
src/rl_agent.py          state encoder + Q-learning agent
src/metrics.py           precision/recall/F1/FPR, confusion matrix, ROC AUC
src/plots.py             figures
results/results.json     every number used in the report
PRESENTATION_GUIDE.md    how to present + likely viva questions
```

## 6. Design notes

* Destination Port / Protocol are **not** used as features: they exist in only one version of the dataset and let a model "cheat" (an attacker can change a port).
* Exact duplicate flows are removed before splitting, otherwise the same flow appears in train and test.
* Preprocessing, feature selection and all models are re-fitted inside every experiment, so no test information leaks.
