"""
data.py - Loading, cleaning and preprocessing CIC-IDS2017.

Works with three kinds of input:
  1. The Hugging Face copy  muzom/CIC-IDS2017  (raw "MachineLearningCSV" files,
     2,830,743 rows, original column names such as "Total Length of Fwd Packets").
  2. A local folder that holds the 8 original per-day CSV files (or a zip of them).
  3. A local folder that holds the cleaned per-day parquet files
     (e.g. "DoS-Wednesday-no-metadata.parquet"), which use slightly different
     column names.

Every source is converted to the same 76 canonical feature names, the same
attack-family labels and a "Day" column, so the rest of the project never needs
to know which copy of the dataset was used.
"""
from __future__ import annotations

import glob
import os
import re
import zipfile

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Canonical feature names (76 numeric flow features)
# ---------------------------------------------------------------------------
# "Destination Port" (raw CSV) and "Protocol" (cleaned parquet) are deliberately
# NOT used: they only exist in one of the two versions, and a port number is a
# shortcut an attacker can change trivially (it makes models look better than
# they really are).
RAW_TO_CANON = {
    "Total Length of Fwd Packets": "Fwd Packets Length Total",
    "Total Length of Bwd Packets": "Bwd Packets Length Total",
    "Min Packet Length": "Packet Length Min",
    "Max Packet Length": "Packet Length Max",
    "Average Packet Size": "Avg Packet Size",
    "Init_Win_bytes_forward": "Init Fwd Win Bytes",
    "Init_Win_bytes_backward": "Init Bwd Win Bytes",
    "act_data_pkt_fwd": "Fwd Act Data Packets",
    "min_seg_size_forward": "Fwd Seg Size Min",
}

CANON_FEATURES = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Fwd Packets Length Total", "Bwd Packets Length Total",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean",
    "Fwd Packet Length Std", "Bwd Packet Length Max", "Bwd Packet Length Min",
    "Bwd Packet Length Mean", "Bwd Packet Length Std", "Flow Bytes/s",
    "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max",
    "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max",
    "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max",
    "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags",
    "Bwd URG Flags", "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s",
    "Bwd Packets/s", "Packet Length Min", "Packet Length Max",
    "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count", "CWE Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Avg Packet Size", "Avg Fwd Segment Size",
    "Avg Bwd Segment Size", "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate", "Subflow Fwd Packets", "Subflow Fwd Bytes",
    "Subflow Bwd Packets", "Subflow Bwd Bytes", "Init Fwd Win Bytes",
    "Init Bwd Win Bytes", "Fwd Act Data Packets", "Fwd Seg Size Min",
    "Active Mean", "Active Std", "Active Max", "Active Min", "Idle Mean",
    "Idle Std", "Idle Max", "Idle Min",
]

# ---------------------------------------------------------------------------
# 2. Attack families (15 raw labels -> 8 families)
# ---------------------------------------------------------------------------
FAMILIES = ["BENIGN", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot", "Rare"]
FAMILY_TO_ID = {f: i for i, f in enumerate(FAMILIES)}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

# Rows per original CSV, in alphabetical file order. Used only when the day
# cannot be read from file names (e.g. one merged file of 2,830,743 rows).
RAW_FILE_ORDER = [
    ("Friday", 225745),     # Friday-WorkingHours-Afternoon-DDos
    ("Friday", 286467),     # Friday-WorkingHours-Afternoon-PortScan
    ("Friday", 191033),     # Friday-WorkingHours-Morning (Bot)
    ("Monday", 529918),     # Monday-WorkingHours (benign only)
    ("Thursday", 288602),   # Thursday-Afternoon-Infilteration
    ("Thursday", 170366),   # Thursday-Morning-WebAttacks
    ("Tuesday", 445909),    # Tuesday (FTP/SSH-Patator)
    ("Wednesday", 692703),  # Wednesday (DoS, Heartbleed)
]


def label_to_family(label: str) -> str:
    """Map one raw CIC-IDS2017 label to its attack family."""
    l = str(label).strip().lower()
    if l == "benign":
        return "BENIGN"
    if "ddos" in l:
        return "DDoS"
    if "heartbleed" in l or "infiltration" in l or "infilteration" in l:
        return "Rare"
    if "dos" in l:
        return "DoS"
    if "portscan" in l or "port scan" in l:
        return "PortScan"
    if "patator" in l or "brute force" in l and "web" not in l:
        return "BruteForce"
    if "web" in l or "xss" in l or "sql" in l:
        return "WebAttack"
    if "bot" in l:
        return "Bot"
    return "Rare"


def _day_from_name(name: str) -> str | None:
    for d in DAYS:
        if d.lower() in name.lower():
            return d
    return None


def _standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=lambda c: re.sub(r"\s+", " ", str(c)).strip())
    df = df.rename(columns=RAW_TO_CANON)
    # raw CSV has a duplicated "Fwd Header Length" column -> pandas names it ".1"
    df = df.loc[:, ~df.columns.duplicated()]
    missing = [c for c in CANON_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing after renaming: {missing[:5]} ...")
    out = df[CANON_FEATURES].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    out["Label"] = df["Label"].astype(str).str.strip().values
    return out


def _read_file(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, encoding="latin-1", low_memory=False)


def _expand_zips(folder: str) -> None:
    for z in glob.glob(os.path.join(folder, "**", "*.zip"), recursive=True):
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                if m.lower().endswith((".csv", ".parquet")):
                    target = os.path.join(folder, "_unzipped", os.path.basename(m))
                    if not os.path.exists(target):
                        os.makedirs(os.path.dirname(target), exist_ok=True)
                        with zf.open(m) as src, open(target, "wb") as dst:
                            dst.write(src.read())


def download_from_huggingface(repo_id: str = "muzom/CIC-IDS2017",
                              local_dir: str = "data/raw") -> str:
    """Download the dataset files from Hugging Face into local_dir."""
    from huggingface_hub import snapshot_download  # pip install huggingface_hub
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=local_dir,
                      allow_patterns=["*.csv", "*.parquet", "*.zip", "**/*.csv",
                                      "**/*.parquet", "**/*.zip"],
                      # the "GeneratedLabelledFlows" copy repeats the same flows with extra
                      # columns (IPs, timestamps) - we only need the MachineLearningCSV files
                      ignore_patterns=["*GeneratedLabelledFlows*", "*TrafficLabelling*"])
    return local_dir


def load_cicids(source: str = "hf", cache: str = "data/cicids_clean.parquet",
                verbose: bool = True) -> pd.DataFrame:
    """
    Load CIC-IDS2017 from Hugging Face ("hf") or from a local folder, clean it and
    return a DataFrame with 76 features + Label + Family + Day.
    The cleaned result is cached as parquet so later runs are fast.
    """
    if cache and os.path.exists(cache):
        if verbose:
            print(f"[data] loading cached clean data from {cache}")
        df = pd.read_parquet(cache)
        df["Family"] = pd.Categorical(df["Family"], categories=FAMILIES)
        return df

    folder = download_from_huggingface() if source == "hf" else source
    _expand_zips(folder)
    files = sorted(set(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)
                       + glob.glob(os.path.join(folder, "**", "*.parquet"), recursive=True)))
    files = [f for f in files if os.path.abspath(f) != os.path.abspath(cache or "")
             and "trafficlabelling" not in f.lower() and "generatedlabelledflows" not in f.lower()
             and "demo_" not in os.path.basename(f)]
    if not files:
        raise FileNotFoundError(f"No .csv/.parquet files found in {folder}")

    parts = []
    for f in files:
        d = _standardise_columns(_read_file(f))
        d["Day"] = _day_from_name(os.path.basename(f)) or "Unknown"
        if verbose:
            print(f"[data] {os.path.basename(f)}: {len(d):,} rows, day={d['Day'].iat[0]}")
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)

    # Fallback: a single merged file -> rebuild the day from the known row counts
    if (df["Day"] == "Unknown").all() and len(df) == sum(n for _, n in RAW_FILE_ORDER):
        df["Day"] = np.repeat([d for d, _ in RAW_FILE_ORDER], [n for _, n in RAW_FILE_ORDER])

    df = clean(df, verbose=verbose)
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        df.to_parquet(cache, index=False)
    return df


def clean(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Remove inf/NaN rows and exact duplicates; add the Family column."""
    n0 = len(df)
    X = df[CANON_FEATURES].replace([np.inf, -np.inf], np.nan)
    keep = X.notna().all(axis=1)
    df = df.loc[keep].copy()
    n1 = len(df)
    df = df.drop_duplicates(subset=CANON_FEATURES + ["Label"]).reset_index(drop=True)
    n2 = len(df)
    df["Family"] = pd.Categorical(df["Label"].map(label_to_family), categories=FAMILIES)
    if verbose:
        print(f"[data] rows: {n0:,} -> {n1:,} after inf/NaN removal -> {n2:,} after de-duplication")
    return df


# ---------------------------------------------------------------------------
# 3. Sampling and splitting
# ---------------------------------------------------------------------------
def capped_sample(df: pd.DataFrame, caps: dict, default_cap: int, seed: int = 0) -> pd.DataFrame:
    """Take at most caps[family] rows of each family (keeps rare classes whole)."""
    rng = np.random.default_rng(seed)
    out = []
    for fam, g in df.groupby("Family", observed=True):
        cap = caps.get(fam, default_cap)
        if len(g) > cap:
            g = g.iloc[rng.choice(len(g), cap, replace=False)]
        out.append(g)
    return pd.concat(out).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def stratified_split(y: np.ndarray, fractions=(0.6, 0.2, 0.2), seed: int = 0):
    """Return index arrays (train, val, test) with the same class mix in each."""
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        n = len(idx)
        a = int(round(fractions[0] * n))
        b = a + int(round(fractions[1] * n))
        tr.append(idx[:a]); va.append(idx[a:b]); te.append(idx[b:])
    return tuple(rng.permutation(np.concatenate(p)) for p in (tr, va, te))


# ---------------------------------------------------------------------------
# 4. Feature preprocessing: signed log + z-score (fitted on training data only)
# ---------------------------------------------------------------------------
class Preprocessor:
    """
    Flow features are extremely skewed (bytes/s can range from 0 to 10^9).
    We apply  x' = sign(x) * log(1 + |x|)  and then standardise each feature to
    mean 0 / std 1 using statistics from the TRAINING split only.
    Features that are constant in the training split are dropped.
    """

    def __init__(self):
        self.features: list[str] = []
        self.mean = None
        self.std = None

    @staticmethod
    def _slog(X):
        return np.sign(X) * np.log1p(np.abs(X))

    def fit(self, df: pd.DataFrame, features=CANON_FEATURES):
        X = self._slog(df[features].to_numpy(np.float64))
        std = X.std(axis=0)
        keep = std > 1e-8
        self.features = [f for f, k in zip(features, keep) if k]
        self.mean = X[:, keep].mean(axis=0)
        self.std = std[keep]
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = self._slog(df[self.features].to_numpy(np.float64))
        return ((X - self.mean) / self.std).astype(np.float32)

    def to_dict(self):
        return {"features": self.features, "mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d):
        p = cls()
        p.features, p.mean, p.std = d["features"], np.array(d["mean"]), np.array(d["std"])
        return p
