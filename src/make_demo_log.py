"""Builds a small demo log from test-period blocks.

Run from the project root:
    python src/make_demo_log.py
"""

import re
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_LOG = ROOT / "data" / "raw" / "HDFS.log"
TEST_PATH = ROOT / "data" / "test.pkl"
VOCAB_PATH = ROOT / "models" / "event_vocabulary.pkl"
OUT_DIR = ROOT / "data" / "demo"

N_NORMAL = 180
N_ANOMALY_UNKNOWN = 10   # anomalies containing an event never seen in normal training
N_ANOMALY_KNOWN = 10     # anomalies made only of known events
SEED = 42

BLK_RE = re.compile(r"blk_-?\d+")


def main():
    test = pd.read_pickle(TEST_PATH)
    known_events = set(joblib.load(VOCAB_PATH)["event_to_index"])

    has_unknown = test["events"].apply(lambda s: any(e not in known_events for e in s))
    normal = test[test["label"] == 0]
    anomaly_unknown = test[(test["label"] == 1) & has_unknown]
    anomaly_known = test[(test["label"] == 1) & ~has_unknown]

    picked = pd.concat([
        normal.sample(n=N_NORMAL, random_state=SEED),
        anomaly_unknown.sample(n=min(N_ANOMALY_UNKNOWN, len(anomaly_unknown)), random_state=SEED),
        anomaly_known.sample(n=min(N_ANOMALY_KNOWN, len(anomaly_known)), random_state=SEED),
    ])
    wanted = set(picked.index)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kept = 0

    with open(RAW_LOG, encoding="utf-8", errors="ignore") as src, \
         open(OUT_DIR / "demo_hdfs.log", "w", encoding="utf-8") as out:
        for line in src:
            if any(b in wanted for b in BLK_RE.findall(line)):
                out.write(line)
                kept += 1

    labels = picked[["label"]].rename_axis("block_id").reset_index()
    labels.to_csv(OUT_DIR / "demo_labels.csv", index=False)

    print(f"Blocks: {len(picked)} ({int(picked['label'].sum())} anomalies)")
    print(f"Log lines written: {kept}")
    print("Saved to", OUT_DIR)


if __name__ == "__main__":
    main()
