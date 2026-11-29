#!/usr/bin/env python
"""Make SST-3 from SST-5.

SST-5 (Hugging Face `SetFit/sst5`, sentence level) has labels 0..4:
    0 very negative, 1 negative, 2 neutral, 3 positive, 4 very positive
SST-3 collapses them to three classes:
    {0, 1} -> 0 negative,  {2} -> 1 neutral,  {3, 4} -> 2 positive

Output (next to this file):
    data/sst3/train.csv, valid.csv, test.csv   columns: text, label, label_name, sst5_label
    data/sst3/stats.json                        row counts and label distribution per split
Run:  python src/data/make_sst3.py        (skips if files already exist; --force to rebuild)
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from datasets import load_dataset

OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "sst3"
LABEL_NAMES = ["negative", "neutral", "positive"]
SST5_TO_SST3 = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2}
SPLITS = {"train": "train", "valid": "validation", "test": "test"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if (OUT_DIR / "test.csv").exists() and not args.force:
        print(f"SST-3 already exists in {OUT_DIR} (use --force to rebuild)")
        return

    sst5 = load_dataset("SetFit/sst5")
    stats = {}
    for out_name, hf_name in SPLITS.items():
        ds = sst5[hf_name]
        df = pd.DataFrame({"text": ds["text"], "sst5_label": ds["label"]})
        df["label"] = df["sst5_label"].map(SST5_TO_SST3)
        df["label_name"] = df["label"].map(lambda i: LABEL_NAMES[i])
        df = df[["text", "label", "label_name", "sst5_label"]]
        df.to_csv(OUT_DIR / f"{out_name}.csv", index=False)
        dist = Counter(df["label_name"])
        stats[out_name] = {"n": len(df), **{k: dist[k] for k in LABEL_NAMES}}
        print(f"{out_name:5s} n={len(df):5d}  " + "  ".join(f"{k}={dist[k]}" for k in LABEL_NAMES))
    (OUT_DIR / "stats.json").write_text(json.dumps({"mapping": SST5_TO_SST3, "label_names": LABEL_NAMES, "splits": stats}, indent=2))
    print("saved to", OUT_DIR)


if __name__ == "__main__":
    main()
