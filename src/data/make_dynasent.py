#!/usr/bin/env python
"""Download DynaSent v1.1 (Potts et al., 2021) and write the 3-class test sets as CSV.

Source: https://github.com/cgpotts/dynasent (dynasent-v1.1.zip). gold_label is one of
positive / negative / neutral / mixed; `mixed` is dropped so labels match SST-3.

Output (next to this file):
    data/dynasent/r1_test.csv, r2_test.csv   columns: text, label, label_name, round, text_id
    data/dynasent/r1_dev.csv,  r2_dev.csv    (same format; optional use)
    data/dynasent/stats.json
Run:  python src/data/make_dynasent.py   (skips if files already exist; --force to rebuild)
"""
import argparse
import io
import json
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "dynasent"
URL = "https://raw.githubusercontent.com/cgpotts/dynasent/main/dynasent-v1.1.zip"
LABEL_NAMES = ["negative", "neutral", "positive"]
LABEL_TO_ID = {n: i for i, n in enumerate(LABEL_NAMES)}
FILES = {("r1", "test"): "round01-yelp-test", ("r1", "dev"): "round01-yelp-dev",
         ("r2", "test"): "round02-dynabench-test", ("r2", "dev"): "round02-dynabench-dev"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if (OUT_DIR / "r2_test.csv").exists() and not args.force:
        print(f"DynaSent already exists in {OUT_DIR} (use --force to rebuild)")
        return

    print("downloading", URL)
    req = urllib.request.Request(URL, headers={"User-Agent": "teto-sentiment-research/0.1"})
    with urllib.request.urlopen(req, timeout=180) as r:
        blob = r.read()
    zf = zipfile.ZipFile(io.BytesIO(blob))
    names = {Path(n).name: n for n in zf.namelist() if n.endswith(".jsonl")}
    stats = {}
    for (rnd, split), tag in FILES.items():
        member = next(n for base, n in names.items() if tag in base)
        rows = []
        for line in zf.read(member).decode("utf-8").splitlines():
            d = json.loads(line)
            gold = d.get("gold_label")
            if gold not in LABEL_TO_ID:  # drops 'mixed' and missing
                continue
            rows.append({"text": d["sentence"], "label": LABEL_TO_ID[gold], "label_name": gold, "round": rnd, "text_id": d.get("text_id")})
        df = pd.DataFrame(rows)
        df.to_csv(OUT_DIR / f"{rnd}_{split}.csv", index=False)
        dist = Counter(df["label_name"])
        stats[f"{rnd}_{split}"] = {"n": len(df), **{k: dist[k] for k in LABEL_NAMES}}
        print(f"{rnd}_{split:4s} n={len(df):5d}  " + "  ".join(f"{k}={dist[k]}" for k in LABEL_NAMES))
    (OUT_DIR / "stats.json").write_text(json.dumps({"source": URL, "label_names": LABEL_NAMES, "mixed_dropped": True, "splits": stats}, indent=2))
    print("saved to", OUT_DIR)


if __name__ == "__main__":
    main()
