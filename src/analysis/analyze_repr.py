#!/usr/bin/env python
"""Local aggregation of results/repr_analysis/summary.csv: per (mode, layer) mean over seeds of the centered cosine gap,
silhouette and frozen-probe F1, printed as markdown.   Usage: python src/analysis/analyze_repr.py
"""
from pathlib import Path

import pandas as pd

RESULT = Path(__file__).resolve().parents[2] / "results"
COLS = ["sst3_test_centered_gap", "dynasent_all_centered_gap", "sst3_test_centered_silhouette", "dynasent_all_centered_silhouette", "probe_sst3_test_f1", "probe_dynasent_all_f1", "probe_dynasent_neutral_recall",
        "lr_sst3_test_f1", "lr_dynasent_all_f1", "lr_dynasent_neutral_recall"]


def label(r):
    m = r["mode"]
    if m == "base":
        return "base (no fine-tuning)"
    s = m + (f" L{int(r['supcon_layer'])}" if m != "ce" and pd.notna(r["supcon_layer"]) and r["supcon_layer"] != "" else "")
    s += f" λ{float(r['supcon_weight']):g}" if m == "ce_supcon" and pd.notna(r["supcon_weight"]) and r["supcon_weight"] != "" else ""
    s += " +MLP" if str(r.get("lora_mlp")).lower() == "true" else ""
    return s + (f" bs{int(r['effective_bs'])}" if pd.notna(r["effective_bs"]) and r["effective_bs"] != "" else "")


def main():
    csv = RESULT / "repr_analysis" / "summary.csv"
    if not csv.exists():
        print("no results/repr_analysis/summary.csv yet"); return
    df = pd.read_csv(csv); df["group"] = df.apply(label, axis=1)
    cols = [c for c in COLS if c in df]
    agg = df.groupby(["group", "layer"])[cols].agg(["mean", "std", "count"]); agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.to_csv(RESULT / "repr_analysis" / "summary_by_group.csv")
    has_lr = "lr_dynasent_all_f1" in df
    print("| checkpoint | layer | n | cos gap SST-3 (centered) | cos gap DynaSent (centered) | silhouette DynaSent | " + ("LR probe F1 SST-3 | LR probe F1 DynaSent | LR probe neutral recall | Adam probe F1 DynaSent |" if has_lr else "probe F1 SST-3 | probe F1 DynaSent | probe neutral recall |"))
    print("|---|---|---|---|---|---|---|---|---|" + ("---|" if has_lr else ""))
    for (g, l), r in agg.iterrows():
        f = lambda c: f"{r[c + '_mean']:.3f}" + (f" ± {r[c + '_std']:.3f}" if r[c + '_count'] > 1 and pd.notna(r[c + '_std']) else "")  # noqa: E731
        tail = (f"{f('lr_sst3_test_f1')} | **{f('lr_dynasent_all_f1')}** | {f('lr_dynasent_neutral_recall')} | {f('probe_dynasent_all_f1')} |" if has_lr
                else f"{f('probe_sst3_test_f1')} | **{f('probe_dynasent_all_f1')}** | {f('probe_dynasent_neutral_recall')} |")
        print(f"| {g} | L{int(l)} | {int(r['probe_dynasent_all_f1_count'])} | {f('sst3_test_centered_gap')} | {f('dynasent_all_centered_gap')} | {f('dynasent_all_centered_silhouette')} | " + tail)


if __name__ == "__main__":
    main()
