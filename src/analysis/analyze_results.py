#!/usr/bin/env python
"""Local analysis of results/summary.csv: de-duplicate runs, aggregate over seeds (mean +- std), write results/summary_by_model.csv
and print a markdown table.   Usage: python src/analysis/analyze_results.py
"""
from pathlib import Path

import pandas as pd

RESULT = Path(__file__).resolve().parents[2] / "results"
COLS = ["sst3_test_acc", "sst3_test_f1", "dynasent_r1_f1", "dynasent_r2_f1", "dynasent_all_acc", "dynasent_all_f1", "neutral_recall_dynasent"]


def rows_from_run_dirs(known: set) -> list:
    """Rebuild summary rows for run folders whose metrics.json exists but whose summary.csv row was lost
    (2026-11-24: the ce_full row vanished when the Colab VM disk filled up)."""
    rows = []
    for mj in sorted(RESULT.glob("*/metrics.json")):
        rec = pd.read_json(mj, typ="series") if False else __import__("json").loads(mj.read_text())
        if rec["run_name"] in known or rec["config"].get("quick") or "metrics" not in rec:
            continue  # probe_*/metrics.json has per_layer scores, not a training run
        c, m = rec["config"], rec["metrics"]; extra = m.get("head_on_supcon_layer")
        rows.append({"run_name": rec["run_name"], "model": c.get("model"), "mode": c.get("mode"), "seed": c.get("seed"),
                     "supcon_layer": c.get("supcon_layer", ""), "supcon_weight": c.get("supcon_weight", ""), "temperature": c.get("temperature", ""),
                     "lora": c.get("lora", ""), "lora_mlp": c.get("lora_mlp", ""), "effective_bs": (c.get("bs") or 0) * (c.get("grad_accum") or 1), "epochs": c.get("epochs", ""),
                     "sst3_test_acc": m["sst3_test"]["accuracy"], "sst3_test_f1": m["sst3_test"]["macro_f1"],
                     "dynasent_r1_acc": m["dynasent_r1"]["accuracy"], "dynasent_r1_f1": m["dynasent_r1"]["macro_f1"],
                     "dynasent_r2_acc": m["dynasent_r2"]["accuracy"], "dynasent_r2_f1": m["dynasent_r2"]["macro_f1"],
                     "dynasent_all_acc": m["dynasent_all"]["accuracy"], "dynasent_all_f1": m["dynasent_all"]["macro_f1"],
                     "neutral_recall_dynasent": m["dynasent_all"]["per_class_recall"]["neutral"],
                     "supcon_layer_head_sst3_f1": extra["sst3_test"]["macro_f1"] if extra else "",
                     "supcon_layer_head_dynasent_f1": extra["dynasent_all"]["macro_f1"] if extra else "",
                     "elapsed_min": rec["elapsed_min"], "gpu": rec["env"].get("gpu", "cpu"), "finished_at": rec["finished_at"], "rebuilt_from": "metrics.json"})
    return rows


def main():
    df = pd.read_csv(RESULT / "summary.csv").drop_duplicates(subset="run_name", keep="last")
    extra = rows_from_run_dirs(set(df.run_name))
    if extra:
        print(f"rows rebuilt from metrics.json (missing in summary.csv): {[r['run_name'] for r in extra]}")
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    if "effective_bs" not in df:
        df["effective_bs"] = float("nan")
    df["effective_bs"] = df["effective_bs"].fillna(32)  # first-round runs (bs 16 x accum 2) predate the column
    df["group"] = df.apply(lambda r: f"{r['model'].split('/')[-1]} | {r['mode']}"
                           + (f" (L{int(r['supcon_layer'])}" + (f", λ{r['supcon_weight']:g}" if r["mode"] == "ce_supcon" and pd.notna(r.get("supcon_weight")) else "") + ")" if r["mode"] != "ce" else "")
                           + (" LoRA" + ("+MLP" if r.get("lora_mlp") is True else "") if r["lora"] else " full")
                           + f" bs{int(r['effective_bs'])}", axis=1)
    agg = df.groupby("group")[COLS].agg(["mean", "std", "count"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.sort_values("dynasent_all_f1_mean", ascending=False)
    agg.to_csv(RESULT / "summary_by_model.csv")
    lines = ["| model | n seeds | SST-3 test F1 | DynaSent all F1 | DynaSent r1 F1 | DynaSent r2 F1 | neutral recall (DynaSent) |", "|---|---|---|---|---|---|---|"]
    for g, r in agg.iterrows():
        f = lambda c: f"{r[c + '_mean']:.3f} ± {0 if pd.isna(r[c + '_std']) else r[c + '_std']:.3f}"  # noqa: E731
        lines.append(f"| {g} | {int(r['sst3_test_f1_count'])} | {f('sst3_test_f1')} | **{f('dynasent_all_f1')}** | {f('dynasent_r1_f1')} | {f('dynasent_r2_f1')} | {f('neutral_recall_dynasent')} |")
    print("\n".join(lines))
    print("\nper-run:")
    print(df[["run_name", "seed", "sst3_test_f1", "dynasent_all_f1", "neutral_recall_dynasent", "supcon_layer_head_dynasent_f1", "elapsed_min"]].to_string(index=False))
    tune = df[df.effective_bs == 64].copy()
    if len(tune):
        ctrl = tune[(tune["mode"] == "ce") & (tune["lora"] == True)]  # noqa: E712
        base = float(ctrl.dynasent_all_f1.iloc[0]) if len(ctrl) else float("nan")
        tune["delta_vs_ce_lora_bs64"] = (tune.dynasent_all_f1 - base).round(4)
        print(f"\ntuning grid (effective bs 64, seed 42; delta vs CE LoRA bs64 = {base:.4f}):")
        print(tune.sort_values("dynasent_all_f1", ascending=False)[["run_name", "sst3_test_f1", "dynasent_all_f1", "delta_vs_ce_lora_bs64", "neutral_recall_dynasent", "supcon_layer_head_dynasent_f1", "elapsed_min"]].to_string(index=False))
    return "\n".join(lines)


if __name__ == "__main__":
    main()
