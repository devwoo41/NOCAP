#!/usr/bin/env python
"""Phase 5/6 local analysis: SupCon-layer sweep (results/summary.csv, full FT, bs32, λ0.3) per layer mean ± std over seeds,
the CE full-FT control, and - when results/probe_*/probe_layers.csv exists - the frozen-probe curve and their alignment.
Usage: python src/analysis/analyze_sweep.py      -> results/sweep_by_layer.csv + markdown tables on stdout
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_results import rows_from_run_dirs  # noqa: E402

RESULT = Path(__file__).resolve().parents[2] / "results"
COLS = ["sst3_test_f1", "dynasent_all_f1", "dynasent_r1_f1", "dynasent_r2_f1", "neutral_recall_dynasent"]


def load_runs() -> pd.DataFrame:
    df = pd.read_csv(RESULT / "summary.csv").drop_duplicates(subset="run_name", keep="last")
    extra = rows_from_run_dirs(set(df.run_name))
    if extra:
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    df["effective_bs"] = df.get("effective_bs", pd.Series(dtype=float)).fillna(32)
    return df


def fmt(r, c):
    sd = 0 if pd.isna(r[f"{c}_std"]) else r[f"{c}_std"]
    return f"{r[f'{c}_mean']:.3f} ± {sd:.3f}"


def main():
    df = load_runs()
    full32 = df[(df.lora == False) & (df.effective_bs == 32) & df.model.astype(str).str.contains("Qwen")]  # noqa: E712  (BERT is also mode=ce, lora=False)
    ctrl = full32[full32["mode"] == "ce"]
    sweep = full32[(full32["mode"] == "ce_supcon") & (full32.supcon_weight.astype(float) == 0.3)]
    if sweep.empty:
        print("no sweep runs yet (ce_supcon, full FT, bs32, λ0.3)"); return
    agg = sweep.groupby("supcon_layer")[COLS].agg(["mean", "std", "count"]); agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.sort_index(); agg.to_csv(RESULT / "sweep_by_layer.csv")
    lines = ["| SupCon layer | n | SST-3 test F1 | DynaSent all F1 | r1 | r2 | neutral recall |", "|---|---|---|---|---|---|---|"]
    if len(ctrl):
        c = ctrl[COLS].agg(["mean", "std", "count"]).T; c.columns = ["mean", "std", "count"]
        cr = {f"{k}_{s}": c.loc[k, s] for k in COLS for s in ("mean", "std")}
        lines.append(f"| CE only (control) | {len(ctrl)} | {fmt(cr, 'sst3_test_f1')} | **{fmt(cr, 'dynasent_all_f1')}** | {fmt(cr, 'dynasent_r1_f1')} | {fmt(cr, 'dynasent_r2_f1')} | {fmt(cr, 'neutral_recall_dynasent')} |")
    for l, r in agg.iterrows():
        lines.append(f"| L{int(l)} | {int(r['dynasent_all_f1_count'])} | {fmt(r, 'sst3_test_f1')} | **{fmt(r, 'dynasent_all_f1')}** | {fmt(r, 'dynasent_r1_f1')} | {fmt(r, 'dynasent_r2_f1')} | {fmt(r, 'neutral_recall_dynasent')} |")
    print("\n".join(lines))
    best = agg.dynasent_all_f1_mean.idxmax()
    print(f"\nbest SupCon layer by DynaSent F1: L{int(best)} ({agg.loc[best, 'dynasent_all_f1_mean']:.4f})")
    # paired by seed: ce_supcon(L, seed) - ce(seed).  Same seed = same batch order and head init, so this removes most seed noise.
    if len(ctrl):
        base = ctrl.set_index("seed").dynasent_all_f1
        sw = sweep.assign(delta=sweep.dynasent_all_f1.values - base.reindex(sweep.seed).values)
        pair = sw.groupby("supcon_layer").delta.agg(["mean", "std", "count"]).sort_index()
        pair.to_csv(RESULT / "sweep_paired_delta.csv")
        print("\npaired delta vs CE control (same seed), DynaSent F1:")
        print("| layer | " + " | ".join(f"s{int(x)}" for x in sorted(sw.seed.unique())) + " | mean ± std |\n|---|" + "---|" * (sw.seed.nunique() + 1))
        for l, g in sw.groupby("supcon_layer"):
            per = g.set_index("seed").delta
            print(f"| L{int(l)} | " + " | ".join(f"{per.get(x, float('nan')):+.3f}" for x in sorted(sw.seed.unique())) + f" | {pair.loc[l, 'mean']:+.4f} ± {pair.loc[l, 'std']:.4f} |")
        print(f"\nlayers with positive mean paired delta: {[int(l) for l, v in pair['mean'].items() if v > 0]}")

    for csv in sorted(RESULT.glob("probe_*/probe_layers.csv")):
        pr = pd.read_csv(csv)
        for tag, dcol, scol in (("lr (deterministic)", "lr_dynasent_all_f1", "lr_sst3_test_f1"), ("sgd (Adam, seed-noisy)", "dynasent_all_f1", "sst3_test_f1")):
            if dcol not in pr:
                continue
            band = pr[pr[dcol] >= pr[dcol].max() - 0.05].layer
            print(f"\nfrozen probe {csv.parent.name} [{tag}]: best DynaSent layer {int(pr.loc[pr[dcol].idxmax(), 'layer'])} ({pr[dcol].max():.4f}), "
                  f"band >= best-0.05: L{int(band.min())}-{int(band.max())}; best SST-3 layer {int(pr.loc[pr[scol].idxmax(), 'layer'])} ({pr[scol].max():.4f})")
            shared = pr[pr.layer.isin(agg.index)].set_index("layer")
            if len(shared) >= 3:
                rho = shared[dcol].corr(agg.loc[shared.index, "dynasent_all_f1_mean"], method="spearman")
                print(f"  Spearman(probe DynaSent F1, sweep DynaSent F1) over {len(shared)} shared layers = {rho:.3f}")


if __name__ == "__main__":
    main()
