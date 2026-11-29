#!/usr/bin/env python
"""Figure for Phase 5/6: SupCon-layer sweep (top) vs frozen linear probe per layer (bottom), same x axis (layer index).
Reads results/summary.csv (+ run folders) and results/probe_*/probe_layers.csv. Writes results/figures/sweep_vs_probe.png.
Usage: python src/analysis/plot_sweep_vs_probe.py
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_sweep import load_runs  # noqa: E402

RESULT = Path(__file__).resolve().parents[2] / "results"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"          # categorical slots 1-3 (fixed order)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)


def main():
    df = load_runs()
    q = df[(df.lora == False) & (df.effective_bs == 32) & df.model.astype(str).str.contains("Qwen")]  # noqa: E712
    ctrl = q[q["mode"] == "ce"].dynasent_all_f1
    sweep = q[(q["mode"] == "ce_supcon") & (q.supcon_weight.astype(float) == 0.3)].groupby("supcon_layer").dynasent_all_f1.agg(["mean", "std"]).sort_index()
    probes = {p.parent.name.split("_")[2]: pd.read_csv(p) for p in sorted(RESULT.glob("probe_*/probe_layers.csv"))}
    # prefer the deterministic logistic-regression probe (lr_*); fall back to the Adam probe for older files
    for k, pm in probes.items():
        if "lr_dynasent_all_f1" in pm:
            probes[k] = pm.assign(dynasent_all_f1=pm.lr_dynasent_all_f1, sst3_test_f1=pm.lr_sst3_test_f1)
    probe_kind = "L2 logistic-regression probe" if any("lr_dynasent_all_f1" in pd.read_csv(p) for p in RESULT.glob("probe_*/probe_layers.csv")) else "Adam probe"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.2), sharex=True, facecolor=SURFACE, gridspec_kw={"hspace": 0.32})
    for ax in (ax1, ax2):
        style(ax)
    # probe plateau band (layers where the frozen mean-pooled probe is within 0.05 of its best) - drawn on both panels
    if "mean" in probes:
        pm = probes["mean"]; top = pm.dynasent_all_f1.max()
        band = pm[pm.dynasent_all_f1 >= top - 0.05].layer
        for ax in (ax1, ax2):
            ax.axvspan(band.min() - 0.5, band.max() + 0.5, color=GRID, alpha=0.55, lw=0, zorder=0)
        ax1.text(band.min() - 0.3, 0.5705, f"frozen-probe peak band (L{int(band.min())}–{int(band.max())})", color=MUTED, fontsize=8.5, va="bottom")

    # --- top: sweep
    ax1.axhspan(ctrl.mean() - ctrl.std(), ctrl.mean() + ctrl.std(), color=MUTED, alpha=0.18, lw=0)
    ax1.axhline(ctrl.mean(), color=MUTED, lw=1.4, ls=(0, (4, 3)), label=f"CE only, no SupCon (control): {ctrl.mean():.3f} ± {ctrl.std():.3f}")
    ax1.errorbar(sweep.index, sweep["mean"], yerr=sweep["std"], color=BLUE, lw=2, marker="o", ms=6, capsize=3, elinewidth=1.2, ecolor=BLUE, alpha=0.95, label="CE + SupCon at layer L (full FT, λ=0.3), 3 seeds")
    best = sweep["mean"].idxmax()
    ax1.annotate(f"best L{int(best)} {sweep.loc[best, 'mean']:.3f}", (best, sweep.loc[best, "mean"]), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax1.set_ylim(0.56, 0.65); ax1.set_ylabel("DynaSent macro-F1", color=INK2, fontsize=10)
    ax1.set_title("Phase 5 — where SupCon is applied makes no measurable difference, and never beats CE alone", loc="left", fontsize=11, color=INK, pad=10)
    ax1.legend(loc="lower left", frameon=False, fontsize=9)

    # --- bottom: frozen probe
    if "mean" in probes:
        pm = probes["mean"]
        ax2.plot(pm.layer, pm.dynasent_all_f1, color=ORANGE, lw=2, marker="o", ms=4, label="mean pooling — DynaSent F1")
        ax2.plot(pm.layer, pm.sst3_test_f1, color=ORANGE, lw=1.2, ls=(0, (3, 2)), label="mean pooling — SST-3 test F1")
        b = pm.dynasent_all_f1.idxmax()
        ax2.annotate(f"best L{int(pm.layer[b])} {pm.dynasent_all_f1[b]:.3f}", (pm.layer[b], pm.dynasent_all_f1[b]), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9, color=INK)
    if "last" in probes:
        pl = probes["last"]
        ax2.plot(pl.layer, pl.dynasent_all_f1, color=AQUA, lw=2, marker="s", ms=4, label="last-token pooling — DynaSent F1")
    ax2.set_ylim(0.2, 0.72); ax2.set_ylabel(f"macro-F1 ({probe_kind} on frozen layer)", color=INK2, fontsize=10)
    ax2.set_xlabel("Qwen2.5-3B hidden state index (0 = embeddings, 36 = last block)", color=INK2, fontsize=10)
    ax2.set_xticks(range(0, 37, 4))
    ax2.set_title(f"Phase 6 — in the frozen model sentiment is most linearly readable around L{int(band.min())}–{int(band.max())} (best L{int(pm.layer[pm.dynasent_all_f1.idxmax()])})", loc="left", fontsize=11, color=INK, pad=10)
    ax2.legend(loc="lower right", frameon=False, fontsize=9, ncol=1)

    out = RESULT / "figures"; out.mkdir(exist_ok=True)
    fig.savefig(out / "sweep_vs_probe.png", dpi=160, bbox_inches="tight", facecolor=SURFACE)
    print("saved", out / "sweep_vs_probe.png")


if __name__ == "__main__":
    main()
