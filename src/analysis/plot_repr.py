#!/usr/bin/env python
"""Figure for the representation analysis: per layer (18/24/32/36) the centered intra-minus-inter class cosine gap on
SST-3 test and on DynaSent, the λ dose at L18, and the frozen-probe DynaSent F1, for base / CE / CE+SupCon(L18) / SupCon-only.
Reads results/repr_analysis/summary.csv. Writes results/figures/repr_gap_vs_probe.png.
"""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

matplotlib.use("Agg")
RESULT = Path(__file__).resolve().parents[2] / "results"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # categorical slots 1-4, fixed order
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
LAYERS = [18, 24, 32, 36]
SERIES = [  # label, color, marker, run_name filter (regex)
    ("base (no fine-tuning)", MUTED, "D", r"^base$"),
    ("CE (LoRA), 3 seeds", BLUE, "o", r"^qwen25-3b_ce_lora_s\d+$"),
    ("CE + SupCon@L18 λ1, 3 seeds", ORANGE, "s", r"^qwen25-3b_ce_supcon_L18_lora_s\d+$"),
    ("SupCon-only@L18, 3 seeds", AQUA, "^", r"^qwen25-3b_supcon_L18_lora_s\d+$"),
    ("SupCon-only@L36 (bs64, 1 seed)", YELLOW, "v", r"^qwen25-3b_supcon_L36_lora_bs64_s42$"),
]
DOSE = [("CE", r"^qwen25-3b_ce_lora_bs64_s42$"), ("λ 0.1", r"_L18_w0\.1_lora_bs64"), ("λ 0.3", r"_L18_w0\.3_lora_bs64_s42$"), ("λ 0.3\n+MLP LoRA", r"loramlp"), ("SupCon\nonly", r"^qwen25-3b_supcon_L18_lora_bs64_s42$")]


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9); ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)


def series(df, pattern, col):
    sub = df[df.run_name.str.contains(pattern)]
    g = sub.groupby("layer")[col].agg(["mean", "std"]).reindex(LAYERS)
    return g["mean"].values, g["std"].fillna(0).values, sub.run_name.nunique()


def main():
    df = pd.read_csv(RESULT / "repr_analysis" / "summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), facecolor=SURFACE, gridspec_kw={"hspace": 0.45, "wspace": 0.26})
    (a1, a2), (a3, a4) = axes
    for ax in axes.flat:
        style(ax)
    x = np.arange(len(LAYERS))
    for ax, col, title, ylab in ((a1, "sst3_test_centered_gap", "Class separation on SST-3 test (in-domain)", "cosine gap: within-class − between-class (centered)"),
                                 (a2, "dynasent_all_centered_gap", "Class separation on DynaSent (out-of-domain)", "cosine gap (centered)"),
                                 (a4, "lr_dynasent_all_f1", "Frozen L2 logistic-regression probe per layer → DynaSent F1", "macro-F1")):
        for i, (label, color, marker, pat) in enumerate(SERIES):
            m, s, n = series(df, pat, col)
            off = (i - 2) * 0.06
            ax.errorbar(x + off, m, yerr=s if n > 1 else None, color=color, marker=marker, ms=6, lw=1.8, capsize=3, elinewidth=1.1, label=label)
        ax.set_xticks(x); ax.set_xticklabels([f"L{l}" for l in LAYERS]); ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8); ax.set_ylabel(ylab, color=INK2, fontsize=9)
    a1.set_ylim(-0.01, 0.26); a2.set_ylim(0.0, 0.055); a4.set_ylim(0.44, 0.58)
    a1.legend(loc="upper left", frameon=False, fontsize=8.5)
    # λ dose at L18 (bs64 LoRA runs, seed 42)
    vals = []
    for label, pat in DOSE:
        sub = df[df.run_name.str.contains(pat) & (df.layer == 18)]
        vals.append(float(sub.sst3_test_centered_gap.iloc[0]) if len(sub) else np.nan)
    bars = a3.bar(range(len(DOSE)), vals, color=[MUTED, ORANGE, ORANGE, ORANGE, AQUA], width=0.62, edgecolor=SURFACE, linewidth=2)
    for b, v in zip(bars, vals):
        a3.text(b.get_x() + b.get_width() / 2, v + 0.0008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, color=INK2)
    a3.set_xticks(range(len(DOSE))); a3.set_xticklabels([d[0] for d in DOSE], fontsize=9)
    a3.set_title("SupCon weight λ → separation created at L18 (SST-3, bs64, seed 42)", loc="left", fontsize=10.5, color=INK, pad=8)
    a3.set_ylabel("cosine gap at L18 (centered)", color=INK2, fontsize=9); a3.set_ylim(0, 0.03)
    fig.suptitle("CE reshapes only the top layers (L32–36); SupCon@L18 reshapes L18 in proportion to λ, but the change does not reach the top layers", x=0.07, ha="left", fontsize=11.5, color=INK)
    out = RESULT / "figures"; out.mkdir(exist_ok=True)
    fig.savefig(out / "repr_gap_vs_probe.png", dpi=160, bbox_inches="tight", facecolor=SURFACE)
    print("saved", out / "repr_gap_vs_probe.png")


if __name__ == "__main__":
    main()
