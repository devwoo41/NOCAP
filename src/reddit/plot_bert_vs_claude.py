#!/usr/bin/env python
"""Figures for Phase 3 (BERT-base-SST-2 vs Claude Fable 5.1 labels) -> results/phase3/figures/*.png

Usage: python src/reddit/plot_bert_vs_claude.py [--preds results/reddit/reddit_bert_sst2_preds.jsonl]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# palette (validated default): categorical fixed order, sequential blue ramp, text tokens, surface
SERIES = {"negative": "#2a78d6", "neutral": "#eb6834", "positive": "#1baf7a"}
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e4df"
LABELS = ["negative", "neutral", "positive"]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "axes.titlecolor": TEXT, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "legend.frameon": False})


def confusion(ax, rows):
    m = np.zeros((3, 2), dtype=int)
    for r in rows:
        m[LABELS.index(r["claude_label"]), ["negative", "positive"].index(r["bert_pred"])] += 1
    cmap = LinearSegmentedColormap.from_list("seqblue", SEQ)
    ax.imshow(m, cmap=cmap, vmin=0, vmax=m.max(), aspect="auto")
    ax.grid(False)
    for i in range(3):
        for j in range(2):
            frac = m[i, j] / m[i].sum()
            ax.text(j, i, f"{m[i, j]}\n({frac:.0%})", ha="center", va="center", color=("#f0efec" if m[i, j] > 0.55 * m.max() else TEXT), fontsize=11)
    ax.set_xticks([0, 1], ["BERT: negative", "BERT: positive"]); ax.set_yticks([0, 1, 2], [f"Claude: {l}" for l in LABELS])
    ax.set_title("Confusion (rows: Claude 3-class, cols: BERT 2-class)", loc="left", fontsize=10.5)
    for s in ax.spines.values():
        s.set_visible(False)


def conf_hists(axes, rows):
    bins = np.arange(0.5, 1.0001, 0.025)
    for ax, lab in zip(axes, LABELS):
        c = np.array([r["bert_conf"] for r in rows if r["claude_label"] == lab])
        ax.hist(c, bins=bins, color=SERIES[lab], edgecolor=SURFACE, linewidth=1.5)
        share = (c >= 0.9).mean()
        ax.set_title(f"Claude = {lab}  (n={len(c)})", loc="left", fontsize=10)
        ax.text(0.02, 0.95, f"conf >= 0.9: {share:.0%}\nmean {c.mean():.3f}", transform=ax.transAxes, va="top", color=TEXT2, fontsize=9)
        ax.set_xlim(0.5, 1.0); ax.set_xlabel("BERT confidence (max softmax)")
    axes[0].set_ylabel("sentences")


def domain_bars(ax, rows):
    doms = ["movie", "product"]
    acc = []
    for d in doms:
        pol = [r for r in rows if r["domain"] == d and r["claude_label"] != "neutral"]
        acc.append(np.mean([r["bert_pred"] == r["claude_label"] for r in pol]))
    bars = ax.bar(doms, acc, width=0.5, color=SERIES["negative"], edgecolor=SURFACE)
    for b, a in zip(bars, acc):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.01, f"{a:.3f}", ha="center", va="bottom", color=TEXT, fontsize=10)
    ax.set_ylim(0, 1.05); ax.set_ylabel("agreement with Claude (polar sentences)")
    ax.set_title("Polar-sentence agreement by domain", loc="left", fontsize=10.5)


def threshold_curve(ax, res):
    sw = res["three_class"]["threshold_sweep"]
    x = [s["conf_threshold_for_neutral"] for s in sw]
    ax.plot(x, [s["acc3"] for s in sw], color=SERIES["negative"], linewidth=2, label="3-class accuracy")
    ax.plot(x, [s["macro_f1_3"] for s in sw], color=SERIES["neutral"], linewidth=2, label="3-class macro-F1")
    base = res["three_class"]["acc_no_neutral_option"]
    ax.axhline(base, color=TEXT2, linestyle="--", linewidth=1.2)
    ax.text(x[0], base - 0.022, f"no neutral option: acc {base:.3f}", color=TEXT2, fontsize=9)
    ax.text(x[-1], sw[-1]["acc3"] + 0.006, "acc", color=SERIES["negative"], fontsize=9, ha="right")
    ax.text(x[-1], sw[-1]["macro_f1_3"] - 0.02, "macro-F1", color=SERIES["neutral"], fontsize=9, ha="right")
    ax.set_xlabel("rule: BERT confidence < threshold -> predict neutral"); ax.set_ylabel("score on 300 Reddit sentences")
    ax.set_ylim(0.45, 0.75); ax.legend(loc="lower left", fontsize=9)
    ax.set_title("Confidence threshold -> neutral? (barely helps)", loc="left", fontsize=10.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=str(PROJECT_ROOT / "results" / "reddit" / "reddit_bert_sst2_preds.jsonl"))
    ap.add_argument("--result", default=None, help="results/phase3/*.json (default: latest)")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results" / "phase3" / "figures"))
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.preds, encoding="utf-8")]
    res_path = Path(args.result) if args.result else sorted((PROJECT_ROOT / "results" / "phase3").glob("bert_sst2_vs_claude_*.json"))[-1]
    res = json.load(open(res_path))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.5, wspace=0.42)
    confusion(fig.add_subplot(gs[0, 0]), rows)
    domain_bars(fig.add_subplot(gs[0, 1]), rows)
    threshold_curve(fig.add_subplot(gs[0, 2]), res)
    conf_hists([fig.add_subplot(gs[1, i]) for i in range(3)], rows)
    fig.suptitle("BERT-base-SST-2 (binary) vs Claude Fable 5.1 (3-class) on 300 Reddit sentences", x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.savefig(out / "bert_vs_claude_overview.png", dpi=150, bbox_inches="tight")

    for name, fn in (("confusion_heatmap", confusion), ("domain_accuracy", domain_bars)):
        f, ax = plt.subplots(figsize=(6, 4.2)); fn(ax, rows); f.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight"); plt.close(f)
    f, ax = plt.subplots(figsize=(6.5, 4.2)); threshold_curve(ax, res); f.savefig(out / "threshold_sweep.png", dpi=150, bbox_inches="tight"); plt.close(f)
    f, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True); conf_hists(axes, rows); f.savefig(out / "confidence_by_claude_label.png", dpi=150, bbox_inches="tight"); plt.close(f)
    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
