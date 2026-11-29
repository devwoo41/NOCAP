#!/usr/bin/env python
"""Paper figures, drawn from the result files (same sources as build_numbers.py). Output: results/figures/*.pdf"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
FIG = ROOT / "results" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
SWEEP_LAYERS = [4, 8, 12, 14, 16, 18, 20, 24, 28, 32, 36]
REPR_LAYERS = [18, 24, 32, 36]
# categorical palette (validated with the dataviz validator, light mode): blue, orange, aqua, yellow, magenta
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#e6e5e0"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "legend.fontsize": 7, "pdf.fonttype": 42, "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"]})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.6)


S = pd.read_csv(RES / "summary.csv").drop_duplicates("run_name", keep="last")
PR = {p: pd.read_csv(RES / f"probe_qwen25-3b_{p}_s42" / "probe_layers.csv") for p in ("mean", "last")}

# ----------------------------------------------------------------------------- Figure 1: frozen probe curve vs. SupCon layer sweep
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.4), gridspec_kw={"wspace": 0.3})
for i, (p, lab) in enumerate((("mean", "mean pooling"), ("last", "last token"))):
    df = PR[p]
    a.plot(df.layer, df.lr_dynasent_all_f1, color=C[i], lw=1.6, marker="o", ms=2.2, label=f"DynaSent, {lab}")
    a.plot(df.layer, df.lr_sst3_test_f1, color=C[i], lw=1.0, ls="--", marker="s", ms=2.0, alpha=0.75, label=f"SST-3 test, {lab}")
best = PR["mean"].loc[PR["mean"].lr_dynasent_all_f1.idxmax()]
a.annotate(f"L{int(best.layer)}: {best.lr_dynasent_all_f1:.3f}", (best.layer, best.lr_dynasent_all_f1), xytext=(6, 8), textcoords="offset points", fontsize=7, color=INK)
a.set_xlabel("layer $\\ell$ (frozen Qwen2.5-3B)"); a.set_ylabel("macro-F1 of linear probe on $h_\\ell$"); a.set_xlim(0, 36); a.set_xticks([0, 6, 12, 18, 24, 30, 36]); a.set_ylim(0.2, 0.72)
a.legend(loc="lower right", ncol=1); a.set_title("(a) Linear decodability by layer (frozen model)", fontsize=8, loc="left", color=INK); style(a)

ctrl = S[S.run_name.str.fullmatch(r"qwen25-3b_ce_full_bs32_s\d+")].set_index("seed").dynasent_all_f1
means, stds, deltas = [], [], []
for L in SWEEP_LAYERS:
    d = S[S.run_name.str.fullmatch(rf"qwen25-3b_ce_supcon_L{L}_w0\.3_full_bs32_s\d+")].set_index("seed").dynasent_all_f1
    means.append(d.mean()); stds.append(d.std(ddof=1)); deltas.append((d - ctrl).mean())
b.axhspan(ctrl.mean() - ctrl.std(ddof=1), ctrl.mean() + ctrl.std(ddof=1), color=C[0], alpha=0.12, lw=0)
b.axhline(ctrl.mean(), color=C[0], lw=1.2, label=f"CE only (control): {ctrl.mean():.3f} $\\pm$ {ctrl.std(ddof=1):.3f}")
b.errorbar(SWEEP_LAYERS, means, yerr=stds, color=C[1], lw=1.6, marker="o", ms=3, capsize=2, elinewidth=0.8, label="CE + 0.3$\\cdot$SupCon at layer $\\ell$")
b.set_xlabel("SupCon layer $\\ell$ (full fine-tuning, 3 seeds)"); b.set_ylabel("DynaSent macro-F1"); b.set_xlim(0, 38); b.set_xticks([4, 8, 12, 16, 20, 24, 28, 32, 36]); b.set_ylim(0.56, 0.66)
b.legend(loc="lower left"); b.set_title("(b) Fine-tuning with SupCon at layer $\\ell$", fontsize=8, loc="left", color=INK); style(b)
fig.savefig(FIG / "fig_probe_sweep.pdf", bbox_inches="tight"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 2: representation geometry and probes per checkpoint
R = pd.read_csv(RES / "repr_analysis" / "summary.csv")
groups = [("base", ["base"], "base (no FT)"),
          ("ce", [f"qwen25-3b_ce_lora_s{s}" for s in (42, 1, 2)], "CE"),
          ("cesc", [f"qwen25-3b_ce_supcon_L18_lora_s{s}" for s in (42, 1, 2)], "CE + SupCon@L18 ($\\lambda$=1)"),
          ("sc", [f"qwen25-3b_supcon_L18_lora_s{s}" for s in (42, 1, 2)], "SupCon-only@L18"),
          ("sc36", ["qwen25-3b_supcon_L36_lora_bs64_s42"], "SupCon-only@L36")]
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.3), gridspec_kw={"wspace": 0.38})
for (key, runs, lab), col in zip(groups, C):
    sub = R[R.run_name.isin(runs)]
    g = sub.groupby("layer")
    for ax, metric in zip(axes, ("sst3_test_centered_gap", "dynasent_all_centered_gap", "lr_dynasent_all_f1")):
        m = g[metric].mean().reindex(REPR_LAYERS); s = g[metric].std(ddof=1).reindex(REPR_LAYERS).fillna(0)
        ax.errorbar(REPR_LAYERS, m.values, yerr=s.values, color=col, lw=1.5, marker="o", ms=3, capsize=1.5, elinewidth=0.7, label=lab)
titles = ["(a) separation gap, SST-3 test", "(b) separation gap, DynaSent", "(c) LR probe, DynaSent F1"]
ylabels = ["mean cos(same class) $-$ mean cos(diff.\\ class)", "", "macro-F1"]
for ax, t, yl in zip(axes, titles, ylabels):
    ax.set_title(t, fontsize=7.5, loc="left", color=INK); ax.set_xlabel("layer"); ax.set_xticks(REPR_LAYERS); ax.set_ylabel(yl, fontsize=7); style(ax)
axes[0].set_ylim(-0.01, 0.25); axes[1].set_ylim(-0.005, 0.06); axes[2].set_ylim(0.44, 0.58)
b24 = R[(R.run_name == "base") & (R.layer == 24)].lr_dynasent_all_f1.iloc[0]
axes[2].axhline(b24, color=INK2, lw=0.6, ls=":"); axes[2].text(36.4, b24, "base L24", fontsize=6, color=INK2, va="center", ha="left")
axes[0].legend(loc="upper left", fontsize=6.2)
fig.savefig(FIG / "fig_repr.pdf", bbox_inches="tight"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 3: BERT-SST-2 confidence on Reddit sentences, by Claude label
preds = [json.loads(l) for l in open(ROOT / "results" / "reddit" / "reddit_bert_sst2_preds.jsonl")]
fig, ax = plt.subplots(figsize=(3.2, 1.9))
bins = np.linspace(0.5, 1.0, 21)
polar = [p["bert_conf"] for p in preds if p["claude_label"] != "neutral"]; neu = [p["bert_conf"] for p in preds if p["claude_label"] == "neutral"]
ax.hist(polar, bins=bins, color=C[0], alpha=0.85, label=f"polar (n={len(polar)})", lw=0)
ax.hist(neu, bins=bins, color=C[1], alpha=0.85, label=f"neutral (n={len(neu)})", lw=0)
ax.set_xlabel("BERT-SST-2 confidence $\\max(p_{pos}, p_{neg})$"); ax.set_ylabel("sentences"); ax.legend(loc="upper left", title="Claude 3-class label", title_fontsize=7); style(ax)
fig.savefig(FIG / "fig_bert_conf.pdf", bbox_inches="tight"); plt.close(fig)
print("figures written to", FIG)
