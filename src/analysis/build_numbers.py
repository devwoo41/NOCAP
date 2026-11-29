#!/usr/bin/env python
"""Build every number, LaTeX macro and table used in the paper from the result files.

Sources (all produced by the experiments, nothing typed by hand):
  results/summary.csv                       one row per training run (Colab)
  results/<run>/metrics.json                confusion matrices, SupCon-layer heads (round-1 runs)
  results/<run>/history.csv                 per-epoch losses
  results/dynasent_predictions_merged.csv   per-sentence majority-vote predictions (round-1 models)
  results/probe_qwen25-3b_{mean,last}_s42/probe_layers.csv   frozen layer-wise probes
  results/repr_analysis/summary.csv + <run>.json             representation analysis
  results/phase3/bert_sst2_vs_claude_*.json, src/reddit/data/...        Reddit case study
Outputs: results/generated/numbers.tex (macros), results/generated/tab_*.tex (tables), results/generated/numbers.json
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "results" / "generated"
OUT.mkdir(parents=True, exist_ok=True)
LABELS = ["negative", "neutral", "positive"]
SWEEP_LAYERS = [4, 8, 12, 14, 16, 18, 20, 24, 28, 32, 36]
REPR_LAYERS = [18, 24, 32, 36]

M = {}          # macro name -> LaTeX string
J = {}          # same numbers, raw, for numbers.json


WORDS = "zero one two three four five six seven eight nine".split()


def mac(name, value, raw=None):
    name = re.sub(r"\d", lambda m: WORDS[int(m.group())].capitalize(), name)  # LaTeX macro names cannot contain digits
    assert re.fullmatch(r"[A-Za-z]+", name), name
    M[name] = str(value)
    J[name] = value if raw is None else raw


def f3(x):
    return f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


def pm(vals, nd=3):
    vals = np.asarray(vals, dtype=float)
    s = vals.std(ddof=1) if len(vals) > 1 else float("nan")
    return (f"{vals.mean():.{nd}f} $\\pm$ {s:.{nd}f}" if len(vals) > 1 else f"{vals.mean():.{nd}f}")


def pts(x, nd=1):
    """difference in F1 points (x100) with sign."""
    return f"{x * 100:+.{nd}f}"


def pct(x, nd=0):
    return f"{x * 100:.{nd}f}\\%"


def esc(s):
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


# ----------------------------------------------------------------------------- training runs
S = pd.read_csv(RES / "summary.csv").drop_duplicates("run_name", keep="last").reset_index(drop=True)
mac("nRuns", len(S))


def runs(pattern, n=None):
    df = S[S.run_name.str.fullmatch(pattern)].sort_values("seed")
    if n is not None:
        assert len(df) == n, (pattern, len(df), list(df.run_name))
    return df


G = {
    "bert": runs(r"bert_base_ce_s\d+", 3),
    "ce_lora": runs(r"qwen25-3b_ce_lora_s\d+", 3),
    "cesc_lora": runs(r"qwen25-3b_ce_supcon_L18_lora_s\d+", 3),
    "sc_lora": runs(r"qwen25-3b_supcon_L18_lora_s\d+", 3),
    "ce_full": runs(r"qwen25-3b_ce_full_bs32_s\d+", 3),
}
for L in SWEEP_LAYERS:
    G[f"sweep{L}"] = runs(rf"qwen25-3b_ce_supcon_L{L}_w0\.3_full_bs32_s\d+", 3)

COLS = {"sst3": "sst3_test_f1", "r1": "dynasent_r1_f1", "r2": "dynasent_r2_f1", "dyn": "dynasent_all_f1", "neu": "neutral_recall_dynasent", "acc": "dynasent_all_acc", "sst3acc": "sst3_test_acc"}
for key, df in G.items():
    for short, col in COLS.items():
        name = f"{key}{short}".replace("_", "")
        mac(f"v{name}Mean", f3(df[col].mean()), float(df[col].mean()))
        mac(f"v{name}Std", f3(df[col].std(ddof=1)), float(df[col].std(ddof=1)))
        mac(f"v{name}Pm", pm(df[col]))

# round-1 main comparison (Table 1)
main_rows = [("BERT-base, CE (full FT)", "bert"), ("Qwen2.5-3B, CE (LoRA)", "ce_lora"), ("Qwen2.5-3B, CE+SupCon@L18, $\\lambda{=}1$ (LoRA)", "cesc_lora"), ("Qwen2.5-3B, SupCon-only@L18 (LoRA), head on L36", "sc_lora")]
# SupCon-only with the head on the SupCon layer (from metrics.json)
sc_head = []
for s in (42, 1, 2):
    m = json.load(open(RES / f"qwen25-3b_supcon_L18_lora_s{s}" / "metrics.json"))["metrics"]["head_on_supcon_layer"]
    sc_head.append({k: v["macro_f1"] for k, v in m.items()} | {"neu": m["dynasent_all"]["per_class_recall"]["neutral"], "r1": m["dynasent_r1"]["macro_f1"], "r2": m["dynasent_r2"]["macro_f1"]})
sc_head = pd.DataFrame(sc_head)
mac("vscheadDynPm", pm(sc_head.dynasent_all)); mac("vscheadSstPm", pm(sc_head.sst3_test)); mac("vscheadDynMean", f3(sc_head.dynasent_all.mean()))
mac("vscheadNeuPm", pm(sc_head.neu, 2))
mac("vscheadMinusLast", pts(sc_head.dynasent_all.mean() - G["sc_lora"].dynasent_all_f1.mean()))

with open(OUT / "tab_main.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n")
    f.write("Model & SST-3 test F1 & \\textbf{DynaSent F1} & Neutral recall \\\\\n\\midrule\n")
    for label, key in main_rows:
        df = G[key]
        f.write(f"{label} & {pm(df.sst3_test_f1)} & {pm(df.dynasent_all_f1)} & {pm(df.neutral_recall_dynasent, 2)} \\\\\n")
    f.write(f"\\quad same model, head on L18 (the SupCon layer) & {pm(sc_head.sst3_test)} & {pm(sc_head.dynasent_all)} & {pm(sc_head.neu, 2)} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
short_rows = [("BERT-base, CE", "bert"), ("Qwen, CE", "ce_lora"), ("Qwen, CE+SupCon@L18", "cesc_lora"), ("Qwen, SupCon-only@L18", "sc_lora")]
tight = lambda v, nd=3: pm(v, nd).replace(" $\\pm$ ", "$\\pm$")
with open(OUT / "tab_main_rounds.tex", "w") as f:  # appendix: per-round breakdown
    f.write("\\begin{tabular}{@{}lcc@{}}\n\\toprule\nModel & r1 F1 & r2 F1 \\\\\n\\midrule\n")
    for label, key in short_rows:
        df = G[key]
        f.write(f"{label} & {tight(df.dynasent_r1_f1)} & {tight(df.dynasent_r2_f1)} \\\\\n")
    f.write(f"\\quad head on L18 & {tight(sc_head.r1)} & {tight(sc_head.r2)} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

mac("vLlmMinusBert", pts(G["ce_lora"].dynasent_all_f1.mean() - G["bert"].dynasent_all_f1.mean()))
mac("vLlmMinusBertSst", pts(G["ce_lora"].sst3_test_f1.mean() - G["bert"].sst3_test_f1.mean()))
mac("vCescMinusCe", pts(G["cesc_lora"].dynasent_all_f1.mean() - G["ce_lora"].dynasent_all_f1.mean()))
paired_r1 = (G["cesc_lora"].set_index("seed").dynasent_all_f1 - G["ce_lora"].set_index("seed").dynasent_all_f1)
mac("vCescMinusCePairedMean", pts(paired_r1.mean())); mac("vCescMinusCePairedMin", pts(paired_r1.min())); mac("vCescMinusCePairedMax", pts(paired_r1.max()))
mac("vCescMinusCePairedNpos", int((paired_r1 > 0).sum()))

# per-model elapsed time and trainable params
for key in ("bert", "ce_lora", "ce_full"):
    mac(f"vElapsed{key.replace('_', '').capitalize()}", f"{G[key].elapsed_min.mean():.1f}")
cfg = json.load(open(RES / "qwen25-3b_ce_lora_s42" / "metrics.json"))["config"]
mac("vTrainableLora", f"{cfg['trainable_params'] / 1e6:.1f}M")
mac("vNumLayers", cfg["num_layers"])
mac("vLoraR", cfg["lora_r"]); mac("vMaxLen", cfg["max_len"]); mac("vEpochs", cfg["epochs"]); mac("vTau", cfg["temperature"]); mac("vProjDim", cfg["proj_dim"])
mac("vLrLora", "2e-4"); mac("vLrFull", "1e-5"); mac("vHeadLr", cfg["head_lr"])
env = json.load(open(RES / "qwen25-3b_ce_lora_s42" / "metrics.json"))["env"]
mac("vGpu", env["gpu"]); mac("vGpuMem", int(env["gpu_mem_gb"])); mac("vTorch", env["torch"].split("+")[0]); mac("vPython", env["python"])
bcfg = json.load(open(RES / "bert_base_ce_s42" / "metrics.json"))["config"]
mac("vBertEpochs", bcfg["epochs"]); mac("vBertBs", bcfg["bs"]); mac("vBertLr", "2e-5")

# confusion matrices on DynaSent (summed over seeds), rows gold, cols pred, row-normalised
conf = {}
for key, pat in (("bert", "bert_base_ce_s{s}"), ("ce_lora", "qwen25-3b_ce_lora_s{s}"), ("cesc_lora", "qwen25-3b_ce_supcon_L18_lora_s{s}"), ("sc_lora", "qwen25-3b_supcon_L18_lora_s{s}")):
    C = np.zeros((3, 3))
    for s in (42, 1, 2):
        C += np.array(json.load(open(RES / pat.format(s=s) / "metrics.json"))["metrics"]["dynasent_all"]["confusion_rows_gold_cols_pred"])
    conf[key] = C / C.sum(1, keepdims=True)
mac("vCeNeuToPos", pct(conf["ce_lora"][1, 2])); mac("vCescNeuToPos", pct(conf["cesc_lora"][1, 2])); mac("vScNeuToPos", pct(conf["sc_lora"][1, 2]))
mac("vCeNeuToNeg", pct(conf["ce_lora"][1, 0])); mac("vBertNeuToPos", pct(conf["bert"][1, 2]))
with open(OUT / "tab_confusion.tex", "w") as f:
    f.write("\\begin{tabular}{@{}llccc@{}}\n\\toprule\nModel & Gold & $\\to$ neg & $\\to$ neu & $\\to$ pos \\\\\n\\midrule\n")
    names = {"bert": "BERT CE", "ce_lora": "Qwen CE", "cesc_lora": "Qwen CE+SupCon@L18", "sc_lora": "Qwen SupCon-only@L18"}
    for key in ("bert", "ce_lora", "cesc_lora", "sc_lora"):
        for i, g in enumerate(LABELS):
            lead = f"\\multirow{{3}}{{*}}{{{names[key]}}}" if i == 0 else ""
            f.write(f"{lead} & {g} & " + " & ".join(pct(conf[key][i, j]) for j in range(3)) + " \\\\\n")
        if key != "sc_lora":
            f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# SupCon loss trajectory (round-1 SupCon-only, micro-batch 16)
hist = {s: pd.read_csv(RES / f"qwen25-3b_supcon_L18_lora_s{s}" / "history.csv").drop_duplicates("epoch") for s in (42, 1, 2)}
mac("vScLossEpochOne", f2(np.mean([h.supcon.iloc[0] for h in hist.values()]))); mac("vScLossEpochTwo", f2(np.mean([h.supcon.iloc[-1] for h in hist.values()])))
mac("vScLossRandom", f2(math.log(cfg["bs"] - 1))); mac("vMicroBs", cfg["bs"]); mac("vGradAccum", cfg["grad_accum"]); mac("vEffBs", cfg["bs"] * cfg["grad_accum"])

# sentence-level comparison (majority vote over seeds; round-1 models)
P = pd.read_csv(RES / "dynasent_predictions_merged.csv")
mac("vDynN", len(P))
ok = {k: P[f"{k}_ok"].astype(bool) for k in ("bert_base_ce", "qwen25-3b_ce_lora", "qwen25-3b_ce_supcon_L18_lora", "qwen25-3b_supcon_L18_lora")}
mac("vMajAccBert", f3(ok["bert_base_ce"].mean())); mac("vMajAccCe", f3(ok["qwen25-3b_ce_lora"].mean())); mac("vMajAccCesc", f3(ok["qwen25-3b_ce_supcon_L18_lora"].mean())); mac("vMajAccSc", f3(ok["qwen25-3b_supcon_L18_lora"].mean()))
mac("vCeRightBertWrong", int((ok["qwen25-3b_ce_lora"] & ~ok["bert_base_ce"]).sum())); mac("vBertRightCeWrong", int((ok["bert_base_ce"] & ~ok["qwen25-3b_ce_lora"]).sum()))
mac("vCeRightCescWrong", int((ok["qwen25-3b_ce_lora"] & ~ok["qwen25-3b_ce_supcon_L18_lora"]).sum())); mac("vCescRightCeWrong", int((ok["qwen25-3b_ce_supcon_L18_lora"] & ~ok["qwen25-3b_ce_lora"]).sum()))
hard = P[~(ok["bert_base_ce"] | ok["qwen25-3b_ce_lora"] | ok["qwen25-3b_ce_supcon_L18_lora"] | ok["qwen25-3b_supcon_L18_lora"])]
mac("vHardN", len(hard)); mac("vHardPct", pct(len(hard) / len(P))); hc = Counter(hard.gold)
mac("vHardNeu", hc["neutral"]); mac("vHardPos", hc["positive"]); mac("vHardNeg", hc["negative"]); mac("vHardNeuPct", pct(hc["neutral"] / len(hard)))
dyn_gold = Counter(P.gold); r1n = int((P.split == "dynasent_r1").sum()); r2n = int((P.split == "dynasent_r2").sum())
mac("vDynRoneN", r1n); mac("vDynRtwoN", r2n); mac("vDynPerClassRone", r1n // 3); mac("vDynPerClassRtwo", r2n // 3)
assert all(v == len(P) // 3 for v in dyn_gold.values())

EXAMPLES = {"vExGnocchi": "The gnocchi was simply suburb", "vExBlend": "And taste very blend.", "vExCheap": "Cheap drinks.", "vExHype": "ahhh the hype.", "vExDeserves": "I wish it did because that is what this store deserves"}
for name, text in EXAMPLES.items():
    row = P[P.text.str.contains(text, regex=False)]
    assert len(row) >= 1, text
    r = row.iloc[0]
    mac(name, esc(r.text)); mac(f"{name}Gold", r.gold); mac(f"{name}Bert", r.bert_base_ce); mac(f"{name}Ce", r["qwen25-3b_ce_lora"])

# ----------------------------------------------------------------------------- tuning grid (effective batch 64, seed 42)
T = S[S.run_name.str.endswith("_bs64_s42") & S.run_name.str.startswith("qwen25-3b")].copy()
ctrl = T[T.run_name == "qwen25-3b_ce_lora_bs64_s42"].iloc[0]
tun_rows = [
    ("qwen25-3b_ce_lora_bs64_s42", "CE (control), LoRA"),
    ("qwen25-3b_ce_supcon_L18_w1_lora_bs64_s42", "CE+SC@L18 $\\lambda{=}1$, LoRA"),
    ("qwen25-3b_ce_supcon_L18_w0.3_lora_bs64_s42", "CE+SC@L18 $\\lambda{=}0.3$, LoRA"),
    ("qwen25-3b_ce_supcon_L18_w0.1_lora_bs64_s42", "CE+SC@L18 $\\lambda{=}0.1$, LoRA"),
    ("qwen25-3b_ce_supcon_L36_w0.3_lora_bs64_s42", "CE+SC@L36 $\\lambda{=}0.3$, LoRA"),
    ("qwen25-3b_ce_supcon_L18_w0.3_loramlp_bs64_s42", "CE+SC@L18 $\\lambda{=}0.3$, +MLP"),
    ("qwen25-3b_ce_supcon_L18_w0.3_full_bs64_s42", "CE+SC@L18 $\\lambda{=}0.3$, full"),
    ("qwen25-3b_supcon_L18_lora_bs64_s42", "SC-only@L18, LoRA"),
    ("qwen25-3b_supcon_L36_lora_bs64_s42", "SC-only@L36, LoRA"),
    ("qwen25-3b_supcon_L18_full_bs64_s42", "SC-only@L18, full"),
]
with open(OUT / "tab_tuning.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nRun (seed 42) & SST-3 & DynaSent & $\\Delta$ & Neu-R \\\\\n\\midrule\n")
    for rn, label in tun_rows:
        r = T[T.run_name == rn].iloc[0]
        d = r.dynasent_all_f1 - ctrl.dynasent_all_f1
        f.write(f"{label} & {f3(r.sst3_test_f1)} & {f3(r.dynasent_all_f1)} & {'---' if rn == ctrl.run_name else pts(d)} & {f2(r.neutral_recall_dynasent)} \\\\\n")
        key = rn.replace("qwen25-3b_", "").replace(".", "").replace("_", "")
        mac(f"vTun{key}Dyn", f3(r.dynasent_all_f1)); mac(f"vTun{key}Delta", pts(d)); mac(f"vTun{key}Sst", f3(r.sst3_test_f1)); mac(f"vTun{key}Neu", f2(r.neutral_recall_dynasent))
    f.write("\\bottomrule\n\\end{tabular}\n")
ALIAS = {"vTunCtrl": "qwen25-3b_ce_lora_bs64_s42", "vTunLambdaOne": "qwen25-3b_ce_supcon_L18_w1_lora_bs64_s42", "vTunLambdaThree": "qwen25-3b_ce_supcon_L18_w0.3_lora_bs64_s42",
         "vTunLambdaOneTenth": "qwen25-3b_ce_supcon_L18_w0.1_lora_bs64_s42", "vTunLthirtysix": "qwen25-3b_ce_supcon_L36_w0.3_lora_bs64_s42", "vTunMlp": "qwen25-3b_ce_supcon_L18_w0.3_loramlp_bs64_s42",
         "vTunFull": "qwen25-3b_ce_supcon_L18_w0.3_full_bs64_s42", "vTunScLeighteen": "qwen25-3b_supcon_L18_lora_bs64_s42", "vTunScLthirtysix": "qwen25-3b_supcon_L36_lora_bs64_s42", "vTunScFull": "qwen25-3b_supcon_L18_full_bs64_s42"}
for alias, rn in ALIAS.items():
    r = T[T.run_name == rn].iloc[0]
    mac(f"{alias}Dyn", f3(r.dynasent_all_f1)); mac(f"{alias}Sst", f3(r.sst3_test_f1)); mac(f"{alias}Delta", pts(r.dynasent_all_f1 - ctrl.dynasent_all_f1)); mac(f"{alias}Neu", f2(r.neutral_recall_dynasent))
    if not np.isnan(r.supcon_layer_head_dynasent_f1):
        mac(f"{alias}HeadOnSc", f3(r.supcon_layer_head_dynasent_f1))
mac("vTunFullMinusRoundOneCe", pts(T[T.run_name == ALIAS["vTunFull"]].iloc[0].dynasent_all_f1 - G["ce_lora"].dynasent_all_f1.mean()))
mac("vTunFullMinusSweepCe", pts(T[T.run_name == ALIAS["vTunFull"]].iloc[0].dynasent_all_f1 - G["ce_full"].dynasent_all_f1.mean()))
mac("vCtrlBsSixtyFourMinusRoundOne", pts(ctrl.dynasent_all_f1 - G["ce_lora"][G["ce_lora"].seed == 42].dynasent_all_f1.iloc[0]))
mac("vCeLoraSeedFortyTwo", f3(G["ce_lora"][G["ce_lora"].seed == 42].dynasent_all_f1.iloc[0]))
mac("vCeLoraSeedFortyTwoSst", f3(G["ce_lora"][G["ce_lora"].seed == 42].sst3_test_f1.iloc[0]))
n_train = 8544
mac("vStepsRoundOne", (math.ceil(n_train / 16) // 2) * 2); mac("vStepsTuning", (math.ceil(math.ceil(n_train / 32) / 2)) * 2)
sc_l36 = T[T.run_name == "qwen25-3b_supcon_L36_lora_bs64_s42"].iloc[0]; sc_l18 = T[T.run_name == "qwen25-3b_supcon_L18_lora_bs64_s42"].iloc[0]
mac("vTunScLthirtysixHead", f3(sc_l36.dynasent_all_f1)); mac("vTunScLeighteenHeadOnSc", f3(sc_l18.supcon_layer_head_dynasent_f1))

# ----------------------------------------------------------------------------- layer sweep (full FT, lambda 0.3, 3 seeds)
ctrl_full = G["ce_full"].set_index("seed")
sweep = []
for L in SWEEP_LAYERS:
    df = G[f"sweep{L}"].set_index("seed")
    d = df.dynasent_all_f1 - ctrl_full.dynasent_all_f1
    dsst = df.sst3_test_f1 - ctrl_full.sst3_test_f1
    sweep.append({"layer": L, "sst3": df.sst3_test_f1.mean(), "sst3_std": df.sst3_test_f1.std(ddof=1), "dyn": df.dynasent_all_f1.mean(), "dyn_std": df.dynasent_all_f1.std(ddof=1),
                  "delta": d.mean(), "delta_std": d.std(ddof=1), "delta_max": d.max(), "delta_min": d.min(), "n_pos": int((d > 0).sum()), "delta_sst": dsst.mean(),
                  "neu": df.neutral_recall_dynasent.mean(), "neu_std": df.neutral_recall_dynasent.std(ddof=1)})
SW = pd.DataFrame(sweep)
chk = pd.read_csv(RES / "sweep_by_layer.csv")
assert np.allclose(chk.dynasent_all_f1_mean.values, SW.dyn.values, atol=1e-4)
with open(OUT / "tab_sweep.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lccc@{}}\n\\toprule\nLayer & DynaSent F1 & paired $\\Delta$ & Neutral recall \\\\\n\\midrule\n")
    f.write(f"CE (control) & {pm(ctrl_full.dynasent_all_f1).replace(' $\\pm$ ', '$\\pm$')} & --- & {pm(ctrl_full.neutral_recall_dynasent, 2).replace(' $\\pm$ ', '$\\pm$')} \\\\\n\\midrule\n")
    for r in sweep:
        f.write(f"L{r['layer']} & {r['dyn']:.3f}$\\pm${r['dyn_std']:.3f} & {r['delta']:+.3f}$\\pm${r['delta_std']:.3f} & {r['neu']:.2f}$\\pm${r['neu_std']:.2f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
mac("vSweepDynMin", f3(SW.dyn.min())); mac("vSweepDynMax", f3(SW.dyn.max())); mac("vSweepBestLayer", "L" + ", L".join(str(l) for l in SW[SW.dyn == SW.dyn.max()].layer))
mac("vSweepWorstLayers", "L" + ", L".join(str(l) for l in SW.nsmallest(3, "dyn").sort_values("layer").layer))
mac("vSweepDeltaMin", f3(SW.delta.min())); mac("vSweepDeltaMax", f3(SW.delta.max())); mac("vSweepDeltaMinPts", pts(SW.delta.min())); mac("vSweepDeltaMaxPts", pts(SW.delta.max()))
mac("vSweepNLayersDeltaNonPos", int((SW.delta <= 0).sum())); mac("vSweepStdMin", f3(SW.dyn_std.min())); mac("vSweepStdMax", f3(SW.dyn_std.max()))
mac("vSweepRangePts", f"{(SW.dyn.max() - SW.dyn.min()) * 100:.1f}")
mac("vSweepSstMin", f3(SW.sst3.min())); mac("vSweepSstMax", f3(SW.sst3.max()))
mac("vSweepNeuStdMin", f2(SW.neu_std.min())); mac("vSweepNeuStdMax", f2(SW.neu_std.max())); mac("vCtrlNeuStd", f2(ctrl_full.neutral_recall_dynasent.std(ddof=1)))
mac("vSweepSeedWins", int(SW.n_pos.sum())); mac("vSweepSeedTotal", int(len(SW) * 3))
mac("vSweepLeighteenDynPm", pm(G["sweep18"].dynasent_all_f1)); mac("vSweepLthirtysixDynPm", pm(G["sweep36"].dynasent_all_f1)); mac("vSweepLthirtysixDelta", f3(SW[SW.layer == 36].delta.iloc[0]))
mac("vSweepLthirtysixDeltaPts", pts(SW[SW.layer == 36].delta.iloc[0]))
mac("vNSweepRuns", int(len(SW) * 3)); mac("vElapsedFull", f"{pd.concat([G[f'sweep{L}'] for L in SWEEP_LAYERS] + [G['ce_full']]).elapsed_min.mean():.1f}")

# ----------------------------------------------------------------------------- frozen layer-wise probes (Phase 6)
PR = {p: pd.read_csv(RES / f"probe_qwen25-3b_{p}_s42" / "probe_layers.csv") for p in ("mean", "last")}
BAND = 0.04
for p, df in PR.items():
    tag = p.capitalize()
    b = df.loc[df.lr_dynasent_all_f1.idxmax()]
    mac(f"vProbe{tag}BestLayer", int(b.layer)); mac(f"vProbe{tag}BestDyn", f3(b.lr_dynasent_all_f1))
    band = df[df.lr_dynasent_all_f1 >= b.lr_dynasent_all_f1 - BAND].layer.astype(int).tolist()
    contiguous = band == list(range(band[0], band[-1] + 1))
    mac(f"vProbe{tag}Band", f"L{band[0]}--L{band[-1]}" if contiguous else "L" + ", L".join(map(str, band)))
    mac(f"vProbe{tag}BandN", len(band))
    bs = df.loc[df.lr_sst3_test_f1.idxmax()]
    mac(f"vProbe{tag}BestSstLayer", int(bs.layer)); mac(f"vProbe{tag}BestSst", f3(bs.lr_sst3_test_f1))
    last = df[df.layer == 36].iloc[0]
    mac(f"vProbe{tag}LastDyn", f3(last.lr_dynasent_all_f1)); mac(f"vProbe{tag}LastSst", f3(last.lr_sst3_test_f1))
    mac(f"vProbe{tag}LayerZeroDyn", f3(df[df.layer == 0].lr_dynasent_all_f1.iloc[0]))
    mac(f"vProbe{tag}LeighteenDyn", f3(df[df.layer == 18].lr_dynasent_all_f1.iloc[0]))
    mac(f"vProbe{tag}BestMinusLastPts", pts(b.lr_dynasent_all_f1 - last.lr_dynasent_all_f1))
    mac(f"vProbe{tag}PeakDropPts", f"{(b.lr_dynasent_all_f1 - last.lr_dynasent_all_f1) * 100:.1f}")
    sel = df[df.layer.isin(SWEEP_LAYERS)].sort_values("layer")
    rho, pval = spearmanr(sel.lr_dynasent_all_f1.values, SW.sort_values("layer").dyn.values)
    mac(f"vSpearman{tag}", f"{rho:.2f}"); mac(f"vSpearman{tag}P", f"{pval:.2f}")
    rho2, pval2 = spearmanr(sel.lr_dynasent_all_f1.values, SW.sort_values("layer").delta.values)
    mac(f"vSpearman{tag}Delta", f"{rho2:.2f}"); mac(f"vSpearman{tag}DeltaP", f"{pval2:.2f}")
    # Adam probe (seed-dependent) for comparison
    rho3, _ = spearmanr(df.lr_dynasent_all_f1.values, df.dynasent_all_f1.values)
    mac(f"vProbeAdamLrCorr{tag}", f"{rho3:.2f}")
    ba = df.loc[df.dynasent_all_f1.idxmax()]
    mac(f"vProbeAdam{tag}BestLayer", int(ba.layer)); mac(f"vProbeAdam{tag}BestDyn", f3(ba.dynasent_all_f1))
    mac(f"vProbe{tag}CminFrac", f"{int((df.lr_C == df.lr_C.min()).sum())}/{len(df)}"); mac(f"vProbe{tag}Cmin", df.lr_C.min())
mac("vProbeBandTol", f"{BAND:.2f}")
mac("vProbeMeanBestDepthPct", f"{PR['mean'].loc[PR['mean'].lr_dynasent_all_f1.idxmax()].layer / 36 * 100:.0f}")
mac("vProbeMeanBandDepthPct", f"{int(M['vProbeMeanBand'].split('--')[0][1:]) / 36 * 100:.0f}--{int(M['vProbeMeanBand'].split('--')[1][1:]) / 36 * 100:.0f}" if "--" in M["vProbeMeanBand"] else "")

# ----------------------------------------------------------------------------- representation analysis
R = pd.read_csv(RES / "repr_analysis" / "summary.csv")
RG = {
    "base": ["base"],
    "ce": [f"qwen25-3b_ce_lora_s{s}" for s in (42, 1, 2)],
    "cesc": [f"qwen25-3b_ce_supcon_L18_lora_s{s}" for s in (42, 1, 2)],
    "sc": [f"qwen25-3b_supcon_L18_lora_s{s}" for s in (42, 1, 2)],
    "scLthirtysix": ["qwen25-3b_supcon_L36_lora_bs64_s42"],
    "cescLthirtysix": ["qwen25-3b_ce_supcon_L36_w0.3_lora_bs64_s42"],
    "cebsSixtyFour": ["qwen25-3b_ce_lora_bs64_s42"],
    "cescWpointone": ["qwen25-3b_ce_supcon_L18_w0.1_lora_bs64_s42"],
    "cescWpointthree": ["qwen25-3b_ce_supcon_L18_w0.3_lora_bs64_s42"],
    "cescWpointthreeMlp": ["qwen25-3b_ce_supcon_L18_w0.3_loramlp_bs64_s42"],
    "scbsSixtyFour": ["qwen25-3b_supcon_L18_lora_bs64_s42"],
}
RLABEL = {"base": "base (no fine-tuning)", "ce": "CE", "cesc": "CE+SupCon@L18, $\\lambda{=}1$", "sc": "SupCon-only@L18", "scLthirtysix": "SupCon-only@L36$^\\dagger$", "cescLthirtysix": "CE+SupCon@L36, $\\lambda{=}0.3^\\dagger$"}


def rsel(key, layer):
    df = R[R.run_name.isin(RG[key]) & (R.layer == layer)]
    assert len(df) == len(RG[key]), (key, layer, len(df))
    return df


def rval(key, layer, col):
    return rsel(key, layer)[col].values


for key in RG:
    for L in REPR_LAYERS:
        for col, short in (("sst3_test_centered_gap", "GapSst"), ("dynasent_all_centered_gap", "GapDyn"), ("lr_sst3_test_f1", "LrSst"), ("lr_dynasent_all_f1", "LrDyn"), ("sst3_test_centered_silhouette", "SilSst"), ("lr_dynasent_neutral_recall", "LrNeu")):
            v = rval(key, L, col)
            mac(f"vR{key}{short}L{['zero','one','two','three','four','five','six','seven','eight','nine'][L // 10]}{['zero','one','two','three','four','five','six','seven','eight','nine'][L % 10]}", f3(v.mean()), float(v.mean()))
            mac(f"vR{key}{short}L{['zero','one','two','three','four','five','six','seven','eight','nine'][L // 10]}{['zero','one','two','three','four','five','six','seven','eight','nine'][L % 10]}Pm", pm(v))

with open(OUT / "tab_gap.tex", "w") as f:
    f.write("\\begin{tabular}{@{}l" + "c" * 8 + "@{}}\n\\toprule\n & \\multicolumn{4}{c}{SST-3 test (in-domain)} & \\multicolumn{4}{c}{DynaSent (OOD)} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nCheckpoint & L18 & L24 & L32 & L36 & L18 & L24 & L32 & L36 \\\\\n\\midrule\n")
    for key in ("base", "ce", "cesc", "sc", "scLthirtysix", "cescLthirtysix"):
        cells = [f"{rval(key, L, 'sst3_test_centered_gap').mean():.3f}" for L in REPR_LAYERS] + [f"{rval(key, L, 'dynasent_all_centered_gap').mean():.3f}" for L in REPR_LAYERS]
        f.write(f"{RLABEL[key]} & " + " & ".join(cells) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# lambda dose at L18 (effective batch 64, seed 42) + 3-seed SupCon-only
dose = [("cebsSixtyFour", "$\\lambda{=}0$ (CE)"), ("cescWpointone", "$\\lambda{=}0.1$"), ("cescWpointthree", "$\\lambda{=}0.3$"), ("cescWpointthreeMlp", "$\\lambda{=}0.3$, LoRA+MLP"), ("scbsSixtyFour", "SupCon-only")]
with open(OUT / "tab_lambda.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{gap (SST-3)} & \\multicolumn{2}{c}{probe F1} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nWeight $\\lambda$ (L18) & L18 & L36 & L18 SST-3 & L36 Dyn. \\\\\n\\midrule\n")
    for key, label in dose:
        f.write(f"{label} & {rval(key, 18, 'sst3_test_centered_gap')[0]:.3f} & {rval(key, 36, 'sst3_test_centered_gap')[0]:.3f} & {rval(key, 18, 'lr_sst3_test_f1')[0]:.3f} & {rval(key, 36, 'lr_dynasent_all_f1')[0]:.3f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
mac("vDoseGapSeq", " $\\to$ ".join(f"{rval(k, 18, 'sst3_test_centered_gap')[0]:.3f}" for k, _ in dose))

# LR probe table
with open(OUT / "tab_lrprobe.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n & \\multicolumn{4}{c}{DynaSent macro-F1} & \\multicolumn{2}{c}{SST-3 test macro-F1} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\nCheckpoint & L18 & L24 & L32 & L36 & L18 & L36 \\\\\n\\midrule\n")
    for key in ("base", "ce", "cesc", "sc", "scLthirtysix", "cescLthirtysix"):
        cells = [pm(rval(key, L, "lr_dynasent_all_f1")) for L in REPR_LAYERS] + [pm(rval(key, 18, "lr_sst3_test_f1")), pm(rval(key, 36, "lr_sst3_test_f1"))]
        f.write(f"{RLABEL[key]} & " + " & ".join(cells) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# paired probe deltas CE+SupCon vs CE at L18 / L36 (same seed)
for L, tag in ((18, "Leighteen"), (36, "Lthirtysix")):
    for col, short in (("lr_sst3_test_f1", "Sst"), ("lr_dynasent_all_f1", "Dyn")):
        a = rsel("cesc", L).sort_values("seed")[col].values; b = rsel("ce", L).sort_values("seed")[col].values
        mac(f"vPairedProbe{short}{tag}", pts(np.mean(a - b))); mac(f"vPairedProbe{short}{tag}Npos", int(np.sum(a - b > 0)))

# per-class geometry from the JSON files (CE seed 42 vs base, L36 SST-3 centred)
def jlayer(run, L):
    d = json.load(open(RES / "repr_analysis" / f"{run}.json"))
    return next(r for r in d["layers"] if r["layer"] == L)


ce42 = jlayer("qwen25-3b_ce_lora_s42", 36)["sst3_test_centered"]; base36 = jlayer("base", 36)["sst3_test_centered"]
mac("vCeIntraNeg", f3(ce42["intra_per_class"]["negative"])); mac("vCeIntraPos", f3(ce42["intra_per_class"]["positive"])); mac("vCeIntraNeu", f3(ce42["intra_per_class"]["neutral"]))
mac("vCeCentNegNeu", f2(ce42["centroid_cos"]["negative-neutral"])); mac("vBaseCentNegNeu", f2(base36["centroid_cos"]["negative-neutral"]))
mac("vCeCentNegPos", f2(ce42["centroid_cos"]["negative-positive"])); mac("vCeCentNeuPos", f2(ce42["centroid_cos"]["neutral-positive"]))
ce42d = jlayer("qwen25-3b_ce_lora_s42", 36)["dynasent_all_centered"]
mac("vCeDynCentMin", f2(min(ce42d["centroid_cos"].values()))); mac("vCeDynCentMax", f2(max(ce42d["centroid_cos"].values())))
sc42 = jlayer("qwen25-3b_supcon_L18_lora_s42", 18)["sst3_test_centered"]; base18 = jlayer("base", 18)["sst3_test_centered"]
mac("vScCentNegPosLeighteen", f2(sc42["centroid_cos"]["negative-positive"])); mac("vBaseCentNegPosLeighteen", f2(base18["centroid_cos"]["negative-positive"]))
raw = R[["sst3_test_raw_intra", "sst3_test_raw_inter", "dynasent_all_raw_intra", "dynasent_all_raw_inter"]].values
mac("vRawCosMin", f2(raw.min())); mac("vRawCosMax", f2(raw.max())); mac("vRawGapMax", f3(R.sst3_test_raw_gap.max()))
mac("vSilMax", f2(R[["sst3_test_centered_silhouette", "dynasent_all_centered_silhouette"]].values.max()))
mac("vCeGapRatioSstDyn", f"{rval('ce', 36, 'sst3_test_centered_gap').mean() / rval('ce', 36, 'dynasent_all_centered_gap').mean():.1f}")
mac("vScGapFold", f"{rval('sc', 18, 'sst3_test_centered_gap').mean() / rval('base', 18, 'sst3_test_centered_gap').mean():.0f}")
mac("vNReprCkpts", int(R.run_name.nunique()))
mac("vReprCminFrac", f"{int((R.lr_C == R.lr_C.min()).sum())}/{len(R)}"); mac("vReprCmin", R.lr_C.min())
# fine-tuned OOD probe maximum vs base L24
ft = R[R.run_name != "base"]
best_ft = ft.loc[ft.lr_dynasent_all_f1.idxmax()]
mac("vFtProbeMaxDyn", f3(best_ft.lr_dynasent_all_f1)); mac("vFtProbeMaxRun", esc(best_ft.run_name)); mac("vFtProbeMaxLayer", int(best_ft.layer))
mac("vBaseProbeLtwentyfourDyn", f3(rval("base", 24, "lr_dynasent_all_f1")[0]))
mac("vNFtRowsAboveBase", int((ft.lr_dynasent_all_f1 > rval("base", 24, "lr_dynasent_all_f1")[0]).sum())); mac("vNFtRows", len(ft))
# co-adaptation: own head vs LR probe on the same CE checkpoints (L36)
own = G["ce_lora"].sort_values("seed"); probe36 = rsel("ce", 36).sort_values("seed")
mac("vCeOwnHeadDyn", f3(own.dynasent_all_f1.mean())); mac("vCeProbeLthirtysixDyn", f3(probe36.lr_dynasent_all_f1.mean()))
mac("vCeOwnHeadSst", f3(own.sst3_test_f1.mean())); mac("vCeProbeLthirtysixSst", f3(probe36.lr_sst3_test_f1.mean()))
mac("vCoadaptGapDyn", pts(own.dynasent_all_f1.mean() - probe36.lr_dynasent_all_f1.mean())); mac("vCoadaptGapSst", pts(own.sst3_test_f1.mean() - probe36.lr_sst3_test_f1.mean()))
# Adam-probe instability example (max |sgd - lr| on DynaSent across all rows)
R["adam_minus_lr"] = (R.probe_dynasent_all_f1 - R.lr_dynasent_all_f1).abs()
mac("vAdamLrMaxAbsDiff", f2(R.adam_minus_lr.max()))

# ----------------------------------------------------------------------------- Reddit case study (Phase 1-3)
P3 = json.load(open(sorted((ROOT / "results" / "phase3").glob("bert_sst2_vs_claude_*.json"))[-1]))
stats = json.load(open(ROOT / "data" / "reddit" / "raw" / "reddit_extract_stats.json"))
labels = [json.loads(l) for l in open(ROOT / "results" / "reddit" / "reddit_claude_labels.jsonl")]
preds = [json.loads(l) for l in open(ROOT / "results" / "reddit" / "reddit_bert_sst2_preds.jsonl")]
mac("vRedditN", P3["n"]); mac("vRedditHtml", stats["n_html_files"]); mac("vRedditCandidates", f"{stats['n_candidates']:,}"); mac("vRedditPerDomain", stats["per_domain_sampled"]["movie"])
mac("vRedditSubreddits", len(stats["per_subreddit_candidates"])); mac("vRedditMovieSubs", ", ".join(k for k in stats["per_subreddit_candidates"] if k in ("r/movies", "r/MovieSuggestions", "r/TrueFilm")))
mac("vRedditProductSubs", ", ".join(k for k in stats["per_subreddit_candidates"] if k not in ("r/movies", "r/MovieSuggestions", "r/TrueFilm")))
mac("vRedditMinWords", stats["config"]["filters"]["min_words"]); mac("vRedditMaxWords", stats["config"]["filters"]["max_words"]); mac("vRedditCueFrac", stats["config"]["cue_fraction"])
mac("vRedditCueInSample", stats["cue_in_sample"]); mac("vRedditComments", stats["source_type_in_sample"]["comment"])
cl = P3["claude_label_dist"]; mac("vClaudePos", cl["positive"]); mac("vClaudeNeu", cl["neutral"]); mac("vClaudeNeg", cl["negative"]); mac("vClaudeMixed", P3["claude_mixed_count"])
mac("vClaudeConfMean", f2(np.mean([r["claude_confidence"] for r in labels]))); mac("vClaudeNeuShare", pct(cl["neutral"] / P3["n"]))
ps = P3["polar_subset"]; mac("vBertPolarN", ps["n"]); mac("vBertPolarAcc", f3(ps["accuracy"])); mac("vBertPolarF", f3(ps["macro_f1"])); mac("vBertPolarConf", f3(ps["mean_bert_conf"]))
cm = ps["confusion_rows_claude_cols_bert[neg,pos]"]; mac("vBertNegToPos", cm[0][1]); mac("vBertPosToNeg", cm[1][0])
ns = P3["neutral_subset"]; mac("vBertNeuN", ns["n"]); mac("vBertNeuPredPos", ns["bert_pred_dist"]["positive"]); mac("vBertNeuPredNeg", ns["bert_pred_dist"]["negative"]); mac("vBertNeuConf", f3(ns["mean_bert_conf"]))
mac("vBertNeuConfNinety", pct(ns["frac_conf_ge_0.9"])); mac("vBertNeuConfNinetyNine", pct(ns["frac_conf_ge_0.99"]))
tc = P3["three_class"]; mac("vBertThreeAcc", f3(tc["acc_no_neutral_option"])); mac("vBertThreeCeiling", f3(1 - tc["neutral_share"])); mac("vBertThrAcc", f3(tc["best_threshold_rule"]["acc3"])); mac("vBertThr", tc["best_threshold_rule"]["conf_threshold_for_neutral"]); mac("vBertThrF", f3(tc["best_threshold_rule"]["macro_f1_3"]))
dom = {}
for d in ("movie", "product"):
    sub = [p for p in preds if p["domain"] == d and p["claude_label"] != "neutral"]
    dom[d] = (np.mean([p["bert_pred"] == p["claude_label"] for p in sub]), len(sub))
mac("vBertMovieAcc", f3(dom["movie"][0])); mac("vBertProductAcc", f3(dom["product"][0])); mac("vBertMovieN", dom["movie"][1]); mac("vBertProductN", dom["product"][1])
flips = [p for p in preds if p["claude_label"] != "neutral" and p["bert_pred"] != p["claude_label"]]
mac("vBertFlips", len(flips)); assert len(flips) == cm[0][1] + cm[1][0]
with open(OUT / "tab_phase3.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lccccc@{}}\n\\toprule\nClaude label & $n$ & Acc. & F1 & Conf. & $\\geq$0.9 \\\\\n\\midrule\n")
    polar_conf90 = np.mean([p["bert_conf"] >= 0.9 for p in preds if p["claude_label"] != "neutral"])
    f.write(f"polar & {ps['n']} & {f3(ps['accuracy'])} & {f3(ps['macro_f1'])} & {f3(ps['mean_bert_conf'])} & {pct(polar_conf90)} \\\\\n")
    f.write(f"\\quad movie & {dom['movie'][1]} & {f3(dom['movie'][0])} & & & \\\\\n\\quad product & {dom['product'][1]} & {f3(dom['product'][0])} & & & \\\\\n")
    f.write(f"neutral & {ns['n']} & --- & --- & {f3(ns['mean_bert_conf'])} & {pct(ns['frac_conf_ge_0.9'])} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
    mac("vBertPolarConfNinety", pct(polar_conf90))

# ----------------------------------------------------------------------------- datasets
sst3_valid = np.array(json.load(open(RES / "qwen25-3b_ce_lora_s42" / "metrics.json"))["metrics"]["sst3_valid"]["confusion_rows_gold_cols_pred"]).sum(1)
sst3_test = np.array(json.load(open(RES / "qwen25-3b_ce_lora_s42" / "metrics.json"))["metrics"]["sst3_test"]["confusion_rows_gold_cols_pred"]).sum(1)
sst5_train = {"very negative": 1092, "negative": 2218, "neutral": 1624, "positive": 2322, "very positive": 1288}  # HF datasets-server statistics for SetFit/sst5 train (fetched 2026-11-26)
sst3_train = np.array([sst5_train["very negative"] + sst5_train["negative"], sst5_train["neutral"], sst5_train["positive"] + sst5_train["very positive"]])
assert sst3_train.sum() == n_train and sst3_valid.sum() == 1101 and sst3_test.sum() == 2210
with open(OUT / "tab_data.tex", "w") as f:
    f.write("\\begin{tabular}{@{}llrrrr@{}}\n\\toprule\nDataset & Split & $n$ & neg & neu & pos \\\\\n\\midrule\n")
    for name, arr in (("train", sst3_train), ("valid", sst3_valid), ("test", sst3_test)):
        f.write(f"{'SST-3' if name == 'train' else ''} & {name} & {arr.sum():,} & {arr[0]:,} & {arr[1]:,} & {arr[2]:,} \\\\\n")
    f.write(f"DynaSent r1 & test & {r1n:,} & {r1n // 3:,} & {r1n // 3:,} & {r1n // 3:,} \\\\\nDynaSent r2 & test & {r2n:,} & {r2n // 3:,} & {r2n // 3:,} & {r2n // 3:,} \\\\\n")
    f.write(f"Reddit (ours) & all & {P3['n']} & {cl['negative']} & {cl['neutral']} & {cl['positive']} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
mac("vSstTrainN", f"{n_train:,}"); mac("vSstValidN", f"{int(sst3_valid.sum()):,}"); mac("vSstTestN", f"{int(sst3_test.sum()):,}"); mac("vSstTrainNeuPct", pct(sst3_train[1] / n_train))
mac("vSstTestNeuPct", pct(sst3_test[1] / sst3_test.sum()))

# ----------------------------------------------------------------------------- write
with open(OUT / "numbers.tex", "w") as f:
    f.write("% generated by src/analysis/build_numbers.py - do not edit\n")
    for k, v in M.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
json.dump(J, open(OUT / "numbers.json", "w"), indent=1, ensure_ascii=False, default=str)
print(f"wrote {len(M)} macros and {len(list(OUT.glob('tab_*.tex')))} tables to {OUT}")
