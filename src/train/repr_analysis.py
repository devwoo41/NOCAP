#!/usr/bin/env python
"""Representation analysis of EXISTING checkpoints (no fine-tuning): how did CE / CE+SupCon / SupCon-only change the
latent space, layer by layer?

For the base model and every run that saved a LoRA adapter (results/<run>/model/lora_adapter/):
  1. one forward pass caches the mean-pooled hidden state of the requested layers on the same SST-3 train/valid/test and
     DynaSent r1/r2 sentences (loaders are deterministic, so every checkpoint sees the identical sample order);
  2. per layer and split: mean cosine similarity within a sentiment class vs. between classes (raw and after centering
     the split's mean vector, which removes the anisotropic common direction), the gap, per-class centroid cosines
     and the cosine silhouette;
  3. per layer: a frozen linear probe (standardized features, softmax/CE, 50 epochs, best valid - identical to
     train_llm.py stage 2) trained on SST-3 train -> SST-3 test / DynaSent macro-F1.

Run:    python src/train/repr_analysis.py [--runs base,qwen25-3b_ce_lora_s42,...] [--layers 18,24,32,36]
Output: results/repr_analysis/<run>.json  +  results/repr_analysis/summary.csv (one row per run x layer)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import silhouette_score
from transformers import AutoModel, AutoTokenizer

from common import LABEL_NAMES, RESULT_DIR, env_info, load_all, make_loader, score, set_seed
from probe_layers import FrozenEncoder, cache_features, fit_probe_lr
from train_llm import train_linear_head

OUT_DIR = RESULT_DIR / "repr_analysis"
# LoRA runs that saved an adapter.  Full fine-tuning runs saved no weights (37GB), so they cannot be analysed here.
DEFAULT_RUNS = ["base",
                "qwen25-3b_ce_lora_s42", "qwen25-3b_ce_lora_s1", "qwen25-3b_ce_lora_s2",
                "qwen25-3b_ce_supcon_L18_lora_s42", "qwen25-3b_ce_supcon_L18_lora_s1", "qwen25-3b_ce_supcon_L18_lora_s2",
                "qwen25-3b_supcon_L18_lora_s42", "qwen25-3b_supcon_L18_lora_s1", "qwen25-3b_supcon_L18_lora_s2",
                "qwen25-3b_ce_lora_bs64_s42", "qwen25-3b_ce_supcon_L18_w0.3_lora_bs64_s42", "qwen25-3b_ce_supcon_L18_w0.1_lora_bs64_s42",
                "qwen25-3b_ce_supcon_L36_w0.3_lora_bs64_s42", "qwen25-3b_ce_supcon_L18_w0.3_loramlp_bs64_s42",
                "qwen25-3b_supcon_L18_lora_bs64_s42", "qwen25-3b_supcon_L36_lora_bs64_s42"]


def cosine_stats(X: np.ndarray, y: np.ndarray, center: bool, max_n: int = 4000, seed: int = 0) -> dict:
    """Mean pairwise cosine within / between sentiment classes on (a stratified subsample of) one split."""
    rng = np.random.default_rng(seed)
    if len(X) > max_n:
        idx = np.sort(rng.choice(len(X), max_n, replace=False)); X, y = X[idx], y[idx]
    Xt = torch.tensor(X, dtype=torch.float32)
    if center:
        Xt = Xt - Xt.mean(0, keepdim=True)
    Z = F.normalize(Xt, dim=1); S = Z @ Z.t(); n = len(Z)
    yt = torch.tensor(y); same = yt[:, None] == yt[None, :]; not_self = ~torch.eye(n, dtype=torch.bool)
    intra = S[same & not_self].mean().item(); inter = S[~same].mean().item()
    per_class = {LABEL_NAMES[k]: S[(yt[:, None] == k) & (yt[None, :] == k) & not_self].mean().item() for k in range(3)}
    cents = F.normalize(torch.stack([Z[yt == k].mean(0) for k in range(3)]), dim=1); C = cents @ cents.t()
    cent = {f"{LABEL_NAMES[a]}-{LABEL_NAMES[b]}": round(C[a, b].item(), 4) for a in range(3) for b in range(a + 1, 3)}
    sil = float(silhouette_score(Z.numpy(), y, metric="cosine")) if n >= 50 else float("nan")
    return {"n": n, "intra": round(intra, 4), "inter": round(inter, 4), "gap": round(intra - inter, 4), "intra_per_class": {k: round(v, 4) for k, v in per_class.items()},
            "centroid_cos": cent, "silhouette": round(sil, 4)}


def analyze_run(encoder_like, loaders: dict, layers, device, head_epochs: int, seed: int, probe: str = "both") -> list:
    """Returns one dict per layer: cosine statistics (sst3_test, dynasent_all; raw + centered) and frozen-probe scores
    (probe = sgd: train_linear_head, seed-dependent; lr: deterministic logistic regression; both)."""
    layers = list(dict.fromkeys(layers))
    feats = {name: cache_features(encoder_like, loaders[name], layers, device, "mean") for name in loaders}
    dyn = {l: np.concatenate([feats["dynasent_r1"][0][l], feats["dynasent_r2"][0][l]]) for l in layers}
    dyn_y = np.concatenate([feats["dynasent_r1"][1], feats["dynasent_r2"][1]])
    rows = []
    for l in layers:
        row = {"layer": l}
        for split, X, y in (("sst3_test", feats["sst3_test"][0][l], feats["sst3_test"][1]), ("dynasent_all", dyn[l], dyn_y)):
            for tag, center in (("raw", False), ("centered", True)):
                row[f"{split}_{tag}"] = cosine_stats(X, y, center, seed=seed)
        def evaluate(head, mu, sd):
            out = {}
            with torch.no_grad():
                p = head(torch.tensor((feats["sst3_test"][0][l] - mu) / sd, device=device, dtype=torch.float32)).argmax(-1).cpu().tolist(); out["sst3_test"] = score(feats["sst3_test"][1].tolist(), p)
                p = head(torch.tensor((dyn[l] - mu) / sd, device=device, dtype=torch.float32)).argmax(-1).cpu().tolist(); out["dynasent_all"] = score(dyn_y.tolist(), p)
            return out
        msg = f"  L{l:2d}  gap(centered) sst3 {row['sst3_test_centered']['gap']:+.4f} dyn {row['dynasent_all_centered']['gap']:+.4f}"
        if probe in ("sgd", "both"):
            head, mu, sd = train_linear_head(feats["sst3_train"][0][l], feats["sst3_train"][1], feats["sst3_valid"][0][l], feats["sst3_valid"][1], head_epochs, device, seed)
            row["probe"] = evaluate(head, mu, sd); msg += f" | sgd probe f1 sst3 {row['probe']['sst3_test']['macro_f1']:.4f} dyn {row['probe']['dynasent_all']['macro_f1']:.4f}"
        if probe in ("lr", "both"):
            head, mu, sd, C = fit_probe_lr(feats["sst3_train"][0][l], feats["sst3_train"][1], feats["sst3_valid"][0][l], feats["sst3_valid"][1], device)
            row["probe_lr"] = {**evaluate(head, mu, sd), "C": C}; msg += f" | lr probe (C={C:g}) f1 sst3 {row['probe_lr']['sst3_test']['macro_f1']:.4f} dyn {row['probe_lr']['dynasent_all']['macro_f1']:.4f}"
        print(msg, flush=True)
        rows.append(row)
    return rows


def flat_rows(run_name: str, cfg: dict, rows: list) -> list:
    out = []
    for r in rows:
        d = {"run_name": run_name, "mode": cfg.get("mode", "base"), "seed": cfg.get("seed", ""), "supcon_layer": cfg.get("supcon_layer", "") if cfg.get("mode") != "ce" else "",
             "supcon_weight": cfg.get("supcon_weight", "") if cfg.get("mode") == "ce_supcon" else "", "lora_mlp": cfg.get("lora_mlp", ""),
             "effective_bs": (cfg.get("bs") or 0) * (cfg.get("grad_accum") or 1) if cfg else "", "layer": r["layer"]}
        for split in ("sst3_test", "dynasent_all"):
            for tag in ("raw", "centered"):
                s = r[f"{split}_{tag}"]
                d[f"{split}_{tag}_intra"], d[f"{split}_{tag}_inter"], d[f"{split}_{tag}_gap"], d[f"{split}_{tag}_silhouette"] = s["intra"], s["inter"], s["gap"], s["silhouette"]
        if "probe" in r:
            d["probe_sst3_test_f1"] = r["probe"]["sst3_test"]["macro_f1"]; d["probe_dynasent_all_f1"] = r["probe"]["dynasent_all"]["macro_f1"]
            d["probe_dynasent_neutral_recall"] = r["probe"]["dynasent_all"]["per_class_recall"]["neutral"]
        if "probe_lr" in r:
            d["lr_C"] = r["probe_lr"]["C"]; d["lr_sst3_test_f1"] = r["probe_lr"]["sst3_test"]["macro_f1"]; d["lr_dynasent_all_f1"] = r["probe_lr"]["dynasent_all"]["macro_f1"]
            d["lr_dynasent_neutral_recall"] = r["probe_lr"]["dynasent_all"]["per_class_recall"]["neutral"]
        out.append(d)
    return out


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--runs", default=",".join(DEFAULT_RUNS), help="comma list of results/<run> names with model/lora_adapter/, plus 'base'")
    ap.add_argument("--layers", default="18,24,32,36")
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--head_epochs", type=int, default=50)
    ap.add_argument("--probe", choices=["sgd", "lr", "both"], default="both", help="sgd = Adam head (seed-dependent, +-0.05 on DynaSent); lr = deterministic L2 logistic regression; both")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="re-analyse runs that already have results/repr_analysis/<run>.json")
    ap.add_argument("--quick", action="store_true", help="Qwen2.5-0.5B base only, 256 sentences")
    return ap


def main():
    args = build_parser().parse_args()
    if args.quick:
        args.model, args.runs, args.head_epochs = "Qwen/Qwen2.5-0.5B", "base", 10
    set_seed(args.seed); started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all(limit=256 if args.quick else None)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    loaders = {k: make_loader(tok, *v, args.max_len, args.bs, shuffle=False) for k, v in data.items()}
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    try:
        base = AutoModel.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        base = AutoModel.from_pretrained(args.model, torch_dtype=dtype)
    base.to(device).eval()
    layers = [min(int(x), base.config.num_hidden_layers) for x in args.layers.split(",") if x.strip()]

    for run in [r.strip() for r in args.runs.split(",") if r.strip()]:
        out_json = OUT_DIR / f"{run}.json"
        if out_json.exists() and not args.force and not args.quick:
            print(f"skip {run}: {out_json} exists"); continue
        cfg, encoder = {}, base
        if run != "base":
            adapter = RESULT_DIR / run / "model" / "lora_adapter"
            if not (adapter / "adapter_config.json").exists():
                print(f"WARNING skip {run}: no adapter at {adapter} (full fine-tuning runs saved no weights)"); continue
            mj = RESULT_DIR / run / "metrics.json"
            cfg = json.loads(mj.read_text())["config"] if mj.exists() else {}
            from peft import PeftModel
            encoder = PeftModel.from_pretrained(base, str(adapter), is_trainable=False).eval()
        print(f"== {run} ({cfg.get('mode', 'base')}) layers={layers}", flush=True)
        rows = analyze_run(FrozenEncoder(encoder), loaders, layers, device, args.head_epochs, args.seed, args.probe)
        if run != "base":
            base = encoder.unload()  # strip the LoRA modules again so the next run starts from the clean base
        record = {"run_name": run, "config": cfg, "layers": rows, "env": env_info(), "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "elapsed_min": round((time.time() - started) / 60, 1)}
        if not args.quick:
            out_json.write_text(json.dumps(record, indent=1))
            summary = OUT_DIR / "summary.csv"
            old = pd.read_csv(summary) if summary.exists() else pd.DataFrame()
            old = old[old.run_name != run] if len(old) else old
            pd.concat([old, pd.DataFrame(flat_rows(run, cfg, rows))], ignore_index=True).to_csv(summary, index=False)
    print(f"done in {(time.time() - started) / 60:.1f} min -> {OUT_DIR}")


if __name__ == "__main__":
    main()
