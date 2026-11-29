#!/usr/bin/env python
"""Phase 6: layer-wise linear probing of the FROZEN base LLM (no fine-tuning).

For every hidden state (0 = embeddings, 1..N = transformer blocks) the pooled sentence vector is cached on SST-3
train/valid/test and DynaSent r1/r2, a standardized linear head (softmax/CE) is trained on SST-3 train (best valid
epoch kept), and SST-3 test / DynaSent macro-F1 are reported per layer.  Later, locally: compare the layer where
sentiment is most linearly decodable with the layer where SupCon helps most (Phase 5 sweep).

Run:    python src/train/probe_layers.py [--pooling mean|last] [--layers all|4,8,12] [--seed 42]
Output: results/probe_<model>_<pooling>_s<seed>/probe_layers.csv  (+ metrics.json with the full per-layer scores)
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
from transformers import AutoModel, AutoTokenizer

import torch.nn as nn
import torch.nn.functional as F

from common import NUM_LABELS, RESULT_DIR, env_info, load_all, make_loader, mean_pool, score, set_seed
from train_llm import train_linear_head


def fit_probe_lr(train_x, train_y, valid_x, valid_y, device, Cs=(0.001, 0.003, 0.01, 0.03, 0.1, 1.0)):
    """Deterministic probe: multinomial logistic regression with L2 penalty, full-batch LBFGS from a zero init on
    standardized features; C (sklearn convention: loss_mean + ||w||^2 / (2 C n)) is chosen by SST-3 valid macro-F1.
    Unlike train_linear_head (Adam, 50 epochs, best epoch) this has no seed dependence - the earlier probe moved by up
    to 9 F1 points on DynaSent when only the head seed changed.  Returns (head, mu, sd, C).
    2026-11-25 run used Cs=(0.01, 0.1, 1, 10) and picked 0.01 in 66/68 fits, so the grid now extends below 0.01."""
    mu, sd = train_x.mean(0, keepdims=True), train_x.std(0, keepdims=True) + 1e-6
    X = torch.tensor((train_x - mu) / sd, device=device, dtype=torch.float32); Y = torch.tensor(train_y, device=device, dtype=torch.long)
    Xv = torch.tensor((valid_x - mu) / sd, device=device, dtype=torch.float32)
    best = None
    for C in Cs:
        head = nn.Linear(X.shape[1], NUM_LABELS).to(device); nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
        opt = torch.optim.LBFGS(head.parameters(), lr=1.0, max_iter=300, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-10)
        lam = 1.0 / (C * len(X))

        def closure():
            opt.zero_grad(); loss = F.cross_entropy(head(X), Y) + 0.5 * lam * (head.weight ** 2).sum(); loss.backward(); return loss
        opt.step(closure)
        with torch.no_grad():
            f1 = score(valid_y, head(Xv).argmax(-1).cpu().numpy())["macro_f1"]
        if best is None or f1 > best[0]:
            best = (f1, C, head)
    return best[2], mu, sd, best[1]


def pool(hidden: torch.Tensor, attention_mask: torch.Tensor, pooling: str) -> torch.Tensor:
    """[B, T, H] -> [B, H].  mean = average over real tokens (what train_llm.py uses); last = last real token (right padding)."""
    if pooling == "mean":
        return mean_pool(hidden, attention_mask)
    last = attention_mask.sum(1) - 1
    return hidden[torch.arange(hidden.size(0), device=hidden.device), last].float()


class FrozenEncoder:
    def __init__(self, encoder):
        self.encoder = encoder

    def hidden_states(self, inputs):
        return self.encoder(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states


@torch.no_grad()
def cache_features(encoder_like, loader, layers, device, pooling: str):
    """Returns ({layer: [N, H] float32 array}, labels [N]) - one forward pass caches every requested layer."""
    layers = list(dict.fromkeys(layers))
    feats, labels = {l: [] for l in layers}, []
    for batch in loader:
        y = batch["labels"]; inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        hs = encoder_like.hidden_states(inputs)
        for l in layers:
            feats[l].append(pool(hs[l], inputs["attention_mask"], pooling).float().cpu().numpy())
        labels.extend(y.tolist())
    return {l: np.concatenate(v) for l, v in feats.items()}, np.asarray(labels)


def eval_head(head, mu, sd, feats, l, device) -> dict:
    """Scores of a fitted head on sst3_valid/test, dynasent r1/r2/all for layer l of cached features."""
    res, pr = {}, {}
    with torch.no_grad():
        for name in ("sst3_valid", "sst3_test", "dynasent_r1", "dynasent_r2"):
            p = head(torch.tensor((feats[name][0][l] - mu) / sd, device=device, dtype=torch.float32)).argmax(-1).cpu().tolist(); g = feats[name][1].tolist()
            res[name] = score(g, p); pr[name] = (g, p)
    g = pr["dynasent_r1"][0] + pr["dynasent_r2"][0]; p = pr["dynasent_r1"][1] + pr["dynasent_r2"][1]
    res["dynasent_all"] = score(g, p)
    return res


def probe_layers(encoder_like, loaders: dict, layers, device, head_epochs: int, seed: int, pooling: str, probe: str = "both") -> list:
    """One linear head per layer. probe = sgd (train_linear_head), lr (fit_probe_lr) or both.
    Returns one dict per layer (flat numbers for the CSV + the full score dicts); the sgd numbers keep their old names,
    the deterministic probe adds lr_* columns."""
    layers = list(dict.fromkeys(layers))
    feats = {name: cache_features(encoder_like, loaders[name], layers, device, pooling) for name in loaders}
    rows = []
    for l in layers:
        row = {"layer": l}
        if probe in ("sgd", "both"):
            head, mu, sd = train_linear_head(feats["sst3_train"][0][l], feats["sst3_train"][1], feats["sst3_valid"][0][l], feats["sst3_valid"][1], head_epochs, device, seed)
            res = eval_head(head, mu, sd, feats, l, device)
            row.update({"sst3_valid_f1": res["sst3_valid"]["macro_f1"], "sst3_test_acc": res["sst3_test"]["accuracy"], "sst3_test_f1": res["sst3_test"]["macro_f1"],
                        "dynasent_r1_f1": res["dynasent_r1"]["macro_f1"], "dynasent_r2_f1": res["dynasent_r2"]["macro_f1"],
                        "dynasent_all_acc": res["dynasent_all"]["accuracy"], "dynasent_all_f1": res["dynasent_all"]["macro_f1"],
                        "neutral_recall_dynasent": res["dynasent_all"]["per_class_recall"]["neutral"], "scores": res})
        if probe in ("lr", "both"):
            head, mu, sd, C = fit_probe_lr(feats["sst3_train"][0][l], feats["sst3_train"][1], feats["sst3_valid"][0][l], feats["sst3_valid"][1], device)
            res = eval_head(head, mu, sd, feats, l, device)
            row.update({"lr_C": C, "lr_sst3_valid_f1": res["sst3_valid"]["macro_f1"], "lr_sst3_test_f1": res["sst3_test"]["macro_f1"], "lr_dynasent_r1_f1": res["dynasent_r1"]["macro_f1"],
                        "lr_dynasent_r2_f1": res["dynasent_r2"]["macro_f1"], "lr_dynasent_all_f1": res["dynasent_all"]["macro_f1"],
                        "lr_neutral_recall_dynasent": res["dynasent_all"]["per_class_recall"]["neutral"], "scores_lr": res})
        print(f"  layer {l:2d}: " + "  ".join(f"{k}={row[k]:.4f}" for k in ("sst3_test_f1", "dynasent_all_f1", "lr_sst3_test_f1", "lr_dynasent_all_f1") if k in row), flush=True)
        rows.append(row)
    return rows


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--pooling", choices=["mean", "last"], default="mean", help="mean = same pooling as train_llm.py; last = last token (motivation paper)")
    ap.add_argument("--layers", default="all", help="'all' (0..num_layers) or a comma list, e.g. 4,8,12")
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--head_epochs", type=int, default=50)
    ap.add_argument("--probe", choices=["sgd", "lr", "both"], default="both", help="sgd = Adam head (train_llm.py stage 2, seed-dependent); lr = deterministic L2 logistic regression (LBFGS, C by valid)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="re-run even if the output CSV exists")
    ap.add_argument("--quick", action="store_true", help="Qwen2.5-0.5B, 256 sentences, every 4th layer")
    return ap


def parse_layers(spec: str, num_layers: int) -> list:
    if spec == "all":
        return list(range(num_layers + 1))
    return list(dict.fromkeys(min(int(x), num_layers) for x in spec.split(",") if x.strip()))


def run_name_for(args) -> str:
    slug = args.model.split("/")[-1].lower().replace(".", "")
    return f"probe_{slug}_{args.pooling}_s{args.seed}" + ("_quick" if args.quick else "")


def main():
    args = build_parser().parse_args()
    if args.quick:
        args.model, args.head_epochs = "Qwen/Qwen2.5-0.5B", 10
    set_seed(args.seed); started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = RESULT_DIR / run_name_for(args)
    print(f"== {out.name} | device={device}")
    if (out / "probe_layers.csv").exists() and not args.force and not args.quick:
        print(f"skip: {out / 'probe_layers.csv'} exists (use --force to re-run)"); return

    data = load_all(limit=256 if args.quick else None)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    loaders = {k: make_loader(tok, *v, args.max_len, args.bs, shuffle=False) for k, v in data.items()}
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    try:
        encoder = AutoModel.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        encoder = AutoModel.from_pretrained(args.model, torch_dtype=dtype)
    encoder.to(device).eval()
    num_layers = encoder.config.num_hidden_layers
    layers = parse_layers(args.layers, num_layers)
    if args.quick:
        layers = layers[::4]
    print(f"model={args.model} layers={num_layers} probing {len(layers)} hidden states, pooling={args.pooling}")

    rows = probe_layers(FrozenEncoder(encoder), loaders, layers, device, args.head_epochs, args.seed, args.pooling, args.probe)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("scores", "scores_lr")} for r in rows]).to_csv(out / "probe_layers.csv", index=False)
    record = {"run_name": out.name, "config": {**vars(args), "num_layers": num_layers, "layers": layers}, "env": env_info(),
              "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "elapsed_min": round((time.time() - started) / 60, 1),
              "per_layer": {str(r["layer"]): {k: r[k] for k in ("scores", "scores_lr") if k in r} for r in rows}}
    (out / "metrics.json").write_text(json.dumps(record, indent=1))
    key = "lr_dynasent_all_f1" if "lr_dynasent_all_f1" in rows[0] else "dynasent_all_f1"
    best = max(rows, key=lambda r: r[key])
    print(f"\nPROBE {out.name}: best DynaSent layer {best['layer']} ({key} {best[key]:.4f})  -> {out}")


if __name__ == "__main__":
    main()
