"""Shared pieces for the training scripts: paths, data loading, pooling, SupCon loss, evaluation, result saving."""
import json
import os
import platform
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]          # Project_code/
DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "results"
LABEL_NAMES = ["negative", "neutral", "positive"]
NUM_LABELS = 3


# ----------------------------------------------------------------------------- data
def load_csv(path: Path, limit: int | None = None):
    df = pd.read_csv(path)
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=0)
    return df["text"].astype(str).tolist(), df["label"].astype(int).tolist()


def load_all(limit: int | None = None) -> dict:
    """Returns {split: (texts, labels)} for sst3 train/valid/test and dynasent r1/r2 test."""
    return {
        "sst3_train": load_csv(DATA_DIR / "sst3" / "train.csv", limit),
        "sst3_valid": load_csv(DATA_DIR / "sst3" / "valid.csv", limit),
        "sst3_test": load_csv(DATA_DIR / "sst3" / "test.csv", limit),
        "dynasent_r1": load_csv(DATA_DIR / "dynasent" / "r1_test.csv", limit),
        "dynasent_r2": load_csv(DATA_DIR / "dynasent" / "r2_test.csv", limit),
    }


def make_loader(tokenizer, texts, labels, max_len: int, batch_size: int, shuffle: bool, seed: int = 42):
    def collate(idx):
        enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc["labels"] = torch.tensor([labels[i] for i in idx], dtype=torch.long)
        return enc
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(list(range(len(texts))), batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=g)


# ----------------------------------------------------------------------------- model pieces
def mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Average the token vectors of real (non-pad) tokens. hidden [B, T, H] -> [B, H]."""
    h = hidden.float()  # upcast so the sum over tokens is not done in bf16
    m = attention_mask.unsqueeze(-1).float()
    return (h * m).sum(1) / m.sum(1).clamp(min=1.0)


def supcon_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Supervised Contrastive loss (Khosla et al., 2020), in-batch, one view per sentence.
    Sentences with the same label are pulled together, different labels pushed apart."""
    z = F.normalize(features.float(), dim=1)
    n = z.size(0)
    sim = z @ z.t() / temperature
    not_self = ~torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(~not_self, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (labels.unsqueeze(0) == labels.unsqueeze(1)) & not_self
    n_pos = pos.sum(1)
    ok = n_pos > 0
    if ok.sum() == 0:
        return z.sum() * 0.0
    return -((log_prob * pos).sum(1)[ok] / n_pos[ok]).mean()


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(logits_fn, loader, device):
    """logits_fn(batch_on_device) -> logits [B, 3]. Returns (gold, pred) lists."""
    gold, pred = [], []
    for batch in loader:
        labels = batch["labels"]
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        pred.extend(logits_fn(inputs).argmax(-1).cpu().tolist())
        gold.extend(labels.tolist())
    return gold, pred


def score(gold, pred) -> dict:
    gold, pred = np.asarray(gold), np.asarray(pred)
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=[0, 1, 2], zero_division=0)
    return {
        "n": int(len(gold)),
        "accuracy": round(float(accuracy_score(gold, pred)), 4),
        "macro_f1": round(float(f1_score(gold, pred, average="macro", labels=[0, 1, 2], zero_division=0)), 4),
        "per_class_f1": {LABEL_NAMES[i]: round(float(f[i]), 4) for i in range(3)},
        "per_class_recall": {LABEL_NAMES[i]: round(float(r[i]), 4) for i in range(3)},
        "confusion_rows_gold_cols_pred": confusion_matrix(gold, pred, labels=[0, 1, 2]).tolist(),
    }


def evaluate_valid(logits_fn, loaders: dict, device) -> dict:
    """Cheap per-epoch check on SST-3 valid only (the full evaluation runs once at the end)."""
    return score(*predict(logits_fn, loaders["sst3_valid"], device))


def evaluate_all(logits_fn, loaders: dict, device) -> tuple[dict, dict]:
    """Evaluate on sst3_test, dynasent_r1, dynasent_r2 and the union dynasent_all.
    Returns (metrics, predictions) where predictions[split] = (gold, pred)."""
    metrics, preds = {}, {}
    for name in ("sst3_valid", "sst3_test", "dynasent_r1", "dynasent_r2"):
        g, p = predict(logits_fn, loaders[name], device)
        metrics[name] = score(g, p); preds[name] = (g, p)
    g = preds["dynasent_r1"][0] + preds["dynasent_r2"][0]; p = preds["dynasent_r1"][1] + preds["dynasent_r2"][1]
    metrics["dynasent_all"] = score(g, p); preds["dynasent_all"] = (g, p)
    return metrics, preds


# ----------------------------------------------------------------------------- bookkeeping
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def env_info() -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    return info


def save_results(run_name: str, config: dict, metrics: dict, history: list, preds: dict, data: dict, started: float, quick: bool = False):
    """Write results/<run_name>/{metrics.json, history.csv, predictions_dynasent.csv} and append one row to results/summary.csv."""
    out = RESULT_DIR / run_name
    out.mkdir(parents=True, exist_ok=True)
    record = {"run_name": run_name, "config": config, "env": env_info(), "finished_at": datetime.now().isoformat(timespec="seconds"),
              "elapsed_min": round((time.time() - started) / 60, 1), "metrics": metrics}
    (out / "metrics.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
    if history:
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    rows = []
    for split in ("dynasent_r1", "dynasent_r2"):
        texts = data[split][0]; g, p = preds[split]
        rows += [{"split": split, "text": t, "gold": LABEL_NAMES[a], "pred": LABEL_NAMES[b], "correct": a == b} for t, a, b in zip(texts, g, p)]
    pd.DataFrame(rows).to_csv(out / "predictions_dynasent.csv", index=False)
    if not quick:
        summary = RESULT_DIR / "summary.csv"
        extra = metrics.get("head_on_supcon_layer")
        row = {"run_name": run_name, "model": config.get("model"), "mode": config.get("mode"), "seed": config.get("seed"),
               "supcon_layer": config.get("supcon_layer", ""), "supcon_weight": config.get("supcon_weight", ""), "temperature": config.get("temperature", ""),
               "lora": config.get("lora", ""), "lora_mlp": config.get("lora_mlp", ""), "effective_bs": (config.get("bs") or 0) * (config.get("grad_accum") or 1), "epochs": config.get("epochs", ""),
               "sst3_test_acc": metrics["sst3_test"]["accuracy"], "sst3_test_f1": metrics["sst3_test"]["macro_f1"],
               "dynasent_r1_acc": metrics["dynasent_r1"]["accuracy"], "dynasent_r1_f1": metrics["dynasent_r1"]["macro_f1"],
               "dynasent_r2_acc": metrics["dynasent_r2"]["accuracy"], "dynasent_r2_f1": metrics["dynasent_r2"]["macro_f1"],
               "dynasent_all_acc": metrics["dynasent_all"]["accuracy"], "dynasent_all_f1": metrics["dynasent_all"]["macro_f1"],
               "neutral_recall_dynasent": metrics["dynasent_all"]["per_class_recall"]["neutral"],
               "supcon_layer_head_sst3_f1": extra["sst3_test"]["macro_f1"] if extra else "",
               "supcon_layer_head_dynasent_f1": extra["dynasent_all"]["macro_f1"] if extra else "",
               "elapsed_min": record["elapsed_min"], "gpu": record["env"].get("gpu", "cpu"), "finished_at": record["finished_at"]}
        old = pd.read_csv(summary) if summary.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(summary, index=False)  # columns may grow; pandas aligns them
    print(f"\nRESULT {run_name}: sst3_test f1={metrics['sst3_test']['macro_f1']}  dynasent_all f1={metrics['dynasent_all']['macro_f1']} "
          f"(r1 {metrics['dynasent_r1']['macro_f1']}, r2 {metrics['dynasent_r2']['macro_f1']})  -> {out}")
