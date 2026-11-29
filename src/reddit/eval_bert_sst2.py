#!/usr/bin/env python
"""Phase 3: run BERT-base-SST-2 (binary) on the Claude-labeled Reddit sentences and quantify where a 2-class
sentiment model breaks down (forced polarity on neutral / mixed sentences, disagreement on pos/neg).

Usage:
    python src/reddit/eval_bert_sst2.py [--input results/reddit/reddit_claude_labels.jsonl]
                                                 [--out-dir results/phase3] [--model textattack/bert-base-uncased-SST-2]

Outputs:
    <out-dir>/bert_sst2_vs_claude_<YYYYmmdd-HHMM>.json   metrics + confusion matrices + threshold sweep
    results/reddit/reddit_bert_sst2_preds.jsonl   per-sentence BERT probs + Claude label (for inspection)
    results/phase3/analysis_bert_sst2_vs_claude.md             auto-generated tables (interpretation is added by hand)
The polarity of LABEL_0 / LABEL_1 is verified at runtime on sanity sentences (the HF config only says LABEL_0/1).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "results" / "reddit" / "reddit_claude_labels.jsonl"
PRED_OUT = PROJECT_ROOT / "results" / "reddit" / "reddit_bert_sst2_preds.jsonl"
MD_OUT = PROJECT_ROOT / "results" / "phase3" / "analysis_bert_sst2_vs_claude.md"
SANITY = [("This movie was absolutely wonderful and I loved every minute.", "positive"),
          ("This movie was terrible and a complete waste of time.", "negative")]


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)


def read_jsonl(p: Path):
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


@torch.no_grad()
def predict_probs(model, tok, texts, batch_size=32, max_length=128):
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        logits = model(**enc).logits
        out.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(DEFAULT_INPUT))
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "results" / "phase3"))
    ap.add_argument("--model", default="textattack/bert-base-uncased-SST-2")
    ap.add_argument("--pred-out", default=str(PRED_OUT))
    ap.add_argument("--md-out", default=str(MD_OUT))
    args = ap.parse_args()

    rows = read_jsonl(Path(args.input))
    if not rows:
        print("no labeled rows"); return 2
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).eval()

    # --- verify which output index is "positive"
    sp = predict_probs(model, tok, [s for s, _ in SANITY])
    pos_idx = int(np.argmax(sp[0]))
    neg_idx = 1 - pos_idx
    assert np.argmax(sp[1]) == neg_idx, f"sanity check failed: {sp}"
    print(f"label mapping verified: index {pos_idx}=positive, {neg_idx}=negative (sanity probs {sp.round(3).tolist()})")

    texts = [r["sentence"] for r in rows]
    probs = predict_probs(model, tok, texts)
    p_pos = probs[:, pos_idx]
    bert_pred = np.where(p_pos >= 0.5, "positive", "negative")
    conf = np.maximum(p_pos, 1 - p_pos)
    claude = np.array([r["claude_label"] for r in rows])
    mixed = np.array([bool(r.get("claude_mixed", False)) for r in rows])

    # --- per-sentence dump
    Path(args.pred_out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.pred_out).open("w", encoding="utf-8") as fh:
        for r, pp, bp, c in zip(rows, p_pos, bert_pred, conf):
            fh.write(json.dumps({**r, "bert_p_pos": float(pp), "bert_pred": str(bp), "bert_conf": float(c)}, ensure_ascii=False) + "\n")

    # --- metrics
    polar = claude != "neutral"
    res = {"model": args.model, "n": len(rows), "input": args.input, "timestamp": datetime.now().isoformat(timespec="minutes"),
           "claude_label_dist": dict(Counter(claude.tolist())), "claude_mixed_count": int(mixed.sum()),
           "bert_pred_dist_all": dict(Counter(bert_pred.tolist()))}
    if polar.sum():
        res["polar_subset"] = {
            "n": int(polar.sum()),
            "accuracy": float(accuracy_score(claude[polar], bert_pred[polar])),
            "macro_f1": float(f1_score(claude[polar], bert_pred[polar], average="macro")),
            "confusion_rows_claude_cols_bert[neg,pos]": confusion_matrix(claude[polar], bert_pred[polar], labels=["negative", "positive"]).tolist(),
            "mean_bert_conf": float(conf[polar].mean()),
        }
    neu = claude == "neutral"
    if neu.sum():
        res["neutral_subset"] = {
            "n": int(neu.sum()),
            "bert_pred_dist": dict(Counter(bert_pred[neu].tolist())),
            "mean_bert_conf": float(conf[neu].mean()),
            "frac_conf_ge_0.9": float((conf[neu] >= 0.9).mean()),
            "frac_conf_ge_0.99": float((conf[neu] >= 0.99).mean()),
        }
    if mixed.sum():
        res["mixed_subset"] = {"n": int(mixed.sum()), "bert_pred_dist": dict(Counter(bert_pred[mixed].tolist())),
                               "mean_bert_conf": float(conf[mixed].mean())}
    # 3-class view: BERT can never say neutral -> accuracy ceiling = 1 - neutral share
    three_acc_plain = float((bert_pred == claude).mean())
    sweep = []
    for thr in np.arange(0.5, 1.0, 0.02):
        pred3 = np.where(conf < thr, "neutral", bert_pred)
        sweep.append({"conf_threshold_for_neutral": round(float(thr), 2),
                      "acc3": float((pred3 == claude).mean()),
                      "macro_f1_3": float(f1_score(claude, pred3, average="macro", labels=["negative", "neutral", "positive"]))})
    best = max(sweep, key=lambda d: d["macro_f1_3"])
    res["three_class"] = {"acc_no_neutral_option": three_acc_plain, "neutral_share": float(neu.mean()),
                          "best_threshold_rule": best, "threshold_sweep": sweep}
    # hardest disagreements for the write-up
    dis = [(float(c), r["sentence"], str(b), r["claude_label"], r.get("claude_rationale", ""))
           for r, b, c, cl in zip(rows, bert_pred, conf, claude) if b != cl]
    dis.sort(reverse=True)
    res["top_confident_disagreements"] = [{"bert_conf": c, "bert": b, "claude": cl, "sentence": s, "claude_rationale": ra}
                                          for c, s, b, cl, ra in dis[:25]]

    out_dir = Path(args.out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"bert_sst2_vs_claude_{datetime.now().strftime('%Y%m%d-%H%M')}.json"
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    # --- markdown
    md = [f"# BERT-base-SST-2 vs Claude Fable 5.1 labels (n={len(rows)})", "",
          f"- model: `{args.model}` | generated: {res['timestamp']} | json: `{_rel(out_path)}`",
          f"- Claude label distribution: {res['claude_label_dist']} (mixed flagged: {res['claude_mixed_count']})",
          f"- BERT prediction distribution (all): {res['bert_pred_dist_all']}", ""]
    if "polar_subset" in res:
        p = res["polar_subset"]
        md += ["## Positive/negative subset (Claude != neutral)", "",
               f"| n | accuracy | macro-F1 | mean BERT conf |", "|---|---|---|---|",
               f"| {p['n']} | {p['accuracy']:.3f} | {p['macro_f1']:.3f} | {p['mean_bert_conf']:.3f} |", "",
               f"Confusion (rows=Claude neg/pos, cols=BERT neg/pos): {p['confusion_rows_claude_cols_bert[neg,pos]']}", ""]
    if "neutral_subset" in res:
        q = res["neutral_subset"]
        md += ["## Neutral subset (Claude = neutral) - BERT is forced to pick a polarity", "",
               f"| n | BERT pred dist | mean conf | conf>=0.9 | conf>=0.99 |", "|---|---|---|---|---|",
               f"| {q['n']} | {q['bert_pred_dist']} | {q['mean_bert_conf']:.3f} | {q['frac_conf_ge_0.9']:.2%} | {q['frac_conf_ge_0.99']:.2%} |", ""]
    t = res["three_class"]
    md += ["## 3-class view", "",
           f"- BERT 3-class accuracy with no neutral option: **{t['acc_no_neutral_option']:.3f}** (ceiling = 1 - neutral share = {1 - t['neutral_share']:.3f})",
           f"- Best confidence-threshold rule (conf < thr -> neutral): thr={t['best_threshold_rule']['conf_threshold_for_neutral']} "
           f"acc3={t['best_threshold_rule']['acc3']:.3f} macroF1={t['best_threshold_rule']['macro_f1_3']:.3f}", "",
           "## Most confident disagreements (BERT conf desc)", "", "| BERT conf | BERT | Claude | sentence | Claude rationale |", "|---|---|---|---|---|"]
    md += [f"| {d['bert_conf']:.3f} | {d['bert']} | {d['claude']} | {d['sentence'].replace('|', '/')} | {d['claude_rationale'].replace('|', '/')} |"
           for d in res["top_confident_disagreements"]]
    md += ["", "## Interpretation", "", "_(to be written after the full run)_", ""]
    Path(args.md_out).write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("three_class", "top_confident_disagreements")}, indent=2, ensure_ascii=False))
    print("best threshold rule:", best)
    print(f"wrote {out_path} and {args.md_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
