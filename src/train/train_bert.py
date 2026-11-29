#!/usr/bin/env python
"""(1) BERT-base fine-tuned on SST-3 with cross-entropy, tested on SST-3 test and DynaSent.

Run:  python src/train/train_bert.py [--seed 42] [--epochs 3] [--quick]
Result: results/bert_base_ce_s<seed>/ + a row in results/summary.csv
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import LABEL_NAMES, NUM_LABELS, RESULT_DIR, evaluate_all, evaluate_valid, load_all, make_loader, save_results, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_model", action="store_true", help="also save the best model to results/<run>/model/")
    ap.add_argument("--quick", action="store_true", help="tiny run (256 sentences, 1 epoch) to check the pipeline")
    ap.add_argument("--force", action="store_true", help="re-run even if results/<run>/metrics.json already exists (default: skip finished runs)")
    args = ap.parse_args()
    if args.quick:
        args.epochs = 1
    set_seed(args.seed)
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = f"bert_base_ce_s{args.seed}" + ("_quick" if args.quick else "")
    print(f"== {run_name} | {args.model} | device={device}")
    if (RESULT_DIR / run_name / "metrics.json").exists() and not args.force and not args.quick:
        print(f"skip: {RESULT_DIR / run_name / 'metrics.json'} exists (use --force to re-run)"); return

    data = load_all(limit=256 if args.quick else None)
    tok = AutoTokenizer.from_pretrained(args.model)
    loaders = {k: make_loader(tok, *v, args.max_len, 64, shuffle=False) for k, v in data.items()}
    train_loader = make_loader(tok, *data["sst3_train"], args.max_len, args.bs, shuffle=True, seed=args.seed)

    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=NUM_LABELS, id2label=dict(enumerate(LABEL_NAMES))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(train_loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    logits_fn = lambda b: model(**b).logits  # noqa: E731
    use_amp = device.type == "cuda"

    best_f1, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train(); running = 0.0
        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = model(**batch).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); running += loss.item()
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.4f}", flush=True)
        model.eval()
        v = evaluate_valid(logits_fn, loaders, device)
        history.append({"epoch": epoch, "train_loss": round(running / len(train_loader), 4), "valid_acc": v["accuracy"], "valid_f1": v["macro_f1"]})
        print(f"[epoch {epoch}] train_loss={history[-1]['train_loss']} valid_f1={v['macro_f1']}", flush=True)
        if v["macro_f1"] > best_f1:
            best_f1 = v["macro_f1"]; best_state = {k: v_.detach().cpu().clone() for k, v_ in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    metrics, preds = evaluate_all(logits_fn, loaders, device)
    metrics["best_epoch"] = max(history, key=lambda h: h["valid_f1"])["epoch"]
    config = {**vars(args), "mode": "ce", "lora": False}
    save_results(run_name, config, metrics, history, preds, data, started, quick=args.quick)
    if args.save_model:
        out = RESULT_DIR / run_name / "model"; model.save_pretrained(out); tok.save_pretrained(out); print("model saved to", out)


if __name__ == "__main__":
    main()
