#!/usr/bin/env python
"""(2)(3)(4) LLM (Qwen2.5-3B) trained on SST-3, tested on SST-3 test and DynaSent.

  --mode ce         : classification head on the mean-pooled LAST layer, cross-entropy
  --mode supcon     : Supervised Contrastive loss on the mean-pooled hidden state of --supcon_layer (default 18 of 36):
                      sentences with the same sentiment are pulled together in that layer's latent space.
                      No classifier is trained in stage 1. Stage 2: freeze the encoder and train a linear head (CE)
                      on the last-layer representation, then evaluate.
  --mode ce_supcon  : both losses at once  (CE on last layer + supcon_weight * SupCon on --supcon_layer)

Run:  python src/train/train_llm.py --mode ce|supcon|ce_supcon [--seed 42] [--supcon_layer 18] [--no_lora] [--quick]
Result: results/<run_name>/ + a row in results/summary.csv
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from common import NUM_LABELS, RESULT_DIR, evaluate_all, evaluate_valid, load_all, make_loader, mean_pool, save_results, score, set_seed, supcon_loss


class SentimentLLM(nn.Module):
    """encoder (+LoRA) -> mean-pooled hidden states -> head (last layer) and projection (supcon layer)."""

    def __init__(self, encoder, hidden: int, supcon_layer: int, proj_dim: int):
        super().__init__()
        self.encoder, self.supcon_layer = encoder, supcon_layer
        self.head = nn.Linear(hidden, NUM_LABELS)
        self.proj = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, proj_dim))

    def hidden_states(self, batch):
        return self.encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states

    def forward(self, batch, need_proj: bool):
        hs = self.hidden_states(batch)
        logits = self.head(mean_pool(hs[-1], batch["attention_mask"]).float())
        z = self.proj(mean_pool(hs[self.supcon_layer], batch["attention_mask"]).float()) if need_proj else None
        return logits, z


@torch.no_grad()
def pooled_features(model, loader, layers, device):
    """Cache mean-pooled features for the given layer indices. Returns ({layer: [N, H] array}, labels)."""
    layers = list(dict.fromkeys(layers))  # dedupe: a repeated index would append the same features twice (rows != labels -> CUDA index error)
    feats, labels = {l: [] for l in layers}, []
    for batch in loader:
        y = batch["labels"]; inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        hs = model.hidden_states(inputs)
        for l in layers:
            feats[l].append(mean_pool(hs[l], inputs["attention_mask"]).float().cpu().numpy())
        labels.extend(y.tolist())
    return {l: np.concatenate(v) for l, v in feats.items()}, np.asarray(labels)


def trainable_state(model):
    """Only the weights that are trained (LoRA adapters + head + proj) - the frozen base model is not copied."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def save_checkpoint(path: Path, model, opt, sched, epoch, step, best_f1, best_state, history):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": trainable_state(model), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch, "step": step,
                "best_f1": best_f1, "best_state": best_state, "history": history}, tmp)
    tmp.replace(path)  # atomic: a crash while writing never leaves a half-written last.pt


def train_linear_head(train_x, train_y, valid_x, valid_y, epochs, device, seed, lr=5e-3):
    """Stage 2 for --mode supcon: linear classifier (softmax + CE) on frozen, standardized features.
    Features are cached, so many epochs are cheap; the epoch with the best valid macro-F1 is kept.
    Returns (head, mu, sd); apply (x - mu) / sd before calling head."""
    torch.manual_seed(seed)
    mu, sd = train_x.mean(0, keepdims=True), train_x.std(0, keepdims=True) + 1e-6
    X = torch.tensor((train_x - mu) / sd, device=device); Y = torch.tensor(train_y, device=device, dtype=torch.long)
    Xv = torch.tensor((valid_x - mu) / sd, device=device)
    head = nn.Linear(X.shape[1], NUM_LABELS).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state = -1.0, None
    for ep in range(epochs):
        perm = torch.randperm(len(X), device=device)
        for i in range(0, len(X), 256):
            idx = perm[i:i + 256]
            loss = F.cross_entropy(head(X[idx]), Y[idx]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            f1 = score(valid_y, head(Xv).argmax(-1).cpu().numpy())["macro_f1"]
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, mu, sd


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ce", "supcon", "ce_supcon"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--supcon_layer", type=int, default=18, help="hidden_states index (1..num_layers); 18 = middle of Qwen2.5-3B's 36 blocks")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--supcon_weight", type=float, default=1.0)
    ap.add_argument("--proj_dim", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=None, help="default 2e-4 with LoRA, 1e-5 for full fine-tuning")
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--no_lora", action="store_true", help="full fine-tuning (needs ~80GB for 3B)")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_mlp", action="store_true", help="also put LoRA on the MLP (gate/up/down) - more capacity to reshape the representation")
    ap.add_argument("--no_grad_ckpt", action="store_true")
    ap.add_argument("--head_epochs", type=int, default=50, help="stage-2 linear head epochs on cached features (supcon mode; cheap)")
    ap.add_argument("--ckpt_every", type=int, default=100, help="save results/<run>/checkpoint/last.pt every N optimizer steps (and at each epoch end)")
    ap.add_argument("--resume", action="store_true", help="continue from results/<run>/checkpoint/last.pt if it exists (after a Colab disconnect)")
    ap.add_argument("--no_save_model", action="store_true", help="do not save the trained adapter/heads to results/<run>/model/")
    ap.add_argument("--ckpt_full", action="store_true", help="also write checkpoints for full fine-tuning (--no_lora): ~37GB per save for a 3B model - off by default, Drive cannot take it")
    ap.add_argument("--save_full_model", action="store_true", help="also save the weights of a full fine-tuning run (~12GB for a 3B model) - off by default")
    ap.add_argument("--force", action="store_true", help="re-run even if results/<run>/metrics.json already exists (default: skip finished runs)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true", help="tiny run (Qwen2.5-0.5B, 256 sentences, 1 epoch) to check the pipeline")
    return ap


def make_run_name(args, lora: bool) -> str:
    slug = args.model.split("/")[-1].lower().replace(".", "")
    return (f"{slug}_{args.mode}" + (f"_L{args.supcon_layer}" if args.mode != "ce" else "") + (f"_w{args.supcon_weight:g}" if args.mode == "ce_supcon" else "")
            + ("_lora" if lora else "_full") + ("mlp" if (lora and args.lora_mlp) else "") + f"_bs{args.bs * args.grad_accum}_s{args.seed}" + ("_quick" if args.quick else ""))


def save_policy(args, lora: bool) -> tuple:
    """(write checkpoints?, save trained weights?).  LoRA runs: yes/yes (a few hundred MB).  Full fine-tuning: no/no unless
    asked - a checkpoint holds every fp32 weight plus two AdamW moments (~37GB for 3B) and the 2026-11-24 run died with
    `RuntimeError: basic_ios::clear: iostream error` writing it to Drive.  A full run takes ~3 min anyway, so just re-run."""
    ckpt = args.ckpt_every > 0 and not args.quick and (lora or args.ckpt_full)
    save = not args.no_save_model and not args.quick and (lora or args.save_full_model)
    return ckpt, save


def stage2_layers(num_layers: int, supcon_layer: int) -> list:
    """Layers that get a stage-2 linear head: the last layer (main numbers) and the SupCon layer (extra).
    Never duplicated - a repeated index would make pooled_features return twice as many rows as labels."""
    return [num_layers] if supcon_layer == num_layers else [num_layers, supcon_layer]


def main():
    args = build_parser().parse_args()
    lora = not args.no_lora
    if args.lr is None:
        args.lr = 2e-4 if lora else 1e-5
    if args.quick:
        args.model, args.epochs, args.head_epochs = "Qwen/Qwen2.5-0.5B", 1, 10
    set_seed(args.seed)
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = make_run_name(args, lora)
    print(f"== {run_name} | device={device}")
    if (RESULT_DIR / run_name / "metrics.json").exists() and not args.force and not args.quick:
        print(f"skip: {RESULT_DIR / run_name / 'metrics.json'} exists (use --force to re-run)"); return

    # ---- data
    data = load_all(limit=256 if args.quick else None)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    loaders = {k: make_loader(tok, *v, args.max_len, 64, shuffle=False) for k, v in data.items()}
    train_loader = make_loader(tok, *data["sst3_train"], args.max_len, args.bs, shuffle=True, seed=args.seed)

    # ---- model
    # LoRA: frozen base in bf16.  Full fine-tuning: fp32 master weights + bf16 autocast (needs ~60GB for 3B).
    dtype = torch.bfloat16 if (device.type == "cuda" and lora) else torch.float32
    try:
        encoder = AutoModel.from_pretrained(args.model, dtype=dtype)          # transformers >= 5
    except TypeError:
        encoder = AutoModel.from_pretrained(args.model, torch_dtype=dtype)    # transformers 4.x
    use_amp = device.type == "cuda" and not lora
    num_layers, hidden = encoder.config.num_hidden_layers, encoder.config.hidden_size
    supcon_layer = min(args.supcon_layer, num_layers)
    if not args.no_grad_ckpt:
        encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if lora:
            encoder.enable_input_require_grads()
    if lora:
        from peft import LoraConfig, get_peft_model
        targets = ["q_proj", "k_proj", "v_proj", "o_proj"] + (["gate_proj", "up_proj", "down_proj"] if args.lora_mlp else [])
        encoder = get_peft_model(encoder, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, target_modules=targets, bias="none"))
    model = SentimentLLM(encoder, hidden, supcon_layer, args.proj_dim).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model={args.model} layers={num_layers} hidden={hidden} supcon_layer={supcon_layer} lora={lora} trainable={n_trainable / 1e6:.1f}M")

    use_ce, use_sc = args.mode in ("ce", "ce_supcon"), args.mode in ("supcon", "ce_supcon")
    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    aux_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr}, {"params": aux_params, "lr": args.head_lr}], weight_decay=0.01)
    total = (len(train_loader) // args.grad_accum) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), max(1, total))
    logits_fn = lambda b: model(b, need_proj=False)[0]  # noqa: E731

    # ---- stage 1: training (with periodic checkpoints so a Colab disconnect does not lose the run)
    ckpt_path = RESULT_DIR / run_name / "checkpoint" / "last.pt"
    do_ckpt, do_save = save_policy(args, lora)
    if not lora and not (do_ckpt and do_save):
        print("full fine-tuning: checkpoints / trained weights are NOT written (12-37GB each; --ckpt_full / --save_full_model to force)")
    best_f1, best_state, history, start_epoch, skip_steps, opt_steps = -1.0, None, [], 1, 0, 0
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ck["model"], strict=False); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        best_f1, best_state, history = ck["best_f1"], ck["best_state"], ck["history"]
        start_epoch, skip_steps = ck["epoch"], ck["step"]
        print(f"resumed from {ckpt_path}: epoch {start_epoch}, step {skip_steps}")
    for epoch in range(start_epoch, args.epochs + 1):
        model.train(); sums = {"loss": 0.0, "ce": 0.0, "supcon": 0.0}; n = 0
        for step, batch in enumerate(train_loader):
            if epoch == start_epoch and step < skip_steps:
                continue  # same seed -> same batch order, so skipping reproduces the position before the disconnect
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, z = model(batch, need_proj=use_sc)
            loss = torch.zeros((), device=device)
            if use_ce:
                ce = F.cross_entropy(logits, batch["labels"]); loss = loss + ce; sums["ce"] += ce.item()
            if use_sc:
                sc = supcon_loss(z, batch["labels"], args.temperature); loss = loss + args.supcon_weight * sc; sums["supcon"] += sc.item()
            (loss / args.grad_accum).backward(); sums["loss"] += loss.item(); n += 1
            if (step + 1) % args.grad_accum == 0 or step + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); opt_steps += 1
                if do_ckpt and opt_steps % args.ckpt_every == 0:
                    save_checkpoint(ckpt_path, model, opt, sched, epoch, step + 1, best_f1, best_state, history)
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.4f}", flush=True)
        model.eval()
        rec = {"epoch": epoch, **{k: round(v / max(1, n), 4) for k, v in sums.items()}}
        if use_ce:
            v = evaluate_valid(logits_fn, loaders, device)
            rec["valid_acc"], rec["valid_f1"] = v["accuracy"], v["macro_f1"]
            print(f"[epoch {epoch}] loss={rec['loss']} valid_f1={rec['valid_f1']}", flush=True)
            if rec["valid_f1"] > best_f1:
                best_f1, best_state = rec["valid_f1"], trainable_state(model)
        else:
            print(f"[epoch {epoch}] supcon={rec['supcon']}", flush=True)
        history.append(rec)
        if do_ckpt:  # epoch-end checkpoint: next epoch starts from step 0
            save_checkpoint(ckpt_path, model, opt, sched, epoch + 1, 0, best_f1, best_state, history)
        skip_steps = 0
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    model.eval()

    # ---- evaluation
    config = {**vars(args), "lora": lora, "num_layers": num_layers, "supcon_layer": supcon_layer, "trainable_params": n_trainable}
    if use_ce:
        metrics, preds = evaluate_all(logits_fn, loaders, device)
        metrics["best_epoch"] = max(history, key=lambda h: h["valid_f1"])["epoch"]
    else:
        # stage 2: frozen encoder + linear head trained with CE on cached last-layer features (also reported for the supcon layer)
        layers = stage2_layers(num_layers, supcon_layer)
        feats = {name: pooled_features(model, loaders[name], layers, device) for name in loaders}
        metrics, preds = {}, {}
        for l in layers:
            head, mu, sd = train_linear_head(feats["sst3_train"][0][l], feats["sst3_train"][1], feats["sst3_valid"][0][l], feats["sst3_valid"][1], args.head_epochs, device, args.seed)
            res, pr = {}, {}
            with torch.no_grad():
                for name in ("sst3_valid", "sst3_test", "dynasent_r1", "dynasent_r2"):
                    p = head(torch.tensor((feats[name][0][l] - mu) / sd, device=device)).argmax(-1).cpu().tolist(); g = feats[name][1].tolist()
                    res[name] = score(g, p); pr[name] = (g, p)
            g = pr["dynasent_r1"][0] + pr["dynasent_r2"][0]; p = pr["dynasent_r1"][1] + pr["dynasent_r2"][1]
            res["dynasent_all"] = score(g, p); pr["dynasent_all"] = (g, p)
            if l == num_layers:
                metrics, preds = res, pr                      # main numbers: head on the last layer
            if l == supcon_layer:
                metrics["head_on_supcon_layer"] = dict(res)   # extra: head directly on the SupCon layer (a copy, so L36 == last layer does not nest itself)
        metrics["stage2"] = f"frozen encoder + standardized features + linear head (softmax/CE, {args.head_epochs} epochs, best valid epoch) on mean-pooled last layer"
    save_results(run_name, config, metrics, history, preds, data, started, quick=args.quick)
    if do_save:
        out = RESULT_DIR / run_name / "model"; out.mkdir(parents=True, exist_ok=True)
        torch.save({"trainable": trainable_state(model), "config": config}, out / "trainable_weights.pt")  # LoRA + head + proj (~40MB)
        if lora:
            model.encoder.save_pretrained(out / "lora_adapter")
        print("trained weights saved to", out)


if __name__ == "__main__":
    main()
