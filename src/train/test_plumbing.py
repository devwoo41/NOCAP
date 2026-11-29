#!/usr/bin/env python
"""Model-free plumbing test for train_llm.py: every `!python src/train/train_llm.py ...` line found in the notebooks
(Project_code/*.ipynb) is parsed and its stage-2 path (feature caching + linear head + metrics
dict) is exercised with a fake encoder.  Runs on CPU in seconds, downloads nothing.

  python src/train/test_plumbing.py            # run from Project_code/ (or anywhere; paths are resolved from this file)
"""
import json
import re
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import probe_layers as probe
import repr_analysis as repr_
from train_llm import build_parser, make_run_name, pooled_features, save_policy, stage2_layers, train_linear_head

ROOT = Path(__file__).resolve().parents[2]
NUM_LAYERS, HIDDEN = 36, 8  # Qwen2.5-3B has 36 blocks; hidden size is irrelevant for the plumbing


class FakeEncoder:
    def hidden_states(self, inputs):
        b, t = inputs["input_ids"].shape
        return [torch.randn(b, t, HIDDEN) for _ in range(NUM_LAYERS + 1)]  # embeddings + 36 layers


def notebook_commands(script: str = "train_llm"):
    """Every src/train/<script>.py invocation in the notebooks. `{var}` placeholders inside `for var in (...)` loops are
    expanded over all loop values, so each concrete command that Colab will run is checked."""
    cmds = []
    for nb in sorted(ROOT.glob("*.ipynb")):
        for cell in json.loads(nb.read_text())["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            loops = {v: [x.strip().strip("'\"") for x in vals.split(",") if x.strip()]
                     for v, vals in re.findall(r"for\s+(\w+)\s+in\s*\(([^)]*)\)", src)}
            for line in src.splitlines():
                m = re.search(r"python src/train/" + script + r"\.py\s+(.*)", line)
                if not m:
                    continue
                variants = [m.group(1).split("#")[0]]
                for var in re.findall(r"\{(\w+)\}", variants[0]):
                    variants = [v.replace("{" + var + "}", val) for v in variants for val in loops.get(var, ["1"])]
                cmds += [(nb.name, shlex.split(v)) for v in variants]
    return cmds


def check(nb_name, argv):
    args = build_parser().parse_args(argv)
    lora = not args.no_lora
    name = make_run_name(args, lora)
    assert re.fullmatch(r"[A-Za-z0-9_.\-]+", name), name
    supcon_layer = min(args.supcon_layer, NUM_LAYERS)
    do_ckpt, do_save = save_policy(args, lora)
    if not lora:  # a full fine-tuning checkpoint is ~37GB: it must never be written to Drive unless explicitly requested
        assert not do_ckpt and not do_save, (name, do_ckpt, do_save)
    elif not args.quick:
        assert do_ckpt and do_save, (name, do_ckpt, do_save)
    if args.mode == "supcon":  # stage 2 is the only path that depends on the layer list
        layers = stage2_layers(NUM_LAYERS, supcon_layer)
        assert len(layers) == len(set(layers)), layers
        loader = [{"input_ids": torch.ones(4, 5, dtype=torch.long), "attention_mask": torch.ones(4, 5, dtype=torch.long),
                   "labels": torch.tensor([0, 1, 2, 1])} for _ in range(3)]
        feats, labels = pooled_features(FakeEncoder(), loader, layers, torch.device("cpu"))
        for l in layers:
            assert feats[l].shape == (len(labels), HIDDEN), (l, feats[l].shape, len(labels))
            head, mu, sd = train_linear_head(feats[l], labels, feats[l], labels, 2, torch.device("cpu"), args.seed)
            assert head(torch.tensor((feats[l] - mu) / sd)).shape == (len(labels), 3)
        metrics = {}
        for l in layers:
            res = {"sst3_test": {"macro_f1": 0.0}}
            if l == NUM_LAYERS:
                metrics = res
            if l == supcon_layer:
                metrics["head_on_supcon_layer"] = dict(res)
        json.dumps(metrics)  # a self-referencing dict would raise here
        assert "head_on_supcon_layer" in metrics
    print(f"  ok  {nb_name:28s} {name}")


FAKE_SPLITS = ("sst3_train", "sst3_valid", "sst3_test", "dynasent_r1", "dynasent_r2")


def check_probe(nb_name, argv):
    """probe_layers.py: parse the notebook's arguments, then run the whole per-layer probe on a fake encoder."""
    args = probe.build_parser().parse_args(argv)
    name = probe.run_name_for(args)
    assert re.fullmatch(r"[A-Za-z0-9_.\-]+", name), name
    layers = probe.parse_layers(args.layers, NUM_LAYERS)
    assert layers == sorted(set(layers)) and max(layers) <= NUM_LAYERS, layers
    assert probe.parse_layers("4,8,8,99", NUM_LAYERS) == [4, 8, 36]
    mask = torch.ones(4, 5, dtype=torch.long); mask[0, 3:] = 0  # one padded sentence, to exercise last-token pooling
    loaders = {k: [{"input_ids": torch.ones(4, 5, dtype=torch.long), "attention_mask": mask.clone(), "labels": torch.tensor([0, 1, 2, 1])} for _ in range(2)] for k in FAKE_SPLITS}
    rows = probe.probe_layers(FakeEncoder(), loaders, [0, 18, 36, 36], torch.device("cpu"), 2, args.seed, args.pooling, args.probe)
    assert [r["layer"] for r in rows] == [0, 18, 36], [r["layer"] for r in rows]
    need = ({"sst3_test_f1", "dynasent_all_f1", "neutral_recall_dynasent", "scores"} if args.probe != "lr" else set()) | ({"lr_sst3_test_f1", "lr_dynasent_all_f1", "lr_C", "scores_lr"} if args.probe != "sgd" else set())
    assert all(set(r) >= need for r in rows), (need, set(rows[0]))
    json.dumps({str(r["layer"]): {k: r[k] for k in ("scores", "scores_lr") if k in r} for r in rows})
    print(f"  ok  {nb_name:28s} {name}")


def check_repr(nb_name, argv):
    """repr_analysis.py: parse the notebook's arguments, then run cosine statistics + probe per layer on a fake encoder."""
    args = repr_.build_parser().parse_args(argv)
    layers = list(dict.fromkeys(min(int(x), NUM_LAYERS) for x in args.layers.split(",") if x.strip()))  # clamped + deduped, as the script does
    assert layers and all(0 <= l <= NUM_LAYERS for l in layers), layers
    assert "base" in args.runs.split(",")
    torch.manual_seed(0)
    labels = torch.tensor([0, 1, 2, 1, 0, 2, 1, 0])
    loaders = {k: [{"input_ids": torch.ones(8, 5, dtype=torch.long), "attention_mask": torch.ones(8, 5, dtype=torch.long), "labels": labels} for _ in range(8)] for k in FAKE_SPLITS}
    rows = repr_.analyze_run(FakeEncoder(), loaders, layers + [layers[0]], torch.device("cpu"), 2, args.seed)
    assert [r["layer"] for r in rows] == layers, [r["layer"] for r in rows]
    for r in rows:
        for split in ("sst3_test", "dynasent_all"):
            for tag in ("raw", "centered"):
                st = r[f"{split}_{tag}"]; assert -1 <= st["intra"] <= 1 and -1 <= st["inter"] <= 1 and abs(st["gap"] - (st["intra"] - st["inter"])) < 2e-4, st  # values are rounded to 4 decimals
                assert set(st["intra_per_class"]) == {"negative", "neutral", "positive"} and len(st["centroid_cos"]) == 3
        assert 0 <= r["probe"]["dynasent_all"]["macro_f1"] <= 1 and 0 <= r["probe_lr"]["dynasent_all"]["macro_f1"] <= 1 and r["probe_lr"]["C"] in (0.001, 0.003, 0.01, 0.03, 0.1, 1.0)
    flat = repr_.flat_rows("fake_run", {"mode": "ce_supcon", "seed": 1, "supcon_layer": 18, "supcon_weight": 0.3, "bs": 32, "grad_accum": 2}, rows)
    assert len(flat) == len(layers) and flat[0]["effective_bs"] == 64 and "probe_dynasent_all_f1" in flat[0] and "lr_dynasent_all_f1" in flat[0]
    # the deterministic probe must give identical numbers on a second call and separate a linearly separable toy set
    rng = np.random.default_rng(1); Xtr = rng.normal(size=(150, 6)); ytr = (Xtr @ rng.normal(size=(6, 3))).argmax(1)  # linearly separable 3-class toy set
    h1, mu, sd, C1 = probe.fit_probe_lr(Xtr, ytr, Xtr, ytr, torch.device("cpu")); h2, _, _, C2 = probe.fit_probe_lr(Xtr, ytr, Xtr, ytr, torch.device("cpu"))
    assert C1 == C2 and torch.allclose(h1.weight, h2.weight), "fit_probe_lr is not deterministic"
    acc = (h1(torch.tensor((Xtr - mu) / sd, dtype=torch.float32)).argmax(-1).numpy() == ytr).mean(); assert acc > 0.85, acc
    json.dumps({"layers": rows})
    # a perfectly separated toy set must give a large positive centered gap and silhouette
    X = np.concatenate([np.random.default_rng(0).normal(size=(30, 4)) + 8 * np.eye(4)[k % 3] for k in range(3)]); y = np.repeat([0, 1, 2], 30)
    st = repr_.cosine_stats(X, y, center=True); assert st["gap"] > 0.5 and st["silhouette"] > 0.3, st
    print(f"  ok  {nb_name:28s} repr_analysis {len(layers)} layers")


def main():
    for nb_name, argv in notebook_commands("repr_analysis") + [("(edge)", ["--layers", "0,36,99", "--runs", "base"])]:
        check_repr(nb_name, argv)
    for nb_name, argv in notebook_commands("probe_layers") + [("(edge)", ["--pooling", "last", "--layers", "4,8,12", "--probe", "sgd"]), ("(edge)", ["--layers", "4", "--probe", "lr"])]:
        check_probe(nb_name, argv)
    cmds = notebook_commands()
    assert cmds, "no train_llm.py commands found in notebooks"
    for nb_name, argv in cmds:
        check(nb_name, argv)
    edges = (["--mode", "supcon", "--supcon_layer", "36"], ["--mode", "supcon", "--supcon_layer", "99"], ["--mode", "supcon", "--supcon_layer", "1"],
             ["--mode", "ce", "--no_lora"], ["--mode", "supcon", "--no_lora", "--supcon_layer", "36"])
    for extra in edges:
        check("(edge)", extra)
    args = build_parser().parse_args(["--mode", "ce", "--no_lora", "--ckpt_full", "--save_full_model"])
    assert save_policy(args, lora=False) == (True, True)
    print(f"PLUMBING_OK: {len(cmds)} notebook commands + {len(edges)} edge cases")


if __name__ == "__main__":
    main()
