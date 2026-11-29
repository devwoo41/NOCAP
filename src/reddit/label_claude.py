#!/usr/bin/env python
"""Label Reddit sentences with Claude Fable 5.1 (3-class sentiment: negative / neutral / positive).

Two interchangeable backends:
  cli : headless Claude Code (`claude -p`) using the already-logged-in account (default when no API key)
  sdk : Anthropic Python SDK (needs ANTHROPIC_API_KEY in .env or the environment)

Usage:
    python src/reddit/label_claude.py [--backend auto|cli|sdk] [--batch-size 10] [--limit N] [--force]
    python src/reddit/label_claude.py --input some.jsonl --output out.jsonl   # ad-hoc file

Input : data/reddit/raw/reddit_sentences.jsonl   (rows with "id" and "sentence")
Output: results/reddit/reddit_claude_labels.jsonl (append-only cache; rerun resumes where it stopped)
        results/reddit/label_claude_calls.jsonl  (one line per API/CLI call: usage, timing, errors)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "reddit" / "raw" / "reddit_sentences.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "reddit" / "reddit_claude_labels.jsonl"
CALLS_LOG = PROJECT_ROOT / "results" / "reddit" / "label_claude_calls.jsonl"

MODEL_ID = "claude-fable-5-1"
LABELS = ("negative", "neutral", "positive")
PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """You are an expert annotator building a 3-class sentiment dataset that follows the SST / DynaSent conventions.

For each input sentence (taken from Reddit discussions about movies, TV shows, and consumer products) assign exactly one label:
- positive: the sentence expresses a clearly favorable attitude, evaluation, or emotion toward something (a film, product, scene, feature, experience, person, ...).
- negative: the sentence expresses a clearly unfavorable attitude, evaluation, or emotion.
- neutral: no clear positive or negative attitude is expressed: factual or descriptive statements, questions, plans, logistics, recommendations without evaluation, or sentences whose polarity is genuinely unclear. If positive and negative aspects are balanced so that no overall polarity dominates, label it neutral and set mixed=true.

Guidelines:
- Judge each sentence on its own; do not assume context from other sentences.
- Sarcasm and irony are labeled by the intended meaning, not the literal words.
- Sentiment toward any target counts, not only toward the main review object.
- Do not infer sentiment that is not actually expressed; mild hedged praise is still positive, mild complaint is still negative.
- confidence is your probability (0 to 1) that the label is correct.
- rationale is at most 20 words.
- Return every input id exactly once, in the same order, and nothing else."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "string", "enum": list(LABELS)},
                    "confidence": {"type": "number"},
                    "mixed": {"type": "boolean"},
                    "rationale": {"type": "string"},
                },
                "required": ["id", "label", "confidence", "mixed", "rationale"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_env(path: Path) -> dict:
    env = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def build_user_prompt(batch: list[dict]) -> str:
    payload = [{"id": r["id"], "sentence": r["sentence"]} for r in batch]
    return ("Label the following sentences. Respond with JSON matching the schema "
            "{\"items\": [{\"id\", \"label\", \"confidence\", \"mixed\", \"rationale\"}, ...]}.\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=0))


def extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in response")
    return json.loads(text[start:end + 1])


# ----------------------------------------------------------------------------- backends
class CliBackend:
    """Headless Claude Code. Runs from a temp dir with --restricted/--tools "" so no project settings, hooks,
    tools, or MCP servers are loaded; our own --system-prompt replaces the default one."""

    name = "cli"

    def __init__(self, model: str = MODEL_ID, effort: str = "high", timeout: int = 600):
        self.model, self.effort, self.timeout = model, effort, timeout
        self.cwd = tempfile.mkdtemp(prefix="teto_label_")

    def __call__(self, user_prompt: str) -> tuple[dict, dict]:
        cmd = [
            "claude", "-p", user_prompt,
            "--model", self.model,
            "--effort", self.effort,
            "--output-format", "json",
            "--json-schema", json.dumps(OUTPUT_SCHEMA),
            "--system-prompt", SYSTEM_PROMPT,
            "--tools", "",
            "--restricted",
            "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
        ]
        env = {k: v for k, v in os.environ.items() if k != "CLAUDE_PROJECT_DIR"}
        proc = subprocess.run(cmd, cwd=self.cwd, capture_output=True, text=True, timeout=self.timeout, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"claude -p exited {proc.returncode}: {proc.stderr.strip()[:500]} | {proc.stdout.strip()[:500]}")
        out = json.loads(proc.stdout)
        if out.get("is_error"):
            raise RuntimeError(f"claude -p error: {str(out.get('result'))[:500]}")
        data = out.get("structured_output")
        if not isinstance(data, dict):
            data = extract_json(out.get("result", ""))
        meta = {
            "backend": self.name, "model": self.model, "session_id": out.get("session_id"),
            "stop_reason": out.get("stop_reason"), "usage": out.get("usage"),
            "model_usage": out.get("modelUsage"), "duration_api_ms": out.get("duration_api_ms"),
            "total_cost_usd_list": out.get("total_cost_usd"),
        }
        return data, meta


class SdkBackend:
    """Anthropic Python SDK with structured outputs (output_config.format). Thinking is always on for
    claude-fable-5-1, so the `thinking` parameter is omitted; depth is controlled with output_config.effort.
    No server-side fallback by default: the labeler must stay Claude Fable 5.1 (enable with allow_fallback)."""

    name = "sdk"

    def __init__(self, api_key: str, model: str = MODEL_ID, effort: str = "high", allow_fallback: bool = False):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=api_key, max_retries=5, timeout=600.0)
        self.model, self.effort, self.allow_fallback = model, effort, allow_fallback

    def __call__(self, user_prompt: str) -> tuple[dict, dict]:
        kwargs = dict(
            model=self.model,
            max_tokens=8000,
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user_prompt}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        )
        if self.allow_fallback:
            resp = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            det = getattr(resp, "stop_details", None)
            raise RuntimeError(f"refusal: {getattr(det, 'category', None)} {getattr(det, 'explanation', None)}")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("max_tokens hit; reduce batch size")
        text = next(b.text for b in resp.content if b.type == "text")
        data = json.loads(text)
        meta = {
            "backend": self.name, "model": resp.model, "request_id": getattr(resp, "_request_id", None),
            "stop_reason": resp.stop_reason, "usage": resp.usage.to_dict() if hasattr(resp.usage, "to_dict") else None,
        }
        return data, meta


# ----------------------------------------------------------------------------- core
def validate(data: dict, batch: list[dict]) -> dict[str, dict]:
    items = data.get("items")
    if not isinstance(items, list):
        raise ValueError("missing items list")
    by_id = {}
    for it in items:
        if it.get("label") not in LABELS:
            raise ValueError(f"bad label {it.get('label')!r}")
        by_id[str(it.get("id"))] = it
    missing = [r["id"] for r in batch if r["id"] not in by_id]
    if missing:
        raise ValueError(f"missing ids: {missing[:5]} (+{max(0, len(missing) - 5)})")
    return by_id


def label_batch(backend, batch: list[dict], max_attempts: int = 3) -> tuple[dict[str, dict], dict]:
    last_err = None
    for attempt in range(1, max_attempts + 1):
        t0 = time.time()
        try:
            data, meta = backend(build_user_prompt(batch))
            by_id = validate(data, batch)
            meta.update({"attempt": attempt, "n": len(batch), "elapsed_sec": round(time.time() - t0, 2), "ok": True})
            return by_id, meta
        except Exception as e:  # noqa: BLE001
            last_err = e
            append_jsonl(CALLS_LOG, [{"ts": datetime.now(timezone.utc).isoformat(), "attempt": attempt, "n": len(batch),
                                      "ok": False, "error": str(e)[:800], "ids": [r["id"] for r in batch]}])
            print(f"  [warn] batch attempt {attempt} failed: {str(e)[:200]}", file=sys.stderr)
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"batch failed after {max_attempts} attempts: {last_err}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(DEFAULT_INPUT))
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--backend", choices=["auto", "cli", "sdk"], default="auto")
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None, help="label only the first N unlabeled sentences")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between calls")
    ap.add_argument("--allow-fallback", action="store_true", help="sdk only: allow server-side fallback to another model on refusal")
    ap.add_argument("--force", action="store_true", help="ignore the existing output cache (re-label everything)")
    ap.add_argument("--dry-run", action="store_true", help="print the first prompt and exit")
    args = ap.parse_args()

    inp, out = Path(args.input), Path(args.output)
    rows = read_jsonl(inp)
    if not rows:
        print(f"no input rows in {inp}")
        return 2
    done_ids = set() if args.force else {r["id"] for r in read_jsonl(out)}
    todo = [r for r in rows if r["id"] not in done_ids]
    if args.limit:
        todo = todo[: args.limit]
    print(f"input={len(rows)} already_labeled={len(done_ids)} todo={len(todo)} batch={args.batch_size}")
    if not todo:
        return 0
    if args.dry_run:
        print("--- SYSTEM ---\n" + SYSTEM_PROMPT + "\n--- USER ---\n" + build_user_prompt(todo[: args.batch_size]))
        return 0

    env = load_env(PROJECT_ROOT / ".env")
    api_key = os.environ.get("ANTHROPIC_API_KEY") or env.get("ANTHROPIC_API_KEY")
    backend_name = args.backend if args.backend != "auto" else ("sdk" if api_key else "cli")
    if backend_name == "sdk":
        if not api_key:
            print("sdk backend needs ANTHROPIC_API_KEY (.env or environment)")
            return 2
        backend = SdkBackend(api_key, effort=args.effort, allow_fallback=args.allow_fallback)
    else:
        backend = CliBackend(effort=args.effort)
    print(f"backend={backend_name} model={MODEL_ID} prompt_version={PROMPT_VERSION}")
    prompt_hash = hashlib.sha1(SYSTEM_PROMPT.encode()).hexdigest()[:10]

    n_done = 0
    for i in range(0, len(todo), args.batch_size):
        batch = todo[i: i + args.batch_size]
        try:
            by_id, meta = label_batch(backend, batch)
        except RuntimeError as e:
            print(f"  [error] {e}; falling back to single-sentence calls", file=sys.stderr)
            by_id, meta = {}, {"ok": False}
            for r in batch:
                try:
                    one, m1 = label_batch(backend, [r], max_attempts=2)
                    by_id.update(one)
                except RuntimeError as e2:
                    print(f"  [error] giving up on {r['id']}: {e2}", file=sys.stderr)
        ts = datetime.now(timezone.utc).isoformat()
        out_rows = []
        for r in batch:
            it = by_id.get(r["id"])
            if not it:
                continue
            out_rows.append({**r,
                             "claude_label": it["label"],
                             "claude_confidence": max(0.0, min(1.0, float(it.get("confidence", 0.0)))),
                             "claude_mixed": bool(it.get("mixed", False)),
                             "claude_rationale": str(it.get("rationale", ""))[:300],
                             "labeler_model": MODEL_ID, "backend": backend_name,
                             "prompt_version": PROMPT_VERSION, "prompt_hash": prompt_hash, "labeled_at": ts})
        append_jsonl(out, out_rows)
        append_jsonl(CALLS_LOG, [{"ts": ts, **meta, "ids": [r["id"] for r in batch]}])
        n_done += len(out_rows)
        print(f"  labeled {n_done}/{len(todo)}  (last batch: {len(out_rows)}/{len(batch)} ok)", flush=True)
        time.sleep(args.sleep)
    print(f"done. output={out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
