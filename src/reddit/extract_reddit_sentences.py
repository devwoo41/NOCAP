#!/usr/bin/env python
"""Phase 1b: regex-extract candidate sentences from the saved Reddit HTML (no API, no HTML parser library).

Reads data/reddit/raw_html/posts/<domain>/<post_id>.html (+ manifest.jsonl), pulls post titles, post bodies and
comment bodies with regular expressions, splits them into sentences, filters, deduplicates, tags opinion cues and
draws a seeded, domain-balanced sample.

Usage:
    python src/reddit/extract_reddit_sentences.py [--config configs/reddit_extract.json] [--raw-dir DIR] [--force]

Outputs (data/reddit/raw/):
    reddit_candidates.jsonl    every sentence passing the filters (deduplicated)
    reddit_sentences.jsonl     seeded sample: target_per_domain per domain, cue_fraction opinionated
    reddit_extract_stats.json  counts per domain / subreddit / source_type / filter reason
"""
from __future__ import annotations

import argparse
import hashlib
import html as htmllib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "reddit" / "raw_html"
OUT_DIR = PROJECT_ROOT / "data" / "reddit" / "raw"
DEFAULT_CFG = {
    "seed": 42, "target_per_domain": 150, "cue_fraction": 0.7, "max_sentences_per_comment": 3, "max_per_post": 40,
    "filters": {"min_words": 6, "max_words": 40, "min_ascii_ratio": 0.95,
                "exclude_substrings": ["http://", "https://", "www.", "[deleted]", "[removed]", "edit:", "/r/", "/u/", " u/", " r/", "reddit", "upvote", "downvote", "mods ", "moderator"],
                "exclude_if_starts_with": [">", "*", "-", "|", "#", "^"]},
}
OPINION_CUES = {
    "love", "loved", "hate", "hated", "great", "terrible", "awful", "amazing", "boring", "bored", "disappointed",
    "disappointing", "worth", "waste", "recommend", "best", "worst", "good", "bad", "fantastic", "horrible", "brilliant",
    "mediocre", "overrated", "underrated", "masterpiece", "garbage", "enjoyed", "enjoy", "fun", "dull", "beautiful",
    "ugly", "perfect", "flawless", "broken", "cheap", "solid", "excellent", "poor", "awesome", "meh", "okay", "fine",
    "decent", "regret", "happy", "sad", "angry", "frustrating", "annoying", "impressed", "impressive", "favorite",
    "favourite", "stunning", "lame", "trash", "incredible", "unwatchable", "useless", "flimsy", "sturdy", "comfortable",
    "uncomfortable", "overpriced", "bargain", "refund", "gorgeous", "pathetic", "genius", "clunky", "smooth", "janky",
}

# --- regexes over Reddit's server-rendered HTML (shreddit-* web components)
RE_POST_TAG = re.compile(r"<shreddit-post\b[^>]*>")
RE_COMMENT_TAG = re.compile(r"<shreddit-comment\b[^>]*>")
RE_ATTR = re.compile(r'\b([a-z-]+)="([^"]*)"')
RE_BODY_START = re.compile(r'id="(t[13]_[a-z0-9]+)-post-rtjson-content"[^>]*>')
RE_P = re.compile(r"<p\b[^>]*>(.*?)</p>", re.S)
RE_TAG = re.compile(r"<[^>]+>")
RE_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[A-Z0-9])")
RE_WS = re.compile(r"\s+")


def clean(fragment: str) -> str:
    text = RE_TAG.sub(" ", fragment)
    text = htmllib.unescape(text).replace("​", " ")
    return RE_WS.sub(" ", text).strip()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in RE_SENT_SPLIT.split(text) if s.strip()]


def body_blocks(html: str) -> dict[str, str]:
    """Map thing id (t3_xxx post / t1_xxx comment) -> plain text of its body (paragraphs joined by newlines)."""
    out = {}
    starts = list(RE_BODY_START.finditer(html))
    for i, m in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(html)
        chunk = html[m.end(): end]
        cut = re.search(r"</shreddit-comment>|<shreddit-comment\b|<shreddit-comment-tree\b", chunk)
        if cut:
            chunk = chunk[: cut.start()]
        paras = [clean(p) for p in RE_P.findall(chunk)]
        paras = [p for p in paras if p]
        if paras:
            out[m.group(1)] = "\n".join(paras)
    return out


def comment_meta(html: str) -> dict[str, dict]:
    meta = {}
    for m in RE_COMMENT_TAG.finditer(html):
        a = dict(RE_ATTR.findall(m.group(0)))
        tid = a.get("thingid")
        if tid:
            meta[tid] = {"author": a.get("author", ""), "depth": a.get("depth", ""), "score": a.get("score", "")}
    return meta


def norm_key(s: str) -> str:
    return hashlib.sha1(re.sub(r"[^a-z0-9]", "", s.lower()).encode()).hexdigest()


def passes(s: str, f: dict, reasons: Counter) -> bool:
    words = s.split()
    if len(words) < f["min_words"]:
        reasons["too_short"] += 1; return False
    if len(words) > f["max_words"]:
        reasons["too_long"] += 1; return False
    if sum(ch.isascii() for ch in s) / max(1, len(s)) < f["min_ascii_ratio"]:
        reasons["non_ascii"] += 1; return False
    low = s.lower()
    if any(x.lower() in low for x in f["exclude_substrings"]):
        reasons["excluded_substring"] += 1; return False
    if any(s.startswith(p) for p in f["exclude_if_starts_with"]):
        reasons["excluded_prefix"] += 1; return False
    if not re.search(r"[.!?]$", s):
        reasons["no_terminal_punct"] += 1; return False
    if not re.search(r"[A-Za-z]{3,}", s):
        reasons["no_alpha"] += 1; return False
    if re.search(r"[A-Z]{6,}", s) and sum(c.isupper() for c in s) / max(1, sum(c.isalpha() for c in s)) > 0.5:
        reasons["shouting"] += 1; return False
    return True


def has_cue(s: str) -> bool:
    return bool(set(re.findall(r"[a-z']+", s.lower())) & OPINION_CUES)


def extract(raw_dir: Path, cfg: dict):
    f = cfg["filters"]
    reasons, candidates, seen = Counter(), [], set()
    manifest = {}
    mf = raw_dir / "manifest.jsonl"
    if mf.exists():
        for line in mf.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line); manifest[r["post_id"]] = r
    files = sorted((raw_dir / "posts").rglob("*.html"))
    per_post = Counter()

    def add(sentence, meta):
        pid = meta["post_id"]
        if per_post[pid] >= cfg["max_per_post"]:
            reasons["post_cap"] += 1; return
        k = norm_key(sentence)
        if k in seen:
            reasons["duplicate"] += 1; return
        if not passes(sentence, f, reasons):
            return
        seen.add(k); per_post[pid] += 1
        candidates.append({"id": f"rd_{k[:12]}", "sentence": sentence, "n_words": len(sentence.split()), "has_cue": has_cue(sentence), **meta})

    for path in files:
        domain, post_id = path.parent.name, path.stem
        html = path.read_text(encoding="utf-8", errors="ignore")
        m = RE_POST_TAG.search(html)
        pa = dict(RE_ATTR.findall(m.group(0))) if m else {}
        man = manifest.get(post_id, {})
        base = {"domain": domain, "post_id": post_id, "subreddit": pa.get("subreddit-prefixed-name", man.get("subreddit", "")),
                "permalink": pa.get("permalink", man.get("permalink", "")), "post_title": htmllib.unescape(pa.get("post-title", man.get("title", "")))}
        title = htmllib.unescape(pa.get("post-title", man.get("title", "")))
        for s in split_sentences(clean(title)):
            add(s, {**base, "source_type": "post_title", "thing_id": f"t3_{post_id}", "depth": "", "score": pa.get("score", "")})
        bodies = body_blocks(html)
        cmeta = comment_meta(html)
        for tid, text in bodies.items():
            if tid.startswith("t3_"):
                for s in split_sentences(clean(text.replace("\n", " "))):
                    add(s, {**base, "source_type": "post_body", "thing_id": tid, "depth": "", "score": pa.get("score", "")})
            else:
                n = 0
                for para in text.split("\n"):
                    for s in split_sentences(para):
                        if n >= cfg["max_sentences_per_comment"]:
                            break
                        before = len(candidates)
                        add(s, {**base, "source_type": "comment", "thing_id": tid, **cmeta.get(tid, {"author": "", "depth": "", "score": ""})})
                        n += len(candidates) - before
    return candidates, reasons, len(files)


def sample_balanced(candidates, cfg):
    rng = random.Random(cfg["seed"])
    out = []
    for domain in sorted({c["domain"] for c in candidates}):
        pool = [c for c in candidates if c["domain"] == domain]
        cue = [c for c in pool if c["has_cue"]]; nocue = [c for c in pool if not c["has_cue"]]
        rng.shuffle(cue); rng.shuffle(nocue)
        n = cfg["target_per_domain"]
        n_cue = min(len(cue), round(n * cfg["cue_fraction"]))
        n_nocue = min(len(nocue), n - n_cue)
        if n_cue + n_nocue < n:
            n_cue = min(len(cue), n - n_nocue)
        out.extend(cue[:n_cue] + nocue[:n_nocue])
    rng.shuffle(out)
    for i, r in enumerate(out):
        r["sample_idx"] = i
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = dict(DEFAULT_CFG)
    if args.config:
        cfg.update(json.loads(Path(args.config).read_text()))
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / "reddit_sentences.jsonl"
    if final.exists() and not args.force:
        print(f"{final} exists; use --force to re-extract."); return 0
    candidates, reasons, n_files = extract(Path(args.raw_dir), cfg)
    sample = sample_balanced(candidates, cfg)
    for name, rows in (("reddit_candidates.jsonl", candidates), ("reddit_sentences.jsonl", sample)):
        with (out_dir / name).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"n_html_files": n_files, "n_candidates": len(candidates), "n_sampled": len(sample),
             "per_domain_candidates": dict(Counter(c["domain"] for c in candidates)),
             "per_domain_sampled": dict(Counter(c["domain"] for c in sample)),
             "cue_in_sample": sum(c["has_cue"] for c in sample),
             "source_type_in_sample": dict(Counter(c["source_type"] for c in sample)),
             "per_subreddit_candidates": dict(Counter(c["subreddit"] for c in candidates)),
             "filter_reasons": dict(reasons), "config": cfg}
    (out_dir / "reddit_extract_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in stats.items() if k != "config"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
