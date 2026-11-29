#!/usr/bin/env python
"""Phase 1a: save Reddit listing + post pages as raw HTML with a real (headful) Chromium via Playwright.

No Reddit API. Reddit blocks plain HTTP clients and headless browsers with a "network security" page, so this
opens a visible Chromium window (WSLg) and lets the normal page load. Everything downstream is regex over the
saved HTML (see extract_reddit_sentences.py), so the raw pages are the reproducible artifact.

Usage:
    python src/reddit/fetch_reddit_html.py --config configs/reddit_fetch.json [--force] [--limit-sources N]

Outputs (data/reddit/raw_html/):
    listings/<domain>__<source>.html       listing pages
    posts/<domain>/<post_id>.html          post pages (title, body, ~25 server-rendered comments)
    manifest.jsonl                         one line per saved post (append-only; rerun skips saved posts)
"""
from __future__ import annotations

import argparse
import html as htmllib
import json
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW = PROJECT_ROOT / "data" / "reddit" / "raw_html"
POST_TAG = re.compile(r"<shreddit-post\b[^>]*>")
ATTR = re.compile(r'\b([a-z-]+)="([^"]*)"')
BLOCK_MARKER = "blocked by network security"


def parse_listing(html: str) -> list[dict]:
    posts = {}
    for m in POST_TAG.finditer(html):
        a = dict(ATTR.findall(m.group(0)))
        pid, pl = a.get("id"), a.get("permalink")
        if not pid or not pl:
            continue
        try:
            nc = int(a.get("comment-count", "0"))
        except ValueError:
            nc = 0
        rec = {"post_id": pid.replace("t3_", ""), "permalink": pl, "title": htmllib.unescape(a.get("post-title", "")),
               "subreddit": a.get("subreddit-prefixed-name", a.get("subreddit-name", "")), "comment_count": nc,
               "post_type": a.get("post-type", ""), "score": a.get("score", "")}
        if rec["post_id"] not in posts or not posts[rec["post_id"]]["title"]:
            posts[rec["post_id"]] = rec
    return list(posts.values())


def load_manifest() -> dict[str, dict]:
    mf = RAW / "manifest.jsonl"
    out = {}
    if mf.exists():
        for line in mf.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line); out[r["post_id"]] = r
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "reddit_fetch.json"))
    ap.add_argument("--force", action="store_true", help="re-download posts already in the manifest")
    ap.add_argument("--limit-sources", type=int, default=None, help="only the first N sources per domain (testing)")
    ap.add_argument("--posts-per-source", type=int, default=None)
    ap.add_argument("--domains", default=None, help="comma-separated subset of domains to fetch, e.g. product")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    pps = args.posts_per_source or cfg["posts_per_source"]
    (RAW / "listings").mkdir(parents=True, exist_ok=True)
    manifest = {} if args.force else load_manifest()
    lo, hi = cfg["delay_sec"]

    from playwright.sync_api import sync_playwright

    stats = {"sources": 0, "listing_posts": 0, "posts_saved": 0, "posts_skipped_existing": 0, "blocked_pages": 0, "errors": 0}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=cfg.get("headless", False))
        ctx = browser.new_context(viewport={"width": 1280, "height": 900}, locale="en-US")
        page = ctx.new_page()

        backoffs = cfg.get("backoff_sec", [60, 180, 420, 900])

        def fetch(url: str, wait_ms: int, scrolls: int = 0) -> str | None:
            """Load a page; on HTTP errors (Reddit rate limiting -> 429/403) back off and retry a few times."""
            for attempt in range(len(backoffs) + 1):
                try:
                    resp = page.goto(url, wait_until="domcontentloaded", timeout=60000)
                    status = resp.status if resp else None
                    if status and status >= 400:
                        raise RuntimeError(f"HTTP {status}")
                    page.wait_for_timeout(wait_ms)
                    for _ in range(scrolls):
                        page.mouse.wheel(0, 4000); page.wait_for_timeout(1500)
                    html = page.content()
                except Exception as e:  # noqa: BLE001
                    msg = str(e)[:160]
                    if attempt < len(backoffs) and ("HTTP" in msg or "ERR_HTTP_RESPONSE_CODE_FAILURE" in msg or "Timeout" in msg):
                        print(f"  [rate-limit?] {url}: {msg} -> sleeping {backoffs[attempt]}s (attempt {attempt + 1})", file=sys.stderr, flush=True)
                        stats["backoffs"] = stats.get("backoffs", 0) + 1
                        time.sleep(backoffs[attempt]); continue
                    print(f"  [error] {url}: {msg}", file=sys.stderr, flush=True); stats["errors"] += 1
                    return None
                if BLOCK_MARKER in html:
                    print(f"  [blocked] {url}", file=sys.stderr, flush=True); stats["blocked_pages"] += 1
                    return None
                return html
            return None

        wanted = set(args.domains.split(",")) if args.domains else None
        for domain, sources in cfg["domains"].items():
            if wanted and domain not in wanted:
                continue
            for src in sources[: args.limit_sources] if args.limit_sources else sources:
                stats["sources"] += 1
                print(f"[{domain}] {src['name']} -> {src['url']}", flush=True)
                html = fetch(src["url"], cfg["listing_wait_ms"], cfg["listing_scrolls"])
                if not html:
                    continue
                (RAW / "listings" / f"{domain}__{src['name']}.html").write_text(html, encoding="utf-8")
                posts = [x for x in parse_listing(html) if x["comment_count"] >= cfg["min_comments"]]
                posts.sort(key=lambda r: r["comment_count"], reverse=True)
                stats["listing_posts"] += len(posts)
                print(f"  listing posts (>= {cfg['min_comments']} comments): {len(posts)}", flush=True)
                taken = 0
                for rec in posts:
                    if taken >= pps:
                        break
                    if rec["post_id"] in manifest:
                        stats["posts_skipped_existing"] += 1; taken += 1
                        continue
                    time.sleep(random.uniform(lo, hi))
                    h = fetch("https://www.reddit.com" + rec["permalink"], cfg["post_wait_ms"])
                    if not h:
                        continue
                    pdir = RAW / "posts" / domain; pdir.mkdir(parents=True, exist_ok=True)
                    (pdir / f"{rec['post_id']}.html").write_text(h, encoding="utf-8")
                    entry = {**rec, "domain": domain, "source": src["name"], "saved_at": datetime.now(timezone.utc).isoformat(),
                             "bytes": len(h), "n_comment_tags": h.count("<shreddit-comment "),
                             "path": str((pdir / f"{rec['post_id']}.html").relative_to(PROJECT_ROOT))}
                    with (RAW / "manifest.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    manifest[rec["post_id"]] = entry
                    stats["posts_saved"] += 1; taken += 1
                    print(f"  saved {rec['post_id']} ({entry['n_comment_tags']} comments) {rec['title'][:60]!r}", flush=True)
                time.sleep(random.uniform(lo, hi))
        browser.close()
    print(json.dumps(stats, indent=2))
    (RAW / f"fetch_stats_{datetime.now().strftime('%Y%m%d-%H%M')}.json").write_text(json.dumps({"config": cfg, "stats": stats}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
