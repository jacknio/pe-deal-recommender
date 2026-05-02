"""GP website fund-description orchestrator.

Phase 4 Tier-2 enricher. For each top-N GP, discover the firm's fund-
listing page on its website, scrape fund blocks, dispatch to the shared
subagent orchestrator for structured per-fund extraction.

This module currently contains the HTML extraction helpers + URL
discovery. CLI + full orchestration are added in a subsequent task.

Usage (once wired):
    python -m backend.data_pipeline.enrich_gp_websites --profile public --top-n 50
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup


_FUND_PAGE_CANDIDATES = [
    "/funds",
    "/our-funds",
    "/portfolio",
    "/investments",
    "/strategies",
    "/our-strategies",
]

_MIN_BLOCK_CHARS = 30
_MAX_BLOCK_CHARS = 5000

_FUND_LIKE_CLASS_RE = re.compile(r"(fund|strategy|portfolio|investment)", re.IGNORECASE)


def extract_fund_blocks(html: str) -> list[str]:
    """Parse HTML and return candidate fund-description text blocks.

    A block is any <section>, <article>, or <div> whose class matches
    fund/strategy/portfolio/investment, where the rendered text length
    is within [_MIN_BLOCK_CHARS, _MAX_BLOCK_CHARS]. Duplicates are
    collapsed on exact text match.
    """
    soup = BeautifulSoup(html, "html.parser")
    candidates: list[Any] = []
    for tag in ("section", "article"):
        candidates.extend(soup.find_all(tag))
    candidates.extend(soup.find_all("div", class_=_FUND_LIKE_CLASS_RE))

    blocks: list[str] = []
    seen: set[str] = set()
    for elt in candidates:
        text = " ".join(elt.get_text(separator=" ", strip=True).split())
        if len(text) < _MIN_BLOCK_CHARS or len(text) > _MAX_BLOCK_CHARS:
            continue
        if text in seen:
            continue
        seen.add(text)
        blocks.append(text)
    return blocks


def discover_fund_page_url(
    base_url: str, client: httpx.Client | None = None,
) -> str | None:
    """Return the first URL under base_url that responds 200 at one of
    the common fund-listing paths, or None if base_url is invalid or
    no candidate responds.

    Does HEAD requests to avoid downloading full pages.
    """
    parsed = urlparse(base_url)
    if not parsed.scheme or not parsed.netloc:
        return None

    close_client = False
    if client is None:
        client = httpx.Client(follow_redirects=True, timeout=20.0)
        close_client = True
    try:
        for path in _FUND_PAGE_CANDIDATES:
            url = urljoin(base_url, path)
            try:
                resp = client.head(url)
            except httpx.HTTPError:
                continue
            if resp.status_code == 200:
                return url
        return None
    finally:
        if close_client:
            client.close()


import argparse
import csv
import json
from datetime import datetime, timezone


# Curated firm -> homepage map for GPs we have data on. Only firms where
# the website is publicly reachable without Cloudflare JS-challenge walls.
# Extend as you verify more. Blackstone/KKR/Apollo/Carlyle etc. all sit
# behind Cloudflare and drop raw httpx requests, so they're omitted until
# a browser-automation path gets wired.
_FIRM_URLS: dict[str, str] = {
    "Thoma Bravo":       "https://www.thomabravo.com/",
    "Silver Lake":       "https://www.silverlake.com/",
    "Hellman & Friedman":"https://www.hf.com/",
    "Francisco Partners":"https://www.franciscopartners.com/",
    "Advent International": "https://www.adventinternational.com/",
    "Lexington Partners":"https://www.lexingtonpartners.com/",
    "Insight Partners":  "https://www.insightpartners.com/",
    "Vista Equity Partners": "https://www.vistaequitypartners.com/",
    "Bain Capital":      "https://www.baincapital.com/",
    "New Mountain":      "https://www.newmountaincapital.com/",
    "Cerberus":          "https://www.cerberus.com/",
    "Permira":           "https://www.permira.com/",
    "Nordic Capital":    "https://www.nordiccapital.com/",
    "Warburg Pincus":    "https://warburgpincus.com/",
    "General Atlantic":  "https://www.generalatlantic.com/",
    "General Catalyst":  "https://www.generalcatalyst.com/",
    "Clearlake":         "https://www.clearlake.com/",
    "Berkshire Partners":"https://www.berkshirepartners.com/",
    "Summit Partners":   "https://www.summitpartners.com/",
    "Charlesbank":       "https://www.charlesbank.com/",
}


def run(
    firm_urls: dict[str, str],
    out_dir: Path,
    timeout_s: float = 15.0,
    sleep_s: float = 0.5,
) -> dict:
    """Crawl each firm's fund-listing page, extract fund-description blocks,
    write a CSV + manifest. Best-effort — Cloudflare-protected domains are
    silently skipped and recorded as misses."""
    import time

    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    misses: list[dict[str, str]] = []

    with httpx.Client(
        follow_redirects=True, timeout=timeout_s,
        headers={"User-Agent": "Mozilla/5.0 (PE-recsys research crawler)"},
    ) as client:
        for firm, base_url in firm_urls.items():
            try:
                fund_url = discover_fund_page_url(base_url, client=client)
            except Exception as exc:
                misses.append({"firm": firm, "reason": f"discover_failed:{exc}"})
                continue
            if not fund_url:
                misses.append({"firm": firm, "reason": "no_fund_page_found"})
                continue

            try:
                resp = client.get(fund_url)
            except Exception as exc:
                misses.append({"firm": firm, "reason": f"get_failed:{exc}"})
                continue
            if resp.status_code != 200:
                misses.append({
                    "firm": firm, "reason": f"http_{resp.status_code}",
                })
                continue

            html = resp.text
            # Cloudflare challenge pages are small + mention 'cloudflare' / 'cf-'
            if ("cf-challenge" in html.lower() or
                "challenge-platform" in html.lower()):
                misses.append({"firm": firm, "reason": "cloudflare_challenge"})
                continue

            blocks = extract_fund_blocks(html)
            if not blocks:
                misses.append({"firm": firm, "reason": "no_blocks_extracted"})
                continue

            for i, block in enumerate(blocks):
                rows.append({
                    "gp_firm_name": firm,
                    "fund_name_best_match": "",  # needs LLM pass — see
                                                  # _enrich_schemas.GPWebsiteFundDesc
                    "description": block,
                    "sectors": "",
                    "geographies": "",
                    "block_idx": i,
                    "source_url": fund_url,
                })
            if sleep_s > 0:
                time.sleep(sleep_s)

    csv_path = out_dir / "gp_website_fund_desc.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        fieldnames = [
            "gp_firm_name", "fund_name_best_match", "description",
            "sectors", "geographies", "block_idx", "source_url",
        ]
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    manifest = {
        "source": "gp_website_fund_desc",
        "run_at": datetime.now(timezone.utc).isoformat(),
        "firms_attempted": len(firm_urls),
        "firms_hit": len({r["gp_firm_name"] for r in rows}),
        "blocks_extracted": len(rows),
        "miss_count": len(misses),
        "misses": misses[:50],
        "note": (
            "Raw block text only — downstream LLM pass needed to populate "
            "fund_name_best_match / sectors / geographies per "
            "GPWebsiteFundDesc schema (backend/data_pipeline/_enrich_schemas.py)."
        ),
    }
    (out_dir / "gp_website_fund_desc_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="public")
    ap.add_argument("--data-root", default="backend/data")
    ap.add_argument(
        "--firm", action="append",
        help=(
            "restrict to specific firm name(s). May be repeated. "
            "Defaults to the full curated _FIRM_URLS map."
        ),
    )
    args = ap.parse_args(argv)

    firm_urls = dict(_FIRM_URLS)
    if args.firm:
        firm_urls = {k: v for k, v in firm_urls.items() if k in args.firm}
        if not firm_urls:
            print(f"no firms matching {args.firm}", file=sys.stderr)
            return 1

    out_dir = Path(args.data_root) / args.profile / "_enrich"
    manifest = run(firm_urls, out_dir)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
