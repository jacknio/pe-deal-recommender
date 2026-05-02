"""SEC ADV Part 2 brochure extraction orchestrator.

Phase 3 Tier-2 enricher. Downloads Part 2 brochure PDFs, extracts the
Item 4 Advisory Business section + Item 8 Methods of Analysis section,
hashes the extracted text, dispatches cache misses to the shared
subagent orchestrator for structured extraction.

This module currently contains the text-extraction helpers only.
Full CLI + orchestration wiring is added in a subsequent task.

Usage (once wired):
    python -m backend.data_pipeline.enrich_adv_brochures --profile public
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import httpx


# Section boundaries on Form ADV Part 2A brochures. The spec calls for
# capturing Item 4 (Advisory Business) and Item 8 (Methods of Analysis,
# Investment Strategies, Risk of Loss). Filings are inconsistent in
# formatting, so we match liberally.
_ITEM_4_RE = re.compile(r"item\s*4[\s\.\:]", re.IGNORECASE)
_ITEM_5_RE = re.compile(r"item\s*5[\s\.\:]", re.IGNORECASE)
_SECTION_8_RE = re.compile(r"item\s*8[\s\.\:]|methods of analysis", re.IGNORECASE)
_SECTION_9_RE = re.compile(r"item\s*9[\s\.\:]", re.IGNORECASE)

_MAX_SNIPPET_CHARS = 5000


def extract_brochure_text(pdf_path: Path) -> str:
    """Extract all text from a brochure PDF via pdfplumber.
    Raises FileNotFoundError if the PDF is missing; returns empty string
    if pdfplumber extracts no text (scanned/image-only PDFs)."""
    import pdfplumber
    with pdfplumber.open(pdf_path) as pdf:
        parts = []
        for page in pdf.pages:
            t = page.extract_text() or ""
            parts.append(t)
    return "\n".join(parts)


def section_8_and_item_4(full_text: str) -> str:
    """Return the concatenation of Item 4 + Item 8 sections, truncated
    to _MAX_SNIPPET_CHARS. Returns empty string when neither section is
    found."""
    item_4 = _slice_between(full_text, _ITEM_4_RE, _ITEM_5_RE)
    section_8 = _slice_between(full_text, _SECTION_8_RE, _SECTION_9_RE)
    combined = (item_4 + "\n\n" + section_8).strip()
    if not combined:
        return ""
    return combined[:_MAX_SNIPPET_CHARS]


def _slice_between(text: str, start_re: re.Pattern, end_re: re.Pattern) -> str:
    start = start_re.search(text)
    if not start:
        return ""
    end = end_re.search(text, pos=start.end())
    if end:
        return text[start.start():end.start()].strip()
    return text[start.start():].strip()


def download_brochure(url: str, dest: Path, client: httpx.Client | None = None) -> bytes:
    """Download a brochure PDF to dest, caching on disk. Returns raw bytes."""
    if dest.exists():
        return dest.read_bytes()
    if client is None:
        with httpx.Client(follow_redirects=True) as c:
            resp = c.get(url, timeout=60.0)
    else:
        resp = client.get(url, timeout=60.0)
    resp.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(resp.content)
    return resp.content


# --- prompt + run_extraction --------------------------------------------------

import argparse
import json
import time
from datetime import datetime, timezone
from typing import Callable

import pandas as pd

from backend.data_pipeline._enrich_schemas import BrochureExtraction
from backend.data_pipeline._subagent_orchestrator import extract_in_batches, sha1


def build_prompt(items: list[tuple[str, str]]) -> str:
    """Construct the batch extraction prompt. The subagent must return a
    single JSON object keyed by item hash, with one entry per item following
    the BrochureExtraction schema."""
    header = (
        "You are a structured-data extractor for SEC Form ADV Part 2 brochures.\n"
        "For EACH of the brochures below, return a JSON object keyed by its "
        "hash with these fields:\n"
        "  - strategies: list from {Buyout, Growth, Venture, Distressed, "
        "Credit, Real Estate, Infrastructure, Secondaries, Fund-of-Funds, Other}\n"
        "  - sectors: list from {Technology, Healthcare, Consumer, "
        "Industrials, Financial Services, Energy, Diversified, Other}\n"
        "  - geographies: list from {North America, Europe, Asia-Pacific, "
        "Latin America, Global, US, Other}\n"
        "  - target_fund_size_min_usd_millions: int or null\n"
        "  - target_fund_size_max_usd_millions: int or null\n"
        "Only populate fields the brochure explicitly describes. Leave null "
        "otherwise.\nOutput ONLY a valid JSON object. No prose, no markdown.\n\n"
    )
    body = "\n".join(f"--- brochure [hash={h}] ---\n{t}" for h, t in items)
    return header + body


def run_extraction(
    items: list[tuple[str, str, str, str]],
    cache_path: Path,
    out_dir: Path,
    batch_size: int = 50,
    max_concurrency: int = 4,
) -> dict[str, Any]:
    """Run extraction for a list of (hash, text, cik, firm_name) tuples.
    Writes CSV + manifest to out_dir. Returns manifest dict."""
    t0 = time.time()
    total = len(items)
    orchestrator_items = [(h, t) for h, t, _, _ in items]
    lookup = {h: (cik, firm) for h, _, cik, firm in items}

    failures_log = out_dir / "_schema_failures.log"
    extracted = extract_in_batches(
        items=orchestrator_items,
        prompt_builder=build_prompt,
        schema=BrochureExtraction,
        cache_path=cache_path,
        batch_size=batch_size,
        max_concurrency=max_concurrency,
        failures_log=failures_log,
    )

    rows = []
    for h, structured in extracted.items():
        cik, firm = lookup.get(h, ("", ""))
        rows.append({
            "cik": cik,
            "firm_name": firm,
            "strategies": ";".join(structured.get("strategies") or []),
            "sectors": ";".join(structured.get("sectors") or []),
            "geographies": ";".join(structured.get("geographies") or []),
            "target_fund_size_min_usd_millions": structured.get("target_fund_size_min_usd_millions"),
            "target_fund_size_max_usd_millions": structured.get("target_fund_size_max_usd_millions"),
            "extraction_source_sha1": h,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=[
        "cik", "firm_name", "strategies", "sectors", "geographies",
        "target_fund_size_min_usd_millions", "target_fund_size_max_usd_millions",
        "extraction_source_sha1",
    ])
    df.to_csv(out_dir / "brochure_strategies.csv", index=False)

    manifest = {
        "source": "brochure_strategies",
        "run_at": datetime.now(timezone.utc).isoformat(),
        "row_count": int(len(df)),
        "coverage_pct": round(100.0 * len(df) / max(total, 1), 2),
        "filter_population_size": int(total),
        "errors": int(total - len(df)),
        "wall_clock_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "brochure_strategies_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    return manifest


if __name__ == "__main__":
    sys.exit(0)  # CLI added in a later task
