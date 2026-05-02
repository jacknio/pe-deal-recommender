"""NYSCRF monthly transaction report scraper (PDF).

NY Office of State Comptroller publishes monthly PDFs at
https://www.osc.ny.gov/files/common-retirement-fund/pdf/{month}-{year}.pdf.

Each PDF narrates new/increased commitments for that month, typically listing
PE fund names in table form under a "Private Equity" header. Parses last
24 months, drops missing months silently (404s are expected for future /
holiday months).

Uses pdfplumber for table extraction with a regex fallback on raw text
when table detection fails.
"""
from __future__ import annotations

import io
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from backend.data_pipeline.base import Scraper, ScrapeContract
from backend.data_pipeline.http import get


_CONFIG_PATH = Path("configs/pension_urls.yaml")

_MONTHS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]

# Regex for "$100 million", "$1.5 billion", "$100,000,000" money strings
_MONEY_RE = re.compile(
    r"\$\s*([\d,]+(?:\.\d+)?)\s*(million|billion|thousand)?",
    re.IGNORECASE,
)

# Keyword hints for PE section headers within the PDF
_PE_SECTION_RE = re.compile(
    r"private\s+equity|alternative\s+investments?",
    re.IGNORECASE,
)

# Column schema — shared with all pension scrapers
_COLUMNS = [
    "fund_name", "vintage_year", "capital_committed",
    "cash_in", "cash_out", "cash_out_plus_remaining_value",
    "net_irr", "investment_multiple", "lp_name",
]


def _load_pension_config(key: str) -> dict[str, Any]:
    config = yaml.safe_load(_CONFIG_PATH.read_text())
    return config["pensions"][key]


def _clean_fund_name(raw: str) -> str:
    """Strip NYSCRF-specific narrative patterns from scraped fund names.

    - Remove everything after en-dash (U+2013), em-dash (U+2014), or " - "
      followed by a capital letter (manager attribution tail).
    - Remove leading "NYSCRF " prefix when the remaining name contains a real
      fund keyword (Fund, L.P., LLC, Partners, Capital).  If no such keyword
      exists the prefix is kept to avoid erasing signal.
    - Trim trailing whitespace, commas, periods, semicolons, colons.
    - Normalize internal whitespace runs to a single space.
    """
    if not isinstance(raw, str):
        return raw
    # Strip manager attribution after en/em dash or " - " before a capital letter
    s = re.split(r"\s*[–—\u2013\u2014]\s*|\s+-\s+(?=[A-Z])", raw, maxsplit=1)[0]
    # Strip leading "NYSCRF " when a fund/LP/LLC suffix exists
    if re.search(r"\b(Fund|L\.?P\.?|LLC|Partners|Capital)\b", s):
        s = re.sub(r"^NYSCRF\s+", "", s)
    # Normalize whitespace; strip trailing punctuation
    s = re.sub(r"\s+", " ", s).strip().rstrip(",.;:")
    return s


def _parse_money(raw: str) -> float:
    """Parse "$100 million" / "$100,000,000" into raw USD. NaN on failure."""
    if raw is None:
        return float("nan")
    m = _MONEY_RE.search(raw)
    if not m:
        return float("nan")
    try:
        amount = float(m.group(1).replace(",", ""))
    except ValueError:
        return float("nan")
    unit = (m.group(2) or "").lower()
    if unit == "thousand":
        return amount * 1_000
    if unit == "million":
        return amount * 1_000_000
    if unit == "billion":
        return amount * 1_000_000_000
    return amount


def _last_n_months(n: int, today: date | None = None) -> list[tuple[str, int]]:
    """Return list of (month_name, year) pairs for the last n calendar months."""
    if today is None:
        today = date.today()
    out: list[tuple[str, int]] = []
    year = today.year
    month_idx = today.month - 1  # 0-indexed
    for _ in range(n):
        out.append((_MONTHS[month_idx], year))
        month_idx -= 1
        if month_idx < 0:
            month_idx = 11
            year -= 1
    return out


def _extract_pe_rows_from_text(text: str, year: int) -> list[dict[str, Any]]:
    """Fallback parser — regex over raw text, scoped to a PE section.

    Splits on line breaks, marks line ranges following a PE-section header,
    and extracts (fund name, $ amount) pairs.
    """
    if not text:
        return []
    lines = text.splitlines()
    rows: list[dict[str, Any]] = []
    in_pe = False
    # Allow PE section to span many lines; reset on empty line blocks
    blank_streak = 0
    for ln in lines:
        if _PE_SECTION_RE.search(ln):
            in_pe = True
            blank_streak = 0
            continue
        if not ln.strip():
            blank_streak += 1
            if blank_streak > 4:
                in_pe = False
            continue
        blank_streak = 0
        if not in_pe:
            continue
        m = _MONEY_RE.search(ln)
        if not m:
            continue
        # Fund name = text left of $ sign, stripped
        dollar_idx = ln.find("$")
        if dollar_idx <= 0:
            continue
        fund_name = ln[:dollar_idx].strip(" -\t.:,")
        if len(fund_name) < 3:
            continue
        # Skip obvious non-fund lines (totals, subtotals)
        if re.search(r"^(total|subtotal|portfolio)", fund_name, re.IGNORECASE):
            continue
        amount = _parse_money(m.group(0))
        if not amount or amount < 1_000_000:  # skip de-minimis or parse misses
            continue
        rows.append({
            "fund_name": _clean_fund_name(fund_name[:200]),
            "vintage_year": year,
            "capital_committed": amount,
            "cash_in": float("nan"),
            "cash_out": float("nan"),
            "cash_out_plus_remaining_value": float("nan"),
            "net_irr": float("nan"),
            "investment_multiple": float("nan"),
            "lp_name": "NYSCRF",
        })
    return rows


def _extract_pe_rows_from_tables(tables: list[list[list[str]]], year: int) -> list[dict[str, Any]]:
    """Best-effort table parser.

    pdfplumber returns a list of tables, each a list of rows, each a list of
    cell strings. A table "looks PE-ish" if it has >= 2 columns and at least
    one row has a money-like cell.
    """
    rows: list[dict[str, Any]] = []
    for tbl in tables or []:
        if not tbl or len(tbl[0]) < 2:
            continue
        for r in tbl:
            if not r:
                continue
            texts = [(c or "").strip() for c in r]
            # Find the fund name cell (first non-numeric, >3 chars) and money cell
            fund_cell = None
            money_val = float("nan")
            for t in texts:
                if t and not _MONEY_RE.search(t) and fund_cell is None and len(t) >= 3:
                    # skip pure numbers / dates
                    if not re.match(r"^[\d\s\-/.]+$", t):
                        fund_cell = t
                elif _MONEY_RE.search(t):
                    money_val = _parse_money(t)
            if fund_cell is None or not money_val or pd.isna(money_val):
                continue
            if money_val < 1_000_000:
                continue
            if re.search(r"^(total|subtotal|portfolio)", fund_cell, re.IGNORECASE):
                continue
            rows.append({
                "fund_name": _clean_fund_name(fund_cell[:200]),
                "vintage_year": year,
                "capital_committed": money_val,
                "cash_in": float("nan"),
                "cash_out": float("nan"),
                "cash_out_plus_remaining_value": float("nan"),
                "net_irr": float("nan"),
                "investment_multiple": float("nan"),
                "lp_name": "NYSCRF",
            })
    return rows


def parse_nyscrf_pdf(pdf_bytes: bytes, year: int) -> list[dict[str, Any]]:
    """Parse a single NYSCRF monthly PDF. Returns list of PE commitment rows."""
    try:
        import pdfplumber
    except ImportError:
        return []
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            tables: list[list[list[str]]] = []
            text_parts: list[str] = []
            for page in pdf.pages:
                try:
                    t = page.extract_tables() or []
                    tables.extend(t)
                except Exception:
                    pass
                try:
                    txt = page.extract_text() or ""
                    text_parts.append(txt)
                except Exception:
                    pass
            full_text = "\n".join(text_parts)
    except Exception as e:
        print(f"[nyscrf] pdfplumber failed: {e}", file=sys.stderr)
        return []

    rows = _extract_pe_rows_from_tables(tables, year)
    if not rows:
        rows = _extract_pe_rows_from_text(full_text, year)
    return rows


_MONTH_MAP = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}


def _parse_year_from_nyscrf_filename(fname: str) -> int | None:
    """Extract year from nyscrf_<month>_<year>.pdf filename."""
    m = re.search(r"nyscrf_\w+_(\d{4})\.pdf", fname, re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            pass
    return None


def _scrape_local_nyscrf(raw_dir: Path) -> list[dict[str, Any]]:
    """Read all nyscrf_*.pdf files from raw_dir and parse PE rows."""
    all_rows: list[dict[str, Any]] = []
    # Only match NYSCRF files (not any misplaced WSIB files that might share the dir)
    pdfs = sorted(raw_dir.glob("nyscrf_*.pdf"))
    if not pdfs:
        return []
    print(f"[nyscrf] found {len(pdfs)} local PDF(s) in {raw_dir}", file=sys.stderr)
    for pdf_path in pdfs:
        year = _parse_year_from_nyscrf_filename(pdf_path.name)
        if year is None:
            print(f"[nyscrf] could not parse year from {pdf_path.name}, skipping", file=sys.stderr)
            continue
        try:
            pdf_bytes = pdf_path.read_bytes()
            rows = parse_nyscrf_pdf(pdf_bytes, year)
            if rows:
                print(f"[nyscrf] {pdf_path.name}: {len(rows)} PE row(s)", file=sys.stderr)
            all_rows.extend(rows)
        except Exception as e:
            print(f"[scrape warn] NYSCRF: failed to parse {pdf_path.name}: {e}", file=sys.stderr)
    return all_rows


class NYSCRFScraper(Scraper):
    name = "nyscrf"

    # Relative path from the repo root (where build_dataset.py runs) to the raw PDF dir
    _RAW_SUBDIR = Path("backend/data/_raw/nyscrf")

    def __init__(self, output_dir: Path, config_key: str = "nyscrf", months_back: int = 24):
        super().__init__(output_dir)
        cfg = _load_pension_config(config_key)
        self.url_template = cfg.get("url_template") or cfg["url"]
        self.lp_name = cfg["lp_name"]
        self.months_back = months_back

    def scrape(self) -> pd.DataFrame:
        all_rows: list[dict[str, Any]] = []

        # ── Local PDF path (primary) ───────────────────────────────────────────
        try:
            raw_dir = self._RAW_SUBDIR
            if raw_dir.is_dir() and any(raw_dir.glob("nyscrf_*.pdf")):
                all_rows = _scrape_local_nyscrf(raw_dir)
                if all_rows:
                    df = pd.DataFrame(all_rows, columns=_COLUMNS)
                    df = df.drop_duplicates(
                        subset=["fund_name", "vintage_year", "capital_committed"]
                    ).reset_index(drop=True)
                    return df
                # Local dir exists but yielded nothing — fall through to HTTP
                print("[nyscrf] local PDFs parsed 0 rows — trying HTTP", file=sys.stderr)
        except Exception as e:
            print(f"[scrape warn] NYSCRF: local PDF scan failed: {e}", file=sys.stderr)

        # ── HTTP fallback (original logic) ─────────────────────────────────────
        for month_name, year in _last_n_months(self.months_back):
            url = self.url_template.format(month=month_name, year=year)
            try:
                r = get(url, referer="https://www.osc.ny.gov/common-retirement-fund")
            except Exception as e:
                msg = str(e)
                if "404" not in msg:
                    print(f"[nyscrf] {url} fetch failed: {e}", file=sys.stderr)
                continue
            try:
                rows = parse_nyscrf_pdf(r.content, year)
                all_rows.extend(rows)
            except Exception as e:
                print(f"[nyscrf] parse failed for {url}: {e}", file=sys.stderr)
                continue

        if not all_rows:
            return pd.DataFrame(columns=_COLUMNS)
        df = pd.DataFrame(all_rows, columns=_COLUMNS)
        df = df.drop_duplicates(subset=["fund_name", "vintage_year", "capital_committed"]).reset_index(drop=True)
        return df

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="NYSCRF_monthly_PDFs",
            expected_min_rows=0,   # 0 so empty is still valid; local PDFs should populate
            expected_max_rows=500,
        )
