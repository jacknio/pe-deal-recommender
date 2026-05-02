"""Border to Coast Pensions Partnership private equity scraper.

Source: Annual Report and Accounts PDF published at
  https://www.bordertocoast.org.uk/publications/

The most recent available report (2023-2024) is at:
  https://www.bordertocoast.org.uk/wp-content/uploads/2024/07/Border-to-Coast-Annual-Report-and-Accounts-2023-2024.pdf

Border to Coast's annual reports contain an investment schedule listing private
equity fund commitments at the individual fund level. The report typically
includes commitment size per fund (in GBP), fund name, and series/vintage.
IRR and investment multiples are NOT published on a per-fund basis — only
aggregate portfolio returns are disclosed. net_irr and investment_multiple
are therefore NaN (data_quality tier: partial).

Currency: GBP. Converted to USD at GBP→USD = 1.27 (Q1 2026 per team
guidance). Raw GBP stored in `cash_in` for auditability.

URL convention: Border to Coast typically publishes at
  https://www.bordertocoast.org.uk/wp-content/uploads/{YYYY}/{MM}/Border-to-Coast-Annual-Report-and-Accounts-{YYYY-1}-{YYYY}.pdf
The scraper tries the latest known URL and falls back to the previous year.
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from backend.data_pipeline.base import Scraper, ScrapeContract
from backend.data_pipeline.http import get

_CONFIG_PATH = Path("configs/pension_urls.yaml")

_COLUMNS = [
    "fund_name", "vintage_year", "capital_committed",
    "cash_in", "cash_out", "cash_out_plus_remaining_value",
    "net_irr", "investment_multiple", "lp_name",
]

_LP_NAME = "Border to Coast"

# GBP → USD conversion rate (Q1 2026)
_GBP_TO_USD = 1.27

# Series → approximate vintage year mapping for Border to Coast
# Series 1 closed ~2019, Series 2 closed ~2021, Series 3 ~2023
_SERIES_VINTAGE: dict[str, int] = {
    "1": 2019, "1a": 2019, "1b": 2019,
    "2": 2021, "2a": 2021, "2b": 2021,
    "3": 2023, "3a": 2023, "3b": 2023,
    "4": 2025,
}


def _parse_gbp(raw: Any) -> float:
    """Parse GBP monetary value — handles £nnn,nnn,nnn or nnn.nn (in millions)."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return float("nan")
    s = re.sub(r"[£,\s]", "", str(raw))
    if not s or s.upper() in {"N/A", "N/M", "-", ""}:
        return float("nan")
    try:
        val = float(s)
        # If value < 10,000 assume millions notation
        if val < 10_000:
            return val * 1_000_000.0
        return val
    except ValueError:
        return float("nan")


def _parse_irr(raw: Any) -> float:
    if raw is None:
        return float("nan")
    s = str(raw).strip()
    if s.upper() in {"N/A", "N/M", "-", ""}:
        return float("nan")
    m = re.match(r"^-?[\d.]+", s.replace(",", ""))
    if not m:
        return float("nan")
    val = float(m.group(0))
    # If value > 1, assume percent notation → convert to decimal
    return val / 100.0 if abs(val) > 1 else val


def _parse_multiple(raw: Any) -> float:
    if raw is None:
        return float("nan")
    s = str(raw).strip().lower().rstrip("x")
    if s in {"n/a", "n/m", "-", ""}:
        return float("nan")
    m = re.match(r"^-?[\d.]+", s)
    return float(m.group(0)) if m else float("nan")


def _infer_vintage_from_name(name: str) -> int:
    """Try to extract a 4-digit year from the fund name itself."""
    m = re.search(r"\b(20\d{2})\b", name)
    if m:
        return int(m.group(1))
    # Try roman/arabic series number
    m2 = re.search(r"\b([IVX]+|\d+)\s*(?:series|vintage|fund)?\s*$", name, re.I)
    return 0


def _extract_rows_from_table(table: list[list[str]], lp_name: str = _LP_NAME) -> list[dict[str, Any]]:
    """Parse a Border to Coast PDF table (8+ columns).

    Expected column order (approximate):
      0: Fund Name
      1: Series / Vintage / Commitment Year
      2: Committed (£m or absolute GBP)
      3: Called / Drawn
      4: Distributed / Returned
      5: NAV / Remaining Value
      6: IRR (optional)
      7: Multiple / TVPI (optional)
    """
    if not table or len(table) < 2:
        return []

    rows: list[dict[str, Any]] = []
    header = [str(c or "").lower() for c in table[0]]

    # Detect column indices dynamically
    def _find_col(*keywords: str) -> int:
        for i, h in enumerate(header):
            if any(kw in h for kw in keywords):
                return i
        return -1

    name_idx = _find_col("fund", "name", "investment", "partnership")
    commit_idx = _find_col("commit", "amount", "size", "gbp")
    called_idx = _find_col("called", "drawn", "paid", "contributed")
    distrib_idx = _find_col("distribut", "return", "proceed")
    nav_idx = _find_col("nav", "value", "remaining")
    irr_idx = _find_col("irr", "return")
    mult_idx = _find_col("multiple", "tvpi", "moic", "dpi")
    vintage_idx = _find_col("vintage", "year", "series", "cycle")

    if name_idx == -1:
        # Fallback: assume column 0 is name
        name_idx = 0

    # If commit_idx not found, take column 2 as default
    if commit_idx == -1 and len(header) > 2:
        commit_idx = 2

    for row in table[1:]:
        if len(row) <= name_idx:
            continue
        name = (str(row[name_idx] or "")).strip()
        if not name or re.match(r"^(total|subtotal|grand|portfolio|fund\s+name)", name, re.I):
            continue

        # Vintage year
        vintage = 0
        if vintage_idx >= 0 and vintage_idx < len(row):
            raw_v = str(row[vintage_idx] or "").strip()
            # Check series mapping
            mapped = _SERIES_VINTAGE.get(raw_v.lower().replace("series", "").strip())
            if mapped:
                vintage = mapped
            else:
                m = re.search(r"\b(20\d{2})\b", raw_v)
                if m:
                    vintage = int(m.group(1))
        if vintage == 0:
            vintage = _infer_vintage_from_name(name)

        # Committed GBP
        committed_gbp_raw = row[commit_idx] if commit_idx >= 0 and commit_idx < len(row) else None
        committed_gbp = _parse_gbp(committed_gbp_raw)
        committed_usd = committed_gbp * _GBP_TO_USD if not pd.isna(committed_gbp) else float("nan")

        # Called (cash_in)
        cash_in_gbp_raw = row[called_idx] if called_idx >= 0 and called_idx < len(row) else None
        cash_in_gbp = _parse_gbp(cash_in_gbp_raw)

        # Distributed (cash_out)
        cash_out_gbp_raw = row[distrib_idx] if distrib_idx >= 0 and distrib_idx < len(row) else None
        cash_out_gbp = _parse_gbp(cash_out_gbp_raw)

        # NAV (remaining value)
        nav_gbp_raw = row[nav_idx] if nav_idx >= 0 and nav_idx < len(row) else None
        nav_gbp = _parse_gbp(nav_gbp_raw)

        # IRR
        irr_raw = row[irr_idx] if irr_idx >= 0 and irr_idx < len(row) else None
        net_irr = _parse_irr(irr_raw)

        # Multiple
        mult_raw = row[mult_idx] if mult_idx >= 0 and mult_idx < len(row) else None
        investment_multiple = _parse_multiple(mult_raw)

        # cash_out_plus_remaining_value = distributed + NAV
        if not (pd.isna(cash_out_gbp) and pd.isna(nav_gbp)):
            cofr = (0.0 if pd.isna(cash_out_gbp) else cash_out_gbp) + \
                   (0.0 if pd.isna(nav_gbp) else nav_gbp)
            cofr_usd = cofr * _GBP_TO_USD
        else:
            cofr_usd = float("nan")

        rows.append({
            "fund_name": name[:200],
            "vintage_year": vintage,
            "capital_committed": committed_usd,
            "cash_in": cash_in_gbp,           # raw GBP for auditability
            "cash_out": cash_out_gbp * _GBP_TO_USD if not pd.isna(cash_out_gbp) else float("nan"),
            "cash_out_plus_remaining_value": cofr_usd,
            "net_irr": net_irr,
            "investment_multiple": investment_multiple,
            "lp_name": lp_name,
        })
    return rows


def parse_border_to_coast_pdf(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Parse Border to Coast annual report PDF for PE fund-level data."""
    try:
        import pdfplumber
    except ImportError:
        print("[border_to_coast] pdfplumber not installed", file=sys.stderr)
        return []

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            all_tables: list[list[list[str]]] = []
            for page in pdf.pages:
                try:
                    tbls = page.extract_tables() or []
                    all_tables.extend(tbls)
                except Exception:
                    continue
    except Exception as e:
        print(f"[border_to_coast] pdfplumber open failed: {e}", file=sys.stderr)
        return []

    rows: list[dict[str, Any]] = []
    for tbl in all_tables:
        if not tbl or len(tbl) < 2:
            continue
        header_str = " ".join((c or "").lower() for c in (tbl[0] or []))
        # Look for PE-related tables
        if not any(kw in header_str for kw in ("fund", "commit", "invest", "private")):
            continue
        # Must have at least 3 columns
        if len(tbl[0]) < 3:
            continue
        extracted = _extract_rows_from_table(tbl)
        rows.extend(extracted)

    # Deduplicate
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for r in rows:
        k = r["fund_name"].lower()
        if k not in seen:
            seen.add(k)
            deduped.append(r)
    return deduped


def _load_config() -> dict[str, Any]:
    return yaml.safe_load(_CONFIG_PATH.read_text())["pensions"]["border_to_coast"]


class BorderToCoastScraper(Scraper):
    """Scraper for Border to Coast Pensions Partnership annual report.

    Fetches the annual report PDF and extracts PE fund-level commitment
    data. IRR and multiples are not published at the fund level; those
    fields will be NaN (data_quality tier: partial).

    Currency note: GBP amounts are converted to USD at 1.27 (Q1 2026).
    Raw GBP drawn capital is stored in the `cash_in` column.
    """

    name = "border_to_coast"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/border_to_coast")

    def scrape(self) -> pd.DataFrame:
        cfg = _load_config()
        urls = [cfg["url"]] + list(cfg.get("url_fallbacks", []))

        # 1. Local raw files first
        if self._RAW_SUBDIR.is_dir():
            for pdf_path in sorted(self._RAW_SUBDIR.glob("*.pdf"), reverse=True):
                try:
                    rows = parse_border_to_coast_pdf(pdf_path.read_bytes())
                    if rows:
                        print(f"[border_to_coast] loaded {len(rows)} rows from local {pdf_path.name}",
                              file=sys.stderr)
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(f"[border_to_coast] local parse failed for {pdf_path.name}: {e}",
                          file=sys.stderr)

        # 2. HTTP fetch — try primary then fallbacks
        for url in urls:
            if not url:
                continue
            try:
                resp = get(url)
                rows = parse_border_to_coast_pdf(resp.content)
                if rows:
                    print(f"[border_to_coast] fetched {len(rows)} rows from {url}",
                          file=sys.stderr)
                    return pd.DataFrame(rows, columns=_COLUMNS)
                print(f"[border_to_coast] no PE rows parsed from {url}", file=sys.stderr)
            except Exception as e:
                print(f"[border_to_coast] HTTP fetch failed for {url}: {e}", file=sys.stderr)

        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="Border_to_Coast_annual_report_PDF",
            expected_min_rows=0,    # tolerate empty — PDF format varies year to year
            expected_max_rows=200,  # ~10-20 PE fund commitments per year across series
        )
