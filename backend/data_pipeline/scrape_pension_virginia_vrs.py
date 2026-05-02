"""Virginia Retirement System (VRS) private equity scraper.

Fetches the VRS Annual Report PDF from varetire.org which includes
the private equity partnership list with vintage year, committed capital,
and performance metrics.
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

_LP_NAME = "Virginia VRS"


def _parse_currency_millions(raw: str) -> float:
    """Interprets raw as $M → raw USD. '250.0' → 250_000_000.0."""
    if raw is None:
        return float("nan")
    s = re.sub(r"[\$,\s]", "", str(raw))
    if not s or s.upper() in {"N/A", "N/M", "-", ""}:
        return float("nan")
    try:
        return float(s) * 1_000_000.0
    except ValueError:
        return float("nan")


def _parse_irr(raw: str) -> float:
    if raw is None:
        return float("nan")
    s = str(raw).strip()
    if s.upper() in {"N/A", "N/M", "-", ""}:
        return float("nan")
    m = re.match(r"^-?[\d.]+", s.replace(",", ""))
    if not m:
        return float("nan")
    try:
        return float(m.group(0)) / 100.0
    except ValueError:
        return float("nan")


def _parse_multiple(raw: str) -> float:
    if raw is None:
        return float("nan")
    s = str(raw).strip().lower().rstrip("x")
    if s in {"n/a", "n/m", "-", ""}:
        return float("nan")
    m = re.match(r"^-?[\d.]+", s)
    if not m:
        return float("nan")
    try:
        return float(m.group(0))
    except ValueError:
        return float("nan")


def _extract_rows_from_table(table: list[list[str]]) -> list[dict[str, Any]]:
    """Parse VRS PE partnership table rows.

    Expected columns: Fund Name | Vintage Year | Committed ($M) |
    Contributions ($M) | Distributions ($M) | NAV ($M) | Net IRR | Multiple
    """
    rows: list[dict[str, Any]] = []
    for r in table[1:]:  # skip header
        if len(r) < 3:
            continue
        name = (r[0] or "").strip()
        if not name or re.match(r"^(total|subtotal|portfolio|private equity)", name, re.I):
            continue
        try:
            vintage = int(str(r[1]).strip())
        except (ValueError, TypeError):
            continue
        committed = _parse_currency_millions(r[2]) if len(r) > 2 else float("nan")
        cash_in = _parse_currency_millions(r[3]) if len(r) > 3 else float("nan")
        cash_out = _parse_currency_millions(r[4]) if len(r) > 4 else float("nan")
        nav = _parse_currency_millions(r[5]) if len(r) > 5 else float("nan")
        cash_out_plus_rv = (
            cash_out + nav
            if not (pd.isna(cash_out) or pd.isna(nav))
            else float("nan")
        )
        net_irr = _parse_irr(r[6]) if len(r) > 6 else float("nan")
        multiple = _parse_multiple(r[7]) if len(r) > 7 else float("nan")
        rows.append({
            "fund_name": name[:200],
            "vintage_year": vintage,
            "capital_committed": committed,
            "cash_in": cash_in,
            "cash_out": cash_out,
            "cash_out_plus_remaining_value": cash_out_plus_rv,
            "net_irr": net_irr,
            "investment_multiple": multiple,
            "lp_name": _LP_NAME,
        })
    return rows


def parse_virginia_vrs_pdf(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Parse VRS Annual Report PDF for PE fund-level data."""
    try:
        import pdfplumber
    except ImportError:
        return []
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            all_tables: list[list[list[str]]] = []
            for page in pdf.pages:
                try:
                    all_tables.extend(page.extract_tables() or [])
                except Exception:
                    continue
    except Exception as e:
        print(f"[virginia_vrs] pdfplumber failed: {e}", file=sys.stderr)
        return []

    rows: list[dict[str, Any]] = []
    for tbl in all_tables:
        if not tbl or len(tbl[0]) < 3:
            continue
        header_joined = " ".join((c or "").lower() for c in tbl[0])
        if "vintage" not in header_joined:
            continue
        if "fund" not in header_joined and "partnership" not in header_joined and "investment" not in header_joined:
            continue
        rows.extend(_extract_rows_from_table(tbl))
    return rows


class VirginiaVRSScraper(Scraper):
    name = "virginia_vrs"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/virginia_vrs")

    def scrape(self) -> pd.DataFrame:
        cfg = yaml.safe_load(_CONFIG_PATH.read_text())["pensions"]["virginia_vrs"]
        if self._RAW_SUBDIR.is_dir():
            for pdf in sorted(self._RAW_SUBDIR.glob("*.pdf")):
                try:
                    rows = parse_virginia_vrs_pdf(pdf.read_bytes())
                    if rows:
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(f"[virginia_vrs] local parse failed for {pdf.name}: {e}", file=sys.stderr)
        try:
            r = get(cfg["url"])
            rows = parse_virginia_vrs_pdf(r.content)
            if rows:
                return pd.DataFrame(rows, columns=_COLUMNS)
        except Exception as e:
            print(f"[virginia_vrs] HTTP fetch failed: {e}", file=sys.stderr)
        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="Virginia_VRS_Annual_Report_PDF",
            expected_min_rows=0,
            expected_max_rows=500,
        )
