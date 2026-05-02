"""New York City Teachers' Retirement System (NYC TRS) private equity scraper.

Fetches the monthly Performance Review PDF from the NYC Comptroller's office
(comptroller.nyc.gov) which includes a Private Equity Fund Supplemental Details
section with fund-level PE data: vintage year, committed capital, contributions,
distributions, NAV, net IRR, and TVPI multiple.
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

_LP_NAME = "NYC TRS"


def _parse_currency(raw: str) -> float:
    """'$250,000,000' → 250_000_000.0."""
    if raw is None:
        return float("nan")
    s = re.sub(r"[\$,\s]", "", str(raw))
    if not s or s.upper() in {"N/A", "N/M", "-", ""}:
        return float("nan")
    try:
        return float(s)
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
    """Parse NYC TRS monthly performance review PE supplemental table.

    Expected columns: Fund Name | Vintage Year | Commitment | Contributions |
    Distributions | NAV | Net IRR | TVPI
    """
    rows: list[dict[str, Any]] = []
    for r in table[1:]:  # skip header
        if len(r) < 3:
            continue
        name = (r[0] or "").strip()
        if not name or re.match(r"^(total|subtotal|private equity|portfolio)", name, re.I):
            continue
        try:
            vintage = int(str(r[1]).strip())
        except (ValueError, TypeError):
            continue
        committed = _parse_currency(r[2]) if len(r) > 2 else float("nan")
        cash_in = _parse_currency(r[3]) if len(r) > 3 else float("nan")
        cash_out = _parse_currency(r[4]) if len(r) > 4 else float("nan")
        nav = _parse_currency(r[5]) if len(r) > 5 else float("nan")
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


def parse_nyc_trs_pdf(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Parse NYC TRS monthly performance review PDF for PE fund-level data."""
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
        print(f"[nyc_trs] pdfplumber failed: {e}", file=sys.stderr)
        return []

    rows: list[dict[str, Any]] = []
    for tbl in all_tables:
        if not tbl or len(tbl[0]) < 3:
            continue
        header_joined = " ".join((c or "").lower() for c in tbl[0])
        if "vintage" not in header_joined:
            continue
        if "fund" not in header_joined and "partnership" not in header_joined:
            continue
        rows.extend(_extract_rows_from_table(tbl))
    return rows


class NYCTRSScraper(Scraper):
    name = "nyc_trs"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/nyc_trs")

    def scrape(self) -> pd.DataFrame:
        cfg = yaml.safe_load(_CONFIG_PATH.read_text())["pensions"]["nyc_trs"]
        if self._RAW_SUBDIR.is_dir():
            for pdf in sorted(self._RAW_SUBDIR.glob("*.pdf")):
                try:
                    rows = parse_nyc_trs_pdf(pdf.read_bytes())
                    if rows:
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(f"[nyc_trs] local parse failed for {pdf.name}: {e}", file=sys.stderr)
        try:
            r = get(cfg["url"])
            rows = parse_nyc_trs_pdf(r.content)
            if rows:
                return pd.DataFrame(rows, columns=_COLUMNS)
        except Exception as e:
            print(f"[nyc_trs] HTTP fetch failed: {e}", file=sys.stderr)
        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="NYC_TRS_Monthly_PE_Performance_PDF",
            expected_min_rows=0,
            expected_max_rows=500,
        )
