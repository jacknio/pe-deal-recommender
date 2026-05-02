"""CPPIB (CPP Investments) private equity scraper.

CPP Investments publishes an annual report at:
  https://www.cppinvestments.com/wp-content/uploads/2024/07/CPP-Investments-F2024-Annual-Report.pdf

The annual report contains high-level PE asset-class performance (returns,
total AUM) but does NOT publish a fund-by-fund schedule of partnership
investments with vintage years, commitment amounts, or IRR.  CPP Investments
is a federally-regulated fund under the CPPIB Act; Canadian law does not
require fund-level LP commitment disclosure.

Consequently this scraper returns an empty DataFrame.  If CPP Investments
ever releases a supplemental holdings schedule (as some US plans do under
FOIA), drop the PDF into backend/data/_raw/cppib/ and extend
parse_cppib_pdf() to extract the table.

Currency note: CPP Investments reports in CAD.  Any future fund-level data
extracted would need conversion; CAD → USD ≈ 0.75 (document rate used here).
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

_CONFIG_PATH = Path("configs/pension_urls.yaml")

_COLUMNS = [
    "fund_name", "vintage_year", "capital_committed",
    "cash_in", "cash_out", "cash_out_plus_remaining_value",
    "net_irr", "investment_multiple", "lp_name",
]

_LP_NAME = "CPPIB"
_CAD_TO_USD = 0.75  # approximate; document in any future parsed rows


def _parse_currency_cad_millions(raw: str) -> float:
    """'$150.0' or '150.0' in CAD millions → USD float."""
    if raw is None:
        return float("nan")
    s = re.sub(r"[\$,\sCcAaDd]", "", str(raw))  # strip $, commas, 'CAD'
    if not s or s.upper() in {"N/A", "N/M", "-"}:
        return float("nan")
    try:
        return float(s) * 1_000_000.0 * _CAD_TO_USD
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
    """Parse a CPPIB PE fund table (skip header, skip totals).

    CPPIB does not currently publish such a table publicly, so this function
    is a forward-compatible placeholder.  Column order assumed:
    [Fund Name, Vintage, Committed (CAD $M), Called, Distributed, NAV, IRR, Multiple]
    """
    rows: list[dict[str, Any]] = []
    for r in table[1:]:  # skip header
        if len(r) < 8:
            continue
        name = (r[0] or "").strip()
        if not name or re.match(r"^(total|subtotal|portfolio)", name, re.I):
            continue
        try:
            vintage = int(str(r[1]).strip())
        except (ValueError, TypeError):
            continue
        rows.append({
            "fund_name": name[:200],
            "vintage_year": vintage,
            "capital_committed": _parse_currency_cad_millions(r[2]),
            "cash_in": _parse_currency_cad_millions(r[3]),
            "cash_out": _parse_currency_cad_millions(r[4]),
            "cash_out_plus_remaining_value": _parse_currency_cad_millions(r[5]),
            "net_irr": _parse_irr(r[6]),
            "investment_multiple": _parse_multiple(r[7]),
            "lp_name": _LP_NAME,
        })
    return rows


def parse_cppib_pdf(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Attempt to extract fund-level PE rows from a CPPIB annual report PDF."""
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
        print(f"[cppib] pdfplumber failed: {e}", file=sys.stderr)
        return []

    rows: list[dict[str, Any]] = []
    for tbl in all_tables:
        if not tbl or len(tbl[0]) < 8:
            continue
        header_joined = " ".join((c or "").lower() for c in tbl[0])
        if "fund" not in header_joined or "vintage" not in header_joined:
            continue
        rows.extend(_extract_rows_from_table(tbl))
    return rows


class CPPIBScraper(Scraper):
    """CPPIB scraper — returns empty DataFrame (asset-class-level disclosure only).

    CPPIB does not publicly disclose individual PE fund commitments.
    This scraper is a forward-compatible stub; place a fund-level PDF in
    backend/data/_raw/cppib/ to activate parsing.
    """

    name = "cppib"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/cppib")

    def scrape(self) -> pd.DataFrame:
        # Attempt local raw PDFs first (forward-compatible)
        if self._RAW_SUBDIR.is_dir():
            for pdf in sorted(self._RAW_SUBDIR.glob("*.pdf")):
                try:
                    rows = parse_cppib_pdf(pdf.read_bytes())
                    if rows:
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(f"[cppib] local parse failed for {pdf.name}: {e}", file=sys.stderr)

        # CPPIB annual report is publicly available but contains no fund-level table
        print(
            "[cppib] No fund-level PE disclosure found; CPPIB reports at asset-class "
            "level only. Returning empty DataFrame.",
            file=sys.stderr,
        )
        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="CPPIB_annual_report_PDF",
            expected_min_rows=0,
            expected_max_rows=500,
        )
