"""CDPQ (Caisse de dépôt et placement du Québec) private equity scraper.

CDPQ publishes English annual reports at:
  https://www.lacaisse.com/en/performance/annual-reports/2024
  PDF: https://www.lacaisse.com/sites/default/files/medias/pdf/en/ra/2024_cdpq_annual_report.pdf

The 2024 Annual Report (English) shows PE portfolio strategy narratives:
  - PE assets ~CAD $77B
  - 2024 return 17.2% (vs. benchmark 20.8%)
  - Strategy: institutionalizing international partnerships

The report does NOT contain a fund-by-fund schedule of LP partnership
commitments with vintage years, commitment amounts, or IRR.  CDPQ's financial
statements show fair values by asset class without individual fund names.

CDPQ reports primarily in French; the English edition has been confirmed
publicly accessible.  Fund-level commitment data is not published under either
language edition.

Canadian law does not require fund-level LP commitment disclosure.

This scraper returns an empty DataFrame.  Place a fund-level PDF in
backend/data/_raw/cdpq/ to activate parsing.

Currency: CDPQ reports in CAD.  CAD → USD ≈ 0.75 (documented here).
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

_LP_NAME = "CDPQ"
_CAD_TO_USD = 0.75


def _parse_currency_cad_millions(raw: str) -> float:
    if raw is None:
        return float("nan")
    s = re.sub(r"[\$,\s]", "", str(raw))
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
    """Parse a CDPQ PE fund table (forward-compatible placeholder).

    Column order assumed:
    [Fund Name, Vintage, Committed (CAD $M), Called, Distributed, NAV, IRR, Multiple]

    CDPQ annual reports may use French column headers:
    [Nom du fonds, Millésime, Engagement, Appels, Distributions, VNI, TRI, Multiple]
    The heuristic in parse_cdpq_pdf() checks for both 'fund'/'vintage' (EN)
    and 'fonds'/'mill' (FR) to handle both editions.
    """
    rows: list[dict[str, Any]] = []
    for r in table[1:]:
        if len(r) < 8:
            continue
        name = (r[0] or "").strip()
        if not name or re.match(r"^(total|sous-total|sous total|subtotal|portfolio)", name, re.I):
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


def parse_cdpq_pdf(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Attempt to extract fund-level PE rows from a CDPQ annual report (EN or FR)."""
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
        print(f"[cdpq] pdfplumber failed: {e}", file=sys.stderr)
        return []

    rows: list[dict[str, Any]] = []
    for tbl in all_tables:
        if not tbl or len(tbl[0]) < 8:
            continue
        header_joined = " ".join((c or "").lower() for c in tbl[0])
        # Accept English ("fund"/"vintage") or French ("fonds"/"mill") headers
        has_fund = "fund" in header_joined or "fonds" in header_joined
        has_vintage = "vintage" in header_joined or "mill" in header_joined
        if not has_fund or not has_vintage:
            continue
        rows.extend(_extract_rows_from_table(tbl))
    return rows


class CDPQScraper(Scraper):
    """CDPQ scraper — returns empty DataFrame (asset-class-level disclosure only).

    CDPQ (English annual report confirmed accessible) does not publish a
    fund-by-fund LP partnership schedule.  This scraper is a forward-compatible
    stub; place a fund-level PDF in backend/data/_raw/cdpq/ to activate parsing.
    """

    name = "cdpq"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/cdpq")

    def scrape(self) -> pd.DataFrame:
        if self._RAW_SUBDIR.is_dir():
            for pdf in sorted(self._RAW_SUBDIR.glob("*.pdf")):
                try:
                    rows = parse_cdpq_pdf(pdf.read_bytes())
                    if rows:
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(f"[cdpq] local parse failed for {pdf.name}: {e}", file=sys.stderr)

        print(
            "[cdpq] No fund-level PE disclosure found; CDPQ reports at asset-class "
            "level only (confirmed for English 2024 Annual Report). "
            "Returning empty DataFrame.",
            file=sys.stderr,
        )
        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="CDPQ_annual_report_PDF",
            expected_min_rows=0,
            expected_max_rows=500,
        )
