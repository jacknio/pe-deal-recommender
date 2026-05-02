"""BCI (British Columbia Investment Management) private equity scraper.

BCI publishes several reports at:
  https://www.bci.ca/media/reports/

Key documents investigated:
- Private Equity Program Financial Statements (December 2024):
    https://www.bci.ca/wp-content/uploads/2024/08/PrE-Program-FS-2024_Secured.pdf
  → Password-protected ("_Secured.pdf"); not publicly parseable.
- Investment Inventory (2025):
    https://uberflip.bci.ca/i/1540085-bci-investment-inventory-2025/0?
  → Hosted via Uberflip (requires registration/login); not directly fetchable.
- Portfolio page (bci.ca/investments-performance/portfolio/private-equity/our-portfolio/)
  → Lists portfolio company names and sectors (direct investments), not fund
    partnership names, vintage years, commitments, or IRR.

BCI does NOT make a fund-level LP schedule publicly parseable without
authentication.  Canadian law does not require this disclosure.

This scraper returns an empty DataFrame.  If BCI's password-protected PE
Program Financial Statements or Investment Inventory becomes accessible,
place the file in backend/data/_raw/bci/ to activate parsing.

Currency: BCI reports in CAD.  CAD → USD ≈ 0.75 (documented here).
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from backend.data_pipeline.base import Scraper, ScrapeContract

_COLUMNS = [
    "fund_name", "vintage_year", "capital_committed",
    "cash_in", "cash_out", "cash_out_plus_remaining_value",
    "net_irr", "investment_multiple", "lp_name",
]

_LP_NAME = "BCI"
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
    """Parse a BCI PE fund table (forward-compatible placeholder).

    Column order assumed:
    [Fund Name, Vintage, Committed (CAD $M), Called, Distributed, NAV, IRR, Multiple]
    """
    rows: list[dict[str, Any]] = []
    for r in table[1:]:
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


def parse_bci_pdf(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Attempt to extract fund-level PE rows from a BCI PE financial statement."""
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
        print(f"[bci] pdfplumber failed: {e}", file=sys.stderr)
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


class BCIScraper(Scraper):
    """BCI scraper — returns empty DataFrame (password-protected or login-gated disclosure).

    BCI's PE Program Financial Statements are password-protected; the Investment
    Inventory requires login via Uberflip.  This is a forward-compatible stub.
    Place an unprotected fund-level PDF in backend/data/_raw/bci/ to activate.
    """

    name = "bci"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/bci")

    def scrape(self) -> pd.DataFrame:
        if self._RAW_SUBDIR.is_dir():
            for pdf in sorted(self._RAW_SUBDIR.glob("*.pdf")):
                try:
                    rows = parse_bci_pdf(pdf.read_bytes())
                    if rows:
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(f"[bci] local parse failed for {pdf.name}: {e}", file=sys.stderr)

        print(
            "[bci] No fund-level PE disclosure found; BCI PE Financial Statements "
            "are password-protected and Investment Inventory requires Uberflip login. "
            "Returning empty DataFrame.",
            file=sys.stderr,
        )
        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="BCI_PE_program_financial_statements",
            expected_min_rows=0,
            expected_max_rows=500,
        )
