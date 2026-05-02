"""OMERS annual-report PE parser.

OMERS (Ontario Municipal Employees Retirement System) publishes annual reports at:
  https://www.omers.com/annual-reporting

Inspection of the 2023 (154-page) and 2024 (29 MB) annual reports confirms that
OMERS discloses private equity performance at the **asset-class level only**:

  * Net return %  (e.g., 3.9% in 2023, 9.5% in 2024)
  * Net investment income ($ billions aggregate)
  * Net exposure ($ billions aggregate)
  * Asset-mix % target

There is **no per-fund LP partnership schedule** — no individual fund names,
vintage years, commitment amounts, or IRR.  Canadian securities law does not
require this disclosure, and OMERS has not voluntarily published it.

Obtaining fund-level detail would require an Ontario Freedom of Information
request (FIPPA) directed at OMERS Administration Corporation — out of scope for
automated ingestion.

This parser is a forward-compatible stub: it returns an empty DataFrame with the
correct column schema.  If OMERS ever publishes a supplemental fund-level
holdings schedule, place the PDF in backend/data/_raw/omers/ and implement
`_extract_rows_from_table` below to activate real parsing.

Currency note: OMERS reports in CAD.  CAD → USD ≈ 0.75 (conversion constant
documented here for when real parsing is added).
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from backend.data_pipeline.base import Scraper, ScrapeContract

# Columns exposed by this parser.  Chosen to match the task spec contract and
# the broader per-fund enrichment schema used by ContractV1Recommender.
_COLUMNS = [
    "fund_name",
    "gp_firm_name",
    "vintage_year",
    "commitment_usd_millions",
    "realized_irr",
    "realized_multiple",
]

_LP_NAME = "OMERS"
_CAD_TO_USD = 0.75  # approximate; update if OMERS publishes fund-level data


# ── Forward-compatible parsers (unused until OMERS publishes fund-level data) ──

def _parse_commitment_cad_millions(raw: str) -> float:
    """Convert a CAD-millions string to USD millions (NaN on parse failure)."""
    if raw is None:
        return float("nan")
    s = re.sub(r"[\$,\s]", "", str(raw))
    if not s or s.upper() in {"N/A", "N/M", "-"}:
        return float("nan")
    try:
        return float(s) * _CAD_TO_USD
    except ValueError:
        return float("nan")


def _parse_irr(raw: str) -> float:
    """Parse a percentage string like '16.2%' → 0.162 (NaN on failure)."""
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
    """Parse a TVPI string like '1.5x' → 1.5 (NaN on failure)."""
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


def _extract_rows_from_table(
    table: list[list[str]],
    gp_col: int = 0,
    vintage_col: int = 1,
    commitment_col: int = 2,
    irr_col: int = 6,
    multiple_col: int = 7,
) -> list[dict[str, Any]]:
    """Parse a fund-level PE table (forward-compatible placeholder).

    Assumed column layout when OMERS publishes fund-level data:
    [Fund Name, Vintage, Committed (CAD $M), Called, Distributed, NAV, IRR, TVPI, ...]

    Rows whose fund name starts with 'total', 'subtotal', or 'portfolio' are
    skipped (aggregate rows).  Rows with fewer than 8 cells are also skipped.
    """
    rows: list[dict[str, Any]] = []
    for r in table[1:]:
        if len(r) < 8:
            continue
        raw_name = (r[gp_col] or "").strip()
        if not raw_name:
            continue
        if re.match(r"^(total|subtotal|portfolio)", raw_name, re.I):
            continue
        try:
            vintage = int(str(r[vintage_col]).strip())
        except (ValueError, TypeError):
            continue
        rows.append({
            "fund_name": raw_name[:200],
            "gp_firm_name": raw_name[:200],  # OMERS tables list fund-name only
            "vintage_year": vintage,
            "commitment_usd_millions": _parse_commitment_cad_millions(r[commitment_col]),
            "realized_irr": _parse_irr(r[irr_col]),
            "realized_multiple": _parse_multiple(r[multiple_col]),
        })
    return rows


def parse_omers_annual_pdf(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Attempt to extract fund-level PE rows from an OMERS annual report PDF.

    Currently always returns [] because OMERS annual reports do not contain
    per-fund PE schedules.  The table-detection logic is kept here so that if
    OMERS ever adds a fund-level schedule, the PDF bytes from
    backend/data/_raw/omers/ will be parsed automatically.
    """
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
        print(f"[omers_annual] pdfplumber failed: {e}", file=sys.stderr)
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


class OMERSAnnualReportParser(Scraper):
    """OMERS annual-report parser — returns empty DataFrame.

    OMERS annual reports (2023, 2024, 2025) disclose private equity performance
    at the asset-class level only.  No per-fund LP partnership schedule is
    published.  This scraper is a forward-compatible stub.

    To activate real parsing, place a fund-level PDF in
    backend/data/_raw/omers/ — the scraper will detect the 'Fund' + 'Vintage'
    header columns and extract rows automatically.
    """

    name = "omers_annual"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/omers")

    def __init__(self, output_dir: Path | None = None) -> None:
        # Default output_dir so `OMERSAnnualReportParser()` works from the
        # realized-IRR orchestrator (mirrors CPPIB/PSERS/NYSCRF which bypass
        # Scraper.__init__ entirely). Writes land in backend/data/_raw/omers/.
        super().__init__(output_dir or self._RAW_SUBDIR)

    def scrape(self) -> pd.DataFrame:
        """Scan raw PDFs for fund-level tables; return empty DataFrame if none found."""
        if self._RAW_SUBDIR.is_dir():
            for pdf in sorted(self._RAW_SUBDIR.glob("*.pdf")):
                try:
                    rows = parse_omers_annual_pdf(pdf.read_bytes())
                    if rows:
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(
                        f"[omers_annual] local parse failed for {pdf.name}: {e}",
                        file=sys.stderr,
                    )

        print(
            "[omers_annual] No per-fund PE disclosure found in OMERS annual reports. "
            "OMERS reports private equity at asset-class level only (aggregate net return, "
            "income, and exposure). Per-fund detail would require an Ontario FIPPA request. "
            "Returning empty DataFrame.",
            file=sys.stderr,
        )
        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="OMERS_annual_report_PDF",
            expected_min_rows=0,
            expected_max_rows=500,
        )
