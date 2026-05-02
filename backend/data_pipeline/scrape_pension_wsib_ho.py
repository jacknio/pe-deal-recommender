"""WSIB (Washington State Investment Board) Holdings Annual Report parser.

WSIB publishes annual Holdings Reports (wsib_hoYY.pdf) disclosing the
complete security-level inventory of its commingled investment funds.
These documents list every stock, bond, and fund holding as a percentage
of the respective fund-of-funds — they are *not* PE partnership performance
reports and do not include per-fund vintage year, IRR, or investment multiple.

This module provides:

- ``parse_wsib_holdings_pdf(pdf_path)``  — attempt PE table extraction from
  a single holdings PDF.  Because the format is security-level, not
  partnership-level, the function returns an empty DataFrame (with the
  canonical columns) unless the document unexpectedly contains a PE table.

- ``_rows_from_tables(tables)``  — pure-Python helper that converts a
  pdfplumber-style ``list[list[list[str]]]`` into DataFrame rows.  Directly
  testable without touching pdfplumber.

- ``WSIBHoldingsParser``  — convenience class that reads every
  ``wsib_ho*.pdf`` under a raw directory and concatenates results.

Column contract
---------------
The output DataFrame always has these columns (NaN where data is absent):

    fund_name, vintage_year, commitment_usd_millions,
    realized_irr, realized_multiple

Usage
-----
::

    from backend.data_pipeline.scrape_pension_wsib_ho import WSIBHoldingsParser
    df = WSIBHoldingsParser().run()
    # rows: 0  (Holdings Reports contain securities, not PE fund tables)
    # IRR non-null: 0
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

COLUMNS = [
    "fund_name",
    "vintage_year",
    "commitment_usd_millions",
    "realized_irr",
    "realized_multiple",
]

_EMPTY_DF = pd.DataFrame(columns=COLUMNS)

_DEFAULT_RAW_DIR = Path("backend/data/_raw/wsib")

# ---------------------------------------------------------------------------
# Column classification helpers
# ---------------------------------------------------------------------------

# Headers that indicate a PE-style fund table (not a securities holdings table)
_PE_TABLE_KEYWORDS = frozenset([
    "fund", "partnership", "vintage", "irr", "multiple", "tvpi", "dpi",
    "moic", "commit", "contributed", "paid", "distributed", "market value",
])

# Headers that indicate a securities-level holdings table (skip it)
_SECURITIES_TABLE_KEYWORDS = frozenset([
    "% invested", "description", "percent", "currency", "shares",
    "par value", "market cap",
])


def _is_pe_table(header_cells: list[str]) -> bool:
    """Return True if the table header looks like a PE partnership table.

    We require at least one PE-specific keyword AND zero securities-specific
    keywords.  This avoids false-positives from "% invested" holdings pages.
    """
    joined = " ".join(h.lower() for h in header_cells if h)
    has_pe = any(k in joined for k in _PE_TABLE_KEYWORDS)
    has_sec = any(k in joined for k in _SECURITIES_TABLE_KEYWORDS)
    return has_pe and not has_sec


def _classify_column(header: str) -> str | None:
    """Map a header cell to one of our canonical field names, or None.

    Order matters: more-specific checks (irr, multiple, vintage, commit) are
    evaluated before the broad fund-name catch-all so that headers like
    "Investment Multiple" or "Net IRR (%)" are not accidentally classified
    as fund_name.
    """
    if not header:
        return None
    h = header.lower()
    if "vintage" in h:
        return "vintage_year"
    if "irr" in h:
        return "realized_irr"
    if "multiple" in h or "tvpi" in h or "moic" in h or "dpi" in h:
        return "realized_multiple"
    if "commit" in h or "contributed" in h:
        return "commitment_usd_millions"
    if "fund" in h or "partnership" in h or "name" in h:
        return "fund_name"
    return None


# ---------------------------------------------------------------------------
# Value parsers
# ---------------------------------------------------------------------------

_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_IRR_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*%")
_MULT_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*x", re.IGNORECASE)
_MONEY_RE = re.compile(r"\$?\s*(-?[\d,]+(?:\.\d+)?)")

_NA_VALUES = frozenset({"", "-", "—", "n/m", "n/a", "nm", "na", "."})


def _parse_percentage(raw: str) -> float:
    """'12.5%' → 0.125.  Returns NaN on parse failure or N/M."""
    if raw is None:
        return float("nan")
    s = str(raw).strip()
    if s.lower() in _NA_VALUES:
        return float("nan")
    m = _IRR_RE.search(s)
    if not m:
        return float("nan")
    try:
        return float(m.group(1)) / 100.0
    except ValueError:
        return float("nan")


def _parse_multiple(raw: str) -> float:
    """'1.5x' → 1.5.  Also handles plain floats without 'x'."""
    if raw is None:
        return float("nan")
    s = str(raw).strip()
    if s.lower() in _NA_VALUES:
        return float("nan")
    # Try explicit 'x' form first
    m = _MULT_RE.search(s)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return float("nan")
    # Bare float (e.g. "1.85")
    try:
        v = float(s.replace(",", ""))
        if 0.0 < v < 30.0:
            return v
    except ValueError:
        pass
    return float("nan")


def _parse_commitment(raw: str) -> float:
    """Parse a dollar commitment into USD millions.

    Handles:
    - "$250,000,000" → 250.0  (raw dollars → millions)
    - "250.0" → 250.0         (assume already in millions)
    - "250" → 250.0
    - "250M" → 250.0
    - "0.25B" → 250.0
    """
    if raw is None:
        return float("nan")
    s = str(raw).strip()
    if s.lower() in _NA_VALUES:
        return float("nan")
    s_low = s.lower()
    m = _MONEY_RE.search(s)
    if not m:
        return float("nan")
    try:
        val = float(m.group(1).replace(",", ""))
    except ValueError:
        return float("nan")
    # Unit detection
    if "billion" in s_low or s_low.endswith("b"):
        val *= 1_000.0
    elif "million" in s_low or s_low.endswith("m"):
        pass  # already in millions
    elif val > 1_000:
        # Looks like raw dollars — convert to millions
        val /= 1_000_000.0
    return val


def _parse_vintage(raw: str) -> float:
    """'2019' → 2019.  Returns NaN on failure."""
    if raw is None:
        return float("nan")
    m = _YEAR_RE.search(str(raw))
    if not m:
        return float("nan")
    try:
        return float(m.group(0))
    except ValueError:
        return float("nan")


# ---------------------------------------------------------------------------
# Core table-to-rows conversion (testable without pdfplumber)
# ---------------------------------------------------------------------------

_SKIP_NAME_RE = re.compile(
    r"^(total|subtotal|portfolio|fund\s+name|partnership|private\s+equity"
    r"|real\s+estate|total\s+private|page\s+\d)",
    re.IGNORECASE,
)


def _rows_from_tables(
    tables: list[list[list[str]]],
    source_label: str = "",
) -> list[dict[str, Any]]:
    """Convert pdfplumber-style table data into normalized record dicts.

    Parameters
    ----------
    tables:
        A list of tables; each table is a list of rows; each row is a list
        of cell strings (as returned by ``pdfplumber.Page.extract_tables()``).
    source_label:
        Optional string logged on stderr for debugging.

    Returns
    -------
    List of dicts with keys matching ``COLUMNS``.  Malformed or non-PE rows
    are silently dropped.
    """
    records: list[dict[str, Any]] = []

    for table in tables:
        if not table or len(table) < 2:
            continue
        raw_header = [str(c or "").strip() for c in table[0]]
        if not _is_pe_table(raw_header):
            continue

        # Build column index → canonical field mapping
        col_map: dict[int, str] = {}
        for i, h in enumerate(raw_header):
            field = _classify_column(h)
            if field:
                col_map[i] = field

        if "fund_name" not in col_map.values():
            continue

        for raw_row in table[1:]:
            if not raw_row:
                continue
            cells = [str(c or "").strip() for c in raw_row]

            # Row must have at least as many cells as the narrowest column index we care about
            if len(cells) < len(raw_header):
                # Tolerate trailing-column gaps — extend with empty strings
                cells = cells + [""] * (len(raw_header) - len(cells))

            # Build record
            rec: dict[str, Any] = {col: float("nan") for col in COLUMNS}

            for idx, field in col_map.items():
                if idx >= len(cells):
                    continue
                val = cells[idx]
                if field == "fund_name":
                    rec["fund_name"] = val[:200]
                elif field == "vintage_year":
                    rec["vintage_year"] = _parse_vintage(val)
                elif field == "commitment_usd_millions":
                    rec["commitment_usd_millions"] = _parse_commitment(val)
                elif field == "realized_irr":
                    rec["realized_irr"] = _parse_percentage(val)
                elif field == "realized_multiple":
                    rec["realized_multiple"] = _parse_multiple(val)

            # Require a meaningful fund name
            name = rec.get("fund_name")
            if not isinstance(name, str) or len(name) < 3:
                continue
            if _SKIP_NAME_RE.match(name):
                continue

            # Require at least one parseable numeric value
            has_numeric = any(
                not pd.isna(rec[k])
                for k in ("commitment_usd_millions", "realized_irr", "realized_multiple")
            )
            if not has_numeric:
                continue

            records.append(rec)

    return records


# ---------------------------------------------------------------------------
# PDF-level parser
# ---------------------------------------------------------------------------


def parse_wsib_holdings_pdf(pdf_path: Path) -> pd.DataFrame:
    """Parse a single WSIB Holdings Report PDF.

    WSIB Holdings Reports (``wsib_hoYY.pdf``) list security-level holdings
    as percentage of each commingled fund.  They do not contain PE partnership
    tables with vintage year, IRR, or investment multiple.  This function
    attempts extraction anyway and returns a populated DataFrame if the format
    ever changes, or an empty DataFrame (with correct columns) otherwise.

    Parameters
    ----------
    pdf_path:
        Path to the PDF file on disk.

    Returns
    -------
    DataFrame with columns ``fund_name, vintage_year, commitment_usd_millions,
    realized_irr, realized_multiple``.  Typically empty for Holdings Report PDFs.
    """
    try:
        import pdfplumber
    except ImportError:
        print("[wsib_ho] pdfplumber not available; returning empty", file=sys.stderr)
        return _EMPTY_DF.copy()

    all_records: list[dict[str, Any]] = []
    source = pdf_path.name

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                try:
                    tables = page.extract_tables() or []
                except Exception as exc:
                    print(
                        f"[wsib_ho] {source} page {page.page_number}: "
                        f"extract_tables failed: {exc}",
                        file=sys.stderr,
                    )
                    continue
                page_records = _rows_from_tables(tables, source_label=source)
                all_records.extend(page_records)
    except Exception as exc:
        print(f"[wsib_ho] failed to open {source}: {exc}", file=sys.stderr)
        return _EMPTY_DF.copy()

    if not all_records:
        print(
            f"[wsib_ho] {source}: no PE fund tables found "
            "(Holdings Reports contain security-level data, not PE partnership rows)",
            file=sys.stderr,
        )
        return _EMPTY_DF.copy()

    df = pd.DataFrame(all_records, columns=COLUMNS)
    df = df.drop_duplicates(subset=["fund_name", "vintage_year"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Orchestrator class
# ---------------------------------------------------------------------------


class WSIBHoldingsParser:
    """Parse all ``wsib_ho*.pdf`` files under the WSIB raw directory.

    Parameters
    ----------
    raw_dir:
        Directory containing the PDF files.  Defaults to
        ``backend/data/_raw/wsib``.

    Usage::

        df = WSIBHoldingsParser().run()
    """

    _GLOB = "wsib_ho*.pdf"

    def __init__(self, raw_dir: Path | None = None) -> None:
        self.raw_dir = Path(raw_dir) if raw_dir is not None else _DEFAULT_RAW_DIR

    def run(self) -> pd.DataFrame:
        """Read every matching PDF and concatenate parsed rows.

        Returns an empty DataFrame (with ``COLUMNS``) if no PDFs exist or if
        none of the PDFs contain parseable PE fund tables.
        """
        if not self.raw_dir.exists():
            print(
                f"[wsib_ho] raw dir not found: {self.raw_dir}",
                file=sys.stderr,
            )
            return _EMPTY_DF.copy()

        pdfs = sorted(self.raw_dir.glob(self._GLOB))
        if not pdfs:
            print(f"[wsib_ho] no PDFs matching '{self._GLOB}' in {self.raw_dir}", file=sys.stderr)
            return _EMPTY_DF.copy()

        frames: list[pd.DataFrame] = []
        for pdf_path in pdfs:
            print(f"[wsib_ho] parsing {pdf_path.name}", file=sys.stderr)
            df = parse_wsib_holdings_pdf(pdf_path)
            if not df.empty:
                frames.append(df)

        if not frames:
            return _EMPTY_DF.copy()

        combined = pd.concat(frames, ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["fund_name", "vintage_year"], keep="first"
        ).reset_index(drop=True)
        return combined
