"""NYSCRF Asset Listing PDF parser.

Parses the New York State Common Retirement Fund (NYSCRF) Annual Asset Listing
PDFs to extract per-fund Private Equity records.

The asset listing is published annually by the NY Office of State Comptroller.
Files are named ``asset-listing-<YYYY>.pdf`` and live under
``backend/data/_raw/nyscrf/``.

PDF layout
----------
Each asset listing has dozens of pages organised by asset class.  The section
headings appear as the first line of each page, e.g.::

    PRIVATE EQUITY INVESTMENTS
    As of March 31, 2024
    Cumulative Fair Total
    Security Description Date Committed Contributed Distributions Value Value
    <fund name>  MM/DD/YY  $NNN,NNN,NNN  $NNN,NNN,NNN  ...

Columns present:
    Security Description — fund name (LP entity)
    Date                 — commitment date MM/DD/YY
    Committed            — total commitment in raw USD (used as commitment_usd_millions)
    Contributed          — capital contributed to date
    Cumulative Distributions
    Fair Value
    Total Value

No per-fund realized IRR or investment multiple are published in this format;
those fields are emitted as null.

There is also a "PRIVATE EQUITY / FUND OF FUNDS LISTING" section whose
heading includes "FUND OF FUNDS".  Those pages use a different format and are
excluded from the direct-fund parser output.

GP firm name is inferred from the fund name using the same heuristic as the
PSERS PE parser: strip trailing series identifiers, LP suffixes, then take
everything before the first fund-series keyword.  Downstream dedup is expected.

Usage::

    from backend.data_pipeline.scrape_pension_nyscrf_asset_listing import (
        NYSCRFAssetListingParser,
        parse_nyscrf_asset_listing_pdf,
    )
    df = NYSCRFAssetListingParser().run()

Or for a single file::

    from pathlib import Path
    df = parse_nyscrf_asset_listing_pdf(Path("backend/data/_raw/nyscrf/asset-listing-2024.pdf"))

Emits columns:
    fund_name, gp_firm_name, vintage_year,
    commitment_usd_millions, realized_irr, realized_multiple
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_DEFAULT_RAW_DIR = Path("backend/data/_raw/nyscrf")

# ---------------------------------------------------------------------------
# Output contract
# ---------------------------------------------------------------------------

OUTPUT_COLUMNS = [
    "fund_name",
    "gp_firm_name",
    "vintage_year",
    "commitment_usd_millions",
    "realized_irr",
    "realized_multiple",
]

# ---------------------------------------------------------------------------
# Page-heading constants
# ---------------------------------------------------------------------------

# Heading for the pure direct-fund PE section (pages we want)
_PE_DIRECT_HEADING = "PRIVATE EQUITY INVESTMENTS"
# Heading for the fund-of-funds section (pages we skip)
_PE_FOF_HEADING = "FUND OF FUNDS"
# Headings that mark the end of the PE section
_NON_PE_HEADINGS = re.compile(
    r"^(OPPORTUNISTIC|REAL\s+ESTATE|REAL\s+ASSETS|CREDIT\s+INVESTMENTS"
    r"|MORTGAGE|SHORT.TERM|DOMESTIC\s+AND|PUBLIC\s+EQUITY|GLOBAL\s+FIXED)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

# Commitment date in PDF: MM/DD/YY (two-digit year)
_DATE_PAT = re.compile(r"^[0-9]{2}/[0-9]{2}/[0-9]{2}$")

# Skip lines that are section footers / page numbers
_SKIP_PAT = re.compile(
    r"^(Private\s+Equity\s+Investments?|As\s+of|Cumulative|Security\s+Desc"
    r"|Committed|Contributed|Distributions?|Fair\s+Value|Total\s+Value"
    r"|Value|\d+)$",
    re.IGNORECASE,
)

# GP firm extraction — stop-words that start the fund series identifier
_SERIES_STOP = re.compile(
    r"\s+(Fund|Capital\s+Partners|Capital|Equity\s+Partners|Venture\s+Partners"
    r"|Partners|Investors|Investment\s+Fund|Investments|Opportunity\s+Fund"
    r"|Credit\s+Partners|Real\s+Estate|Infrastructure)\s+"
    r"(?:[IVX]{1,6}|[0-9])",
    re.IGNORECASE,
)

# Fall-back: first occurrence of a PE keyword
_PE_KEYWORD = re.compile(
    r"\b(Fund|Partners|Investors|Capital|Equity|Ventures?)\b",
    re.IGNORECASE,
)

# Legal suffix strip (end of string)
_LEGAL_SUFFIX = re.compile(
    r",?\s*(L\.?P\.?|Ltd\.?|LLC|Inc\.?|SCSp|GmbH|S\.A\.)\s*$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# GP firm inference
# ---------------------------------------------------------------------------

def _infer_gp_firm(fund_name: str) -> str:
    """Infer a best-effort GP firm name from an LP fund entity name.

    Examples
    --------
    "Blackstone Capital Partners VIII, LP" -> "Blackstone"
    "Apollo Investment Fund IX, LP"        -> "Apollo"
    "Hellman & Friedman Capital Partners IX, LP" -> "Hellman & Friedman"
    "57 Stars Emerging Europe Fund (NYSCRF), LP" -> "57 Stars Emerging Europe"
    """
    # Remove legal suffix
    name = _LEGAL_SUFFIX.sub("", fund_name).strip()
    # Remove NYSCRF-specific parenthetical annotations like "(NYSCRF)"
    name = re.sub(r"\s*\(NYSCRF\)", "", name, flags=re.IGNORECASE).strip()

    # Try series stop-word approach first
    m = _SERIES_STOP.search(name)
    if m:
        candidate = name[: m.start()].strip()
        if len(candidate) >= 2:
            return candidate

    # Fall back to first PE keyword
    m2 = _PE_KEYWORD.search(name)
    if m2:
        candidate = name[: m2.start()].strip()
        if len(candidate) >= 2:
            return candidate

    return name


# ---------------------------------------------------------------------------
# Row-level parsing (word-position method)
# ---------------------------------------------------------------------------

def _rows_from_word_groups(
    word_groups: list[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Parse PE fund rows from a list of per-row word groups.

    Each element of *word_groups* is a list of pdfplumber word dicts
    (already sorted left-to-right) corresponding to one visual text row.

    Returns a list of parsed record dicts with keys matching OUTPUT_COLUMNS.
    """
    records: list[dict[str, Any]] = []
    for row_words in word_groups:
        texts = [w["text"] for w in row_words]

        # Locate the commitment date token (MM/DD/YY)
        date_idx = next(
            (i for i, t in enumerate(texts) if _DATE_PAT.match(t)), None
        )
        if date_idx is None:
            continue

        # Everything before the date is the fund name
        fund_tokens = texts[:date_idx]
        if not fund_tokens:
            continue
        fund_name = " ".join(fund_tokens).strip()
        if not fund_name or _SKIP_PAT.match(fund_name):
            continue

        # Derive commitment year from commitment date  (MM/DD/YY → 20YY)
        date_str = texts[date_idx]
        # We do NOT use the date as a vintage year — NYSCRF doesn't publish vintage

        # Extract all numeric tokens after the date (skip bare "$" signs)
        num_tokens: list[float] = []
        for t in texts[date_idx + 1 :]:
            if t in ("$", ""):
                continue
            cleaned = t.replace(",", "")
            try:
                num_tokens.append(float(cleaned))
            except ValueError:
                continue

        if not num_tokens:
            continue

        # First numeric token is the committed amount (raw USD)
        commitment_raw = num_tokens[0]
        if commitment_raw <= 0:
            continue

        commitment_m = round(commitment_raw / 1_000_000, 4)

        records.append(
            {
                "fund_name": fund_name,
                "gp_firm_name": _infer_gp_firm(fund_name),
                "vintage_year": None,
                "commitment_usd_millions": commitment_m,
                "realized_irr": None,
                "realized_multiple": None,
            }
        )
    return records


def _word_groups_from_page(page: Any) -> list[list[dict[str, Any]]]:
    """Extract word-level groups (one group per visual row) from a pdfplumber page.

    Groups words by their vertical position (rounded to nearest 2-point bucket)
    and sorts each group left-to-right by x0 coordinate.
    """
    words = page.extract_words()
    rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for w in words:
        row_key = round(w["top"] / 2) * 2
        rows[row_key].append(w)
    return [
        sorted(rows[k], key=lambda w: w["x0"]) for k in sorted(rows.keys())
    ]


# ---------------------------------------------------------------------------
# Public helpers for the helper `_rows_from_tables` used in unit tests
# ---------------------------------------------------------------------------

def _rows_from_tables(pe_tables: list[list[list[str | None]]]) -> list[dict[str, Any]]:
    """Parse PE rows from a list of pdfplumber-style table structures.

    Each element of *pe_tables* is a table: a list of rows, each row being a
    list of cell strings (possibly None).  This is used when the PDF is
    structured enough for pdfplumber's table extractor (rarely the case for
    NYSCRF, which uses text-flow layout), and for unit-testing purposes.

    The expected column order is:
        0: fund_name
        1: date (MM/DD/YY or MM/DD/YYYY)
        2: commitment (numeric, possibly with ``$`` prefix)
        3+: contributed, distributions, fair_value, total_value (all optional)

    Returns a list of parsed record dicts.
    """
    records: list[dict[str, Any]] = []
    date_re = re.compile(r"[0-9]{2}/[0-9]{2}/[0-9]{2,4}")
    for table in pe_tables:
        if not table:
            continue
        for row in table:
            if not row:
                continue
            cells = [(c or "").strip() for c in row]
            # Skip header / summary rows
            if not cells[0] or _SKIP_PAT.match(cells[0]):
                continue
            # Need at least fund_name, date, commitment
            if len(cells) < 3:
                continue
            # Validate date in position 1
            if not date_re.match(cells[1]):
                continue
            fund_name = cells[0]
            commitment_raw_str = cells[2].replace("$", "").replace(",", "").strip()
            try:
                commitment_raw = float(commitment_raw_str)
            except ValueError:
                continue
            if commitment_raw <= 0:
                continue
            records.append(
                {
                    "fund_name": fund_name,
                    "gp_firm_name": _infer_gp_firm(fund_name),
                    "vintage_year": None,
                    "commitment_usd_millions": round(commitment_raw / 1_000_000, 4),
                    "realized_irr": None,
                    "realized_multiple": None,
                }
            )
    return records


# ---------------------------------------------------------------------------
# Page-level section detection
# ---------------------------------------------------------------------------

def _page_is_pe_direct(text: str) -> bool:
    """Return True if this page is the direct-fund PE section (not fund-of-funds)."""
    first_line = text.split("\n")[0].strip() if text else ""
    return (
        _PE_DIRECT_HEADING in first_line.upper()
        and _PE_FOF_HEADING not in first_line.upper()
    )


def _page_is_non_pe(text: str) -> bool:
    """Return True if this page has started a non-PE asset-class section."""
    first_line = text.split("\n")[0].strip() if text else ""
    return bool(_NON_PE_HEADINGS.match(first_line))


# ---------------------------------------------------------------------------
# Single-PDF entry point
# ---------------------------------------------------------------------------

def parse_nyscrf_asset_listing_pdf(pdf_path: Path) -> pd.DataFrame:
    """Parse a single NYSCRF asset-listing PDF.

    Scans pages to locate the "PRIVATE EQUITY INVESTMENTS" section (excluding
    "FUND OF FUNDS" continuation pages), extracts fund rows using word-position
    grouping, and returns a DataFrame with OUTPUT_COLUMNS.

    Parameters
    ----------
    pdf_path:
        Absolute or relative path to the PDF file.

    Returns
    -------
    pd.DataFrame with columns from OUTPUT_COLUMNS.  Returns an empty DataFrame
    (with correct columns) when the PDF cannot be read or contains no PE rows.
    """
    try:
        import pdfplumber
    except ImportError:
        print("[nyscrf_al] pdfplumber not installed — returning empty", file=sys.stderr)
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    all_records: list[dict[str, Any]] = []
    in_pe_section = False

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                try:
                    text = page.extract_text() or ""
                except Exception:
                    continue

                if _page_is_pe_direct(text):
                    in_pe_section = True
                elif _page_is_non_pe(text):
                    # Once we hit a non-PE section heading, stop
                    if in_pe_section:
                        break
                    # Haven't entered PE yet — skip
                    continue
                elif in_pe_section and _PE_FOF_HEADING in (text.split("\n")[0] if text else "").upper():
                    # Fund-of-funds section — skip but don't stop
                    continue

                if not in_pe_section:
                    continue

                # Parse word-level rows from this PE page
                try:
                    word_groups = _word_groups_from_page(page)
                    records = _rows_from_word_groups(word_groups)
                    all_records.extend(records)
                except Exception as exc:
                    print(
                        f"[nyscrf_al] page parse error ({pdf_path.name}): {exc}",
                        file=sys.stderr,
                    )
    except Exception as exc:
        print(f"[nyscrf_al] failed to open {pdf_path}: {exc}", file=sys.stderr)
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    if not all_records:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    df = pd.DataFrame(all_records, columns=OUTPUT_COLUMNS)
    df = df.drop_duplicates(subset=["fund_name", "commitment_usd_millions"]).reset_index(
        drop=True
    )
    return df


# ---------------------------------------------------------------------------
# Multi-file runner
# ---------------------------------------------------------------------------

class NYSCRFAssetListingParser:
    """Scan ``raw_dir`` for ``asset-listing-*.pdf`` files and parse all of them.

    Parameters
    ----------
    raw_dir:
        Directory containing NYSCRF asset-listing PDFs.  Defaults to
        ``backend/data/_raw/nyscrf``.
    """

    def __init__(self, raw_dir: Path | None = None) -> None:
        self.raw_dir = raw_dir if raw_dir is not None else _DEFAULT_RAW_DIR

    def run(self) -> pd.DataFrame:
        """Parse all ``asset-listing-*.pdf`` files and return a combined DataFrame.

        Later-year records shadow earlier-year records for the same fund
        (deduplication by fund_name + commitment_usd_millions after stacking).
        """
        pdfs = sorted(self.raw_dir.glob("asset-listing-*.pdf"))
        if not pdfs:
            print(
                f"[nyscrf_al] no asset-listing-*.pdf files found in {self.raw_dir}",
                file=sys.stderr,
            )
            return pd.DataFrame(columns=OUTPUT_COLUMNS)

        frames: list[pd.DataFrame] = []
        for pdf_path in pdfs:
            print(f"[nyscrf_al] parsing {pdf_path.name} ...", file=sys.stderr)
            df = parse_nyscrf_asset_listing_pdf(pdf_path)
            if df.empty:
                print(f"[nyscrf_al] {pdf_path.name}: 0 rows", file=sys.stderr)
            else:
                print(f"[nyscrf_al] {pdf_path.name}: {len(df)} rows", file=sys.stderr)
            frames.append(df)

        combined = pd.concat(frames, ignore_index=True)
        # Deduplicate: keep the last-seen record (latest year's snapshot wins)
        combined = combined.drop_duplicates(
            subset=["fund_name", "commitment_usd_millions"], keep="last"
        ).reset_index(drop=True)
        return combined
