"""PSERS Private Equity fund-level parser.

Parses the Pennsylvania Public School Employees' Retirement System (PSERS)
Private Markets Combined Portfolio Report PDF (quarterly release) to extract
per-fund Private Equity rows.

Source PDF layout (as of Q3-2025):
- Pages 14-22: "Portfolio Summary by Asset Class" — Private Equity Active
  Partnerships. Each data page has a text header followed by fund rows in the
  fixed pattern::

      <Fund Name> <YYYY> <commit_M> <contrib_M> <distrib_M> <nav_M> <IRR> <TVPIx>

  where IRR is ``n.m.``, a bare percent like ``10.9%`` or ``-2.2%``, and TVPI
  ends with a literal ``x`` (e.g. ``1.60x``). Some rows carry trailing ``*``
  on the NAV value (footnote mark); those are stripped.  Rows where IRR or
  TVPI are not yet calculable (very recent vintages) still have the vintage
  and commitment parsed.

The parser emits only Private Equity rows.  Other asset classes (Real Estate,
Credit, Infrastructure, Commodities) appearing later in the same PDF are
deliberately excluded.

GP firm name is inferred from the fund name by stripping trailing series
identifiers (Roman numerals, Arabic numerals, A/B/C suffixes, parenthetical
sub-fund labels, common suffixes like "L.P." / "LLC" / "SCSp").  This is
best-effort; downstream dedup is expected.

Emits columns: fund_name, gp_firm_name, vintage_year,
               commitment_usd_millions, realized_irr, realized_multiple.

Usage::

    from backend.data_pipeline.scrape_pension_psers_pe import PSERSPrivateEquityParser
    df = PSERSPrivateEquityParser().run()

Or for a specific PDF path::

    from pathlib import Path
    from backend.data_pipeline.scrape_pension_psers_pe import parse_psers_pe_pdf
    df = parse_psers_pe_pdf(Path("backend/data/_raw/psers/psers_pe_q3_2025.pdf"))
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List

import pandas as pd


_DEFAULT_RAW_DIR = Path("backend/data/_raw/psers")

# ---------------------------------------------------------------------------
# Output column contract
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
# Regex patterns
# ---------------------------------------------------------------------------

# A fund row ends with: <4-digit year> <number> <number> <number> <number|-> <IRR> [<TVPIx>]
# The IRR field is either "n.m." or an optional-sign decimal followed by "%".
# TVPI ends with "x" (may be absent for brand-new funds).
# Numbers may use "-" for zero contributions / distributions.
_NUM = r"[\d,]+(?:\.\d+)?"           # e.g. "17,981.9" or "200.0"
_NUM_OR_DASH = r"(?:" + _NUM + r"|-)"  # optional dash as zero

_IRR_PAT = r"(?:n\.m\.|[+-]?" + _NUM + r"%)"
_TVPI_PAT = r"(?:" + _NUM + r"x)"

# Full data-row pattern (TVPI is optional for n.m. / very-new vintages with
# no multiple yet).  Named groups for extraction.
_ROW_RE = re.compile(
    r"^(?P<name>.+?)\s+"
    r"(?P<vintage>(?:19|20)\d{2})\s+"
    r"(?P<commit>" + _NUM_OR_DASH + r")\s+"
    r"(?:" + _NUM_OR_DASH + r")\s+"    # contributions — captured but unused
    r"(?:" + _NUM_OR_DASH + r")\s+"    # distributions — captured but unused
    r"(?:" + _NUM_OR_DASH + r"\*?)\s+"  # NAV (may have trailing *)
    r"(?P<irr>" + _IRR_PAT + r")"
    r"(?:\s+(?P<tvpi>" + _TVPI_PAT + r"))?$",
    re.IGNORECASE,
)

# Section heading lines to skip
_SKIP_RE = re.compile(
    r"^(?:"
    r"PSERS\s|"
    r"As of:|"
    r"Vintage\s|"
    r"Year\s|"
    r"\(\$M\)|"
    r"Private Equity Active Partnerships|"
    r"Liquidated Private Equity|"
    r"Total Private Equity|"
    r"Co-Investment|"
    r"Reporting Period:|"
    r"(?:19|20)\d{2}$|"  # lone page-number-like years
    r"\d+$"              # bare page numbers
    r")",
    re.IGNORECASE,
)

# Lines that mark the end of the PE section (start of another asset class)
_PE_SECTION_END_RE = re.compile(
    r"(?:Private Real Estate|Private Credit|Private Infrastructure|Private Commodities)\s+Active",
    re.IGNORECASE,
)

# Lines that introduce totals / aggregates to skip
_TOTAL_ROW_RE = re.compile(
    r"^(?:Total|Liquidated|PSERS Total|Totals?)\b",
    re.IGNORECASE,
)

# "QoQ Reclassified to Liquidated" section header
_RECLASSIFIED_RE = re.compile(r"QoQ Reclassified", re.IGNORECASE)


# ---------------------------------------------------------------------------
# GP name inference
# ---------------------------------------------------------------------------

# Trailing legal-entity suffixes to strip before guessing the GP firm name
_LEGAL_SUFFIX_RE = re.compile(
    r",?\s+(?:"
    r"L\.?P\.?|LLC|LLP|LP|Ltd\.?|Inc\.?|Corp\.?|"
    r"SCSp|CV|GmbH|S\.A\.|A/S|B\.V\.|"
    r"S\.C\.A\."
    r")\.?\s*$",
    re.IGNORECASE,
)

# Trailing Roman numerals (I…XII), Arabic digits, and letter suffixes
_SERIES_SUFFIX_RE = re.compile(
    r"\s+(?:"
    r"(?:I{1,3}|IV|V|VI{1,3}|IX|X{1,3}|XI{1,3}|XIV|XII)"
    r"|(?:\d{1,2})"
    r"|(?:[A-E](?:\s+[A-E])?)"
    r")"
    r"(?:\s+(?:I{1,3}|IV|V|VI{1,3}|IX|X{1,3}|XI{1,3}|XIV|XII|[A-E]|\d{1,2}))*"
    r"\s*$",
    re.IGNORECASE,
)

# Parenthetical sub-fund labels, e.g. "(Series Four)", "(Dollar A)", "(PSERS)"
_PAREN_SUFFIX_RE = re.compile(r"\s*\([^)]+\)\s*$")

# Known year/vintage labels embedded at end of fund name (e.g. "Fund 2019")
_YEAR_LABEL_RE = re.compile(r"\s+20\d{2}[A-Z]?\s*$")


def _infer_gp_firm_name(fund_name: str) -> str:
    """Best-effort GP firm name from fund name by stripping series / vintage
    identifiers and legal-entity suffixes."""
    name = fund_name.strip()
    # Strip trailing parentheticals
    name = _PAREN_SUFFIX_RE.sub("", name)
    # Strip trailing year labels
    name = _YEAR_LABEL_RE.sub("", name)
    # Strip legal suffixes
    name = _LEGAL_SUFFIX_RE.sub("", name)
    # Strip series suffixes
    name = _SERIES_SUFFIX_RE.sub("", name)
    # Strip again in case we exposed a new suffix
    name = _LEGAL_SUFFIX_RE.sub("", name)
    return name.strip(" ,")


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------

def _parse_percent(raw: str) -> float | None:
    """Convert "12.5%" -> 0.125, "-2.2%" -> -0.022, "n.m." -> None."""
    s = raw.strip()
    if s.lower() in ("n.m.", "n/a", ""):
        return None
    s = s.rstrip("%")
    try:
        return float(s) / 100.0
    except ValueError:
        return None


def _parse_multiple(raw: str) -> float | None:
    """Convert "1.60x" -> 1.60, "n.m." -> None."""
    s = raw.strip()
    if s.lower() in ("n.m.", "n/a", ""):
        return None
    s = s.rstrip("xX")
    try:
        return float(s)
    except ValueError:
        return None


def _parse_commitment(raw: str) -> float | None:
    """Convert "17,981.9" -> 17981.9, "-" -> None."""
    s = raw.strip().replace(",", "")
    if s in ("-", ""):
        return None
    try:
        return float(s)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Core text-based extractor
# ---------------------------------------------------------------------------

def _rows_from_text(page_texts: List[str]) -> List[dict]:
    """Parse fund rows from a list of per-page text strings.

    Accepts the list of page texts extracted from the PDF (in page order).
    Returns a list of dicts with keys matching OUTPUT_COLUMNS.

    Only rows in the Private Equity section are returned.  Parsing stops at
    the first page that starts the Real Estate / Credit / Infrastructure /
    Commodities section.
    """
    in_pe_section = False
    # Track whether we've entered the PE portion at all (pages 14+ in Q3-2025)
    rows: List[dict] = []

    for text in page_texts:
        lines = text.splitlines()

        for line in lines:
            stripped = line.strip()

            # Skip blank lines
            if not stripped:
                continue

            # The "QoQ Reclassified" section (page 13) also has fund rows but
            # they use a different column layout (no NAV column) — skip that
            # section entirely.
            if _RECLASSIFIED_RE.search(stripped):
                in_pe_section = False
                continue

            # PE section start markers
            if "Private Equity Active Partnerships" in stripped:
                in_pe_section = True
                continue

            # End of PE section — stop parsing
            if in_pe_section and _PE_SECTION_END_RE.search(stripped):
                return rows

            if not in_pe_section:
                continue

            # Skip heading / total lines
            if _SKIP_RE.match(stripped):
                continue
            if _TOTAL_ROW_RE.match(stripped):
                continue

            # Attempt row parse
            m = _ROW_RE.match(stripped)
            if not m:
                continue

            fund_name = m.group("name").strip()
            vintage_s = m.group("vintage")
            commit_s = m.group("commit")
            irr_s = m.group("irr")
            tvpi_s = m.group("tvpi") or ""

            # Parse numerics
            try:
                vintage = int(vintage_s)
            except ValueError:
                continue

            if not (1980 <= vintage <= 2030):
                continue

            commitment = _parse_commitment(commit_s)
            irr = _parse_percent(irr_s)
            multiple = _parse_multiple(tvpi_s) if tvpi_s else None

            rows.append({
                "fund_name": fund_name,
                "gp_firm_name": _infer_gp_firm_name(fund_name),
                "vintage_year": vintage,
                "commitment_usd_millions": commitment,
                "realized_irr": irr,
                "realized_multiple": multiple,
            })

    return rows


# ---------------------------------------------------------------------------
# pdfplumber-based page reader
# ---------------------------------------------------------------------------

def _read_page_texts(pdf_path: Path) -> List[str]:
    """Return a list of plain-text strings, one per page, from *pdf_path*."""
    try:
        import pdfplumber  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pdfplumber is required for PSERS PDF parsing. "
            "pip install pdfplumber"
        ) from exc

    texts: List[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            texts.append(page.extract_text() or "")
    return texts


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_psers_pe_pdf(pdf_path: Path) -> pd.DataFrame:
    """Parse a PSERS Private Markets PDF and return per-fund PE rows.

    Parameters
    ----------
    pdf_path:
        Path to the PSERS Private Markets Combined Portfolio Report PDF.

    Returns
    -------
    pd.DataFrame with columns: fund_name, gp_firm_name, vintage_year,
    commitment_usd_millions, realized_irr, realized_multiple.
    Rows with no parseable vintage are dropped.  IRR and multiple may be
    null for very recent / not-yet-meaningful vintages (``n.m.`` in the PDF).
    """
    page_texts = _read_page_texts(pdf_path)
    raw_rows = _rows_from_text(page_texts)
    if not raw_rows:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    df = pd.DataFrame(raw_rows, columns=OUTPUT_COLUMNS)
    return df.reset_index(drop=True)


class PSERSPrivateEquityParser:
    """Read any ``psers_pe_*.pdf`` under *raw_dir* and return combined rows.

    Parameters
    ----------
    raw_dir:
        Directory containing PSERS PDF files.  Defaults to
        ``backend/data/_raw/psers``.  All files matching ``psers_pe_*.pdf``
        are parsed and concatenated.
    """

    def __init__(self, raw_dir: Path | None = None):
        self.raw_dir = Path(raw_dir) if raw_dir is not None else _DEFAULT_RAW_DIR

    def run(self) -> pd.DataFrame:
        """Parse all matching PDFs and return a combined DataFrame."""
        frames: List[pd.DataFrame] = []
        if self.raw_dir.exists():
            for pdf_path in sorted(self.raw_dir.glob("psers_pe_*.pdf")):
                frames.append(parse_psers_pe_pdf(pdf_path))
        if not frames:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)
        df = pd.concat(frames, ignore_index=True)
        # Deduplicate by fund_name + vintage_year (keep first, in case of
        # overlapping quarterly releases)
        df = df.drop_duplicates(subset=["fund_name", "vintage_year"], keep="first")
        return df.reset_index(drop=True)
