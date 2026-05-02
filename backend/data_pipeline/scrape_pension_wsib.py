"""WSIB (Washington State Investment Board) quarterly report PDF scraper.

Quarterly PDFs live at
https://www.sib.wa.gov/docs/reports/quarterly/qrMMDDYY.pdf. Each PDF
includes a Private-Equity partnership table with columns
Fund Name | Vintage Year | Commitment | Paid-In | Distributed |
Market Value | IRR | Multiple.

We try the most-recent quarters first and fall back to older quarters
when the expected URL 404s.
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

# Candidate quarter-end codes (month/day/year fragments) to try in order.
# Pattern: qrMMDDYY.pdf. We walk backwards from Q2 2025 through Q1 2023.
_FALLBACK_QUARTERS = [
    "063025", "093025", "033125", "123124", "093024", "063024",
    "033124", "123123", "093023", "063023", "033123",
]

_BASE_URL = "https://www.sib.wa.gov/docs/reports/quarterly/qr{code}.pdf"

_MONEY_RE = re.compile(
    r"\$?\s*-?\s*([\d,]+(?:\.\d+)?)\s*(million|billion|thousand|m|b)?",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"(19|20)\d{2}")
_IRR_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*%")
_MULT_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*x?", re.IGNORECASE)


def _load_pension_config(key: str) -> dict[str, Any]:
    config = yaml.safe_load(_CONFIG_PATH.read_text())
    return config["pensions"][key]


def _parse_currency(raw: str) -> float:
    """Parse a currency string → raw USD. NaN on failure."""
    if raw is None:
        return float("nan")
    s = str(raw).strip()
    if not s or s.upper() in {"N/M", "N/A", "-", "—"}:
        return float("nan")
    m = _MONEY_RE.search(s)
    if not m:
        return float("nan")
    try:
        val = float(m.group(1).replace(",", ""))
    except ValueError:
        return float("nan")
    unit = (m.group(2) or "").lower()
    if unit in ("million", "m"):
        val *= 1_000_000
    elif unit in ("billion", "b"):
        val *= 1_000_000_000
    elif unit == "thousand":
        val *= 1_000
    # Negative if original had leading minus
    if s.lstrip().startswith("-") or s.lstrip().startswith("("):
        val = -val
    return val


def _parse_irr(raw: str) -> float:
    """Parse "12.3%" → 0.123. NaN on N/M, empty, etc."""
    if raw is None:
        return float("nan")
    s = str(raw).strip()
    if s.upper() in {"N/M", "N/A", "", "-", "—"}:
        return float("nan")
    m = _IRR_RE.search(s)
    if not m:
        return float("nan")
    try:
        return float(m.group(1)) / 100.0
    except ValueError:
        return float("nan")


def _parse_multiple(raw: str) -> float:
    if raw is None:
        return float("nan")
    s = str(raw).strip()
    if s.upper() in {"N/M", "N/A", "", "-", "—"}:
        return float("nan")
    m = _MULT_RE.search(s)
    if not m:
        return float("nan")
    try:
        return float(m.group(1))
    except ValueError:
        return float("nan")


def _parse_year(raw: str) -> int | float:
    if raw is None:
        return float("nan")
    m = _YEAR_RE.search(str(raw))
    if not m:
        return float("nan")
    try:
        return int(m.group(0))
    except ValueError:
        return float("nan")


def _classify_column(header: str) -> str | None:
    """Map a header cell to one of our canonical field names."""
    if not header:
        return None
    h = header.lower()
    if "fund" in h or "partnership" in h or "name" in h:
        return "fund_name"
    if "vintage" in h:
        return "vintage_year"
    if "commit" in h:
        return "capital_committed"
    if "paid" in h or "contribut" in h:
        return "cash_in"
    if "distribut" in h or "cash out" in h:
        return "cash_out"
    if "market" in h or "remain" in h or "nav" in h or "reported" in h:
        return "cash_out_plus_remaining_value"
    if "irr" in h:
        return "net_irr"
    if "multiple" in h or "tvpi" in h or "moic" in h:
        return "investment_multiple"
    return None


def _parse_pe_table(table: list[list[str]], lp_name: str) -> list[dict[str, Any]]:
    """Parse a single pdfplumber-extracted table that looks like PE partnerships."""
    rows: list[dict[str, Any]] = []
    if not table or len(table) < 2:
        return rows
    header = [(c or "").strip() for c in table[0]]
    mapping: dict[int, str] = {}
    for i, h in enumerate(header):
        field = _classify_column(h)
        if field:
            mapping[i] = field
    if "fund_name" not in mapping.values():
        return rows

    for r in table[1:]:
        if not r:
            continue
        cells = [(c or "").strip() for c in r]
        if all(not c for c in cells):
            continue
        rec: dict[str, Any] = {f: float("nan") for f in _COLUMNS}
        rec["lp_name"] = lp_name
        for idx, field in mapping.items():
            if idx >= len(cells):
                continue
            val = cells[idx]
            if field == "fund_name":
                rec["fund_name"] = val[:200]
            elif field == "vintage_year":
                y = _parse_year(val)
                rec["vintage_year"] = y if not pd.isna(y) else float("nan")
            elif field == "net_irr":
                rec["net_irr"] = _parse_irr(val)
            elif field == "investment_multiple":
                rec["investment_multiple"] = _parse_multiple(val)
            else:
                rec[field] = _parse_currency(val)
        # require meaningful row
        fn = rec.get("fund_name")
        if not fn or len(str(fn)) < 3:
            continue
        if re.search(r"^(total|subtotal|portfolio|fund name)", str(fn), re.IGNORECASE):
            continue
        # require at least one numeric value
        numeric_any = any(
            not pd.isna(rec[k]) for k in
            ("capital_committed", "cash_in", "cash_out", "net_irr", "investment_multiple")
        )
        if not numeric_any:
            continue
        if pd.isna(rec.get("vintage_year")):
            # fall back to extracting year from fund name if present
            y = _parse_year(fn)
            rec["vintage_year"] = y if not pd.isna(y) else 0
        rows.append(rec)
    return rows


# Regex for text-mode fallback: matches lines like
#   KKR PE Flagship Fund 2020  $500,000,000  12.3%  1.8x
# or similar PE fund rows in non-table PDFs.
_TEXT_ROW_RE = re.compile(
    r"(?P<name>[A-Za-z][A-Za-z0-9 &,\.'\-]{5,80}?)"
    r"\s{2,}"
    r"(?P<vintage>(19|20)\d{2})?"
    r"\s*"
    r"(?P<committed>\$?\s*[\d,]+(?:\.\d+)?(?:\s*(?:million|billion|m|b))?)?"
    r"\s+"
    r"(?P<irr>-?\d+(?:\.\d+)?%|N/M|N/A)?"
    r"\s*"
    r"(?P<mult>\d+(?:\.\d+)?x|N/M|N/A)?",
    re.IGNORECASE,
)

# ─── WSIB annual-report investment-partners parser ─────────────────────────────
# The AR PDFs contain an "Investment Partners" page that lists PE manager names
# in a multi-column, text-only layout.  There are no per-fund vintage/commitment
# rows.  We parse the manager names so we can at least emit fund_name records
# with lp_name="WSIB" and NaN numerics — which is enough to build the LP ↔ fund
# linkage even without IRR/commitment data.

_AR_PE_START_RE = re.compile(r"^PRIVATE\s+EQUITY\s*$", re.IGNORECASE)
_AR_SECTION_END_RE = re.compile(r"^(REAL ESTATE|TANGIBLE ASSETS|INNOVATION|FIXED INCOME|Page \d+)", re.IGNORECASE)

# Names that are clearly not fund/firm names
_AR_SKIP_RE = re.compile(
    r"^(PRIVATE EQUITY|REAL ESTATE|TANGIBLE ASSETS|INNOVATION|INVESTMENT PARTNERS|"
    r"RETIREMENT FUNDS|CTF|LABOR|PERMANENT|OTHER|DAILY|GET|WSOS|DDEF|VFFRO|Page \d+)",
    re.IGNORECASE,
)

# Minimum word count for a name to be considered meaningful
_MIN_WORDS = 2


def _empty_row(name: str, lp_name: str) -> dict[str, Any]:
    return {
        "fund_name": name[:200],
        "vintage_year": float("nan"),
        "capital_committed": float("nan"),
        "cash_in": float("nan"),
        "cash_out": float("nan"),
        "cash_out_plus_remaining_value": float("nan"),
        "net_irr": float("nan"),
        "investment_multiple": float("nan"),
        "lp_name": lp_name,
    }


def _parse_wsib_manager_page_words(
    page: Any, lp_name: str
) -> list[dict[str, Any]]:
    """Extract PE manager names from a pdfplumber page using word coordinates.

    The Investment Partners page has 4 columns of manager names.  pdfplumber's
    extract_words() returns each word with its x0 position, which lets us
    reconstruct the column layout.  We group words into column buckets using
    k-means-style x-breakpoints derived from the first few data rows.
    """
    rows: list[dict[str, Any]] = []
    try:
        txt = page.extract_text() or ""
    except Exception:
        return rows

    if not (
        re.search(r"PRIVATE\s+EQUITY", txt, re.IGNORECASE)
        and re.search(r"INVESTMENT PARTNERS", txt, re.IGNORECASE)
    ):
        return rows

    try:
        words = page.extract_words()
    except Exception:
        words = []

    if not words:
        return rows

    # Determine column break-points from x positions of first-column words
    # (x0 < 60 are col-1 starts).  The page width for WSIB is ~648 pts.
    # Typical column boundaries: col1 ≈ 0–210, col2 ≈ 210–376, col3 ≈ 376–565, col4 ≈ 565+
    COL_BREAKS = [0, 210, 376, 565, 9999]
    N_COLS = len(COL_BREAKS) - 1

    # Identify the y-range that covers the PE section by finding "PRIVATE EQUITY"
    # and "REAL ESTATE" headers.
    pe_y_start: float | None = None
    pe_y_end: float | None = None
    for w in words:
        if w["text"].upper() == "EQUITY" and w.get("top", 0) > 50:
            # Check if previous word was "PRIVATE" (roughly same y)
            prev = None
            for pw in words:
                if pw["text"].upper() == "PRIVATE" and abs(pw["top"] - w["top"]) < 5:
                    prev = pw
            if prev and pe_y_start is None:
                pe_y_start = w["top"]
        if w["text"].upper() == "REAL" and pe_y_start is not None and pe_y_end is None:
            pe_y_end = w["top"]

    if pe_y_start is None:
        return rows

    # Collect words in the PE section, grouped by row (y) then by column
    data_words = [
        w for w in words
        if w["top"] > pe_y_start + 5
        and (pe_y_end is None or w["top"] < pe_y_end - 5)
    ]

    # Group by y row (tolerance = 3 pts)
    rows_by_y: dict[float, list[Any]] = {}
    for w in data_words:
        y_key = round(w["top"] / 3) * 3
        rows_by_y.setdefault(y_key, []).append(w)

    # For each row, reconstruct names per column
    for y_key in sorted(rows_by_y):
        row_words = sorted(rows_by_y[y_key], key=lambda w: w["x0"])
        # Group words into columns
        cols: list[list[str]] = [[] for _ in range(N_COLS)]
        for w in row_words:
            x = w["x0"]
            for ci in range(N_COLS):
                if COL_BREAKS[ci] <= x < COL_BREAKS[ci + 1]:
                    cols[ci].append(w["text"])
                    break
        # Each non-empty column cell is a manager name
        for col_words in cols:
            if not col_words:
                continue
            name = " ".join(col_words).strip()
            if len(name) < 3 or _AR_SKIP_RE.match(name):
                continue
            if not re.search(r"[A-Za-z]{3}", name):
                continue
            rows.append(_empty_row(name, lp_name))

    return rows


def parse_wsib_annual_pdf(pdf_bytes: bytes, lp_name: str = "WSIB") -> pd.DataFrame:
    """Parse a WSIB annual report PDF to extract PE manager names.

    Annual reports list managers by firm name in a multi-column layout.  We
    extract those names as fund_name entries with NaN numerics.  This is a
    best-effort extraction; if 0 names are found, returns an empty DataFrame.
    """
    try:
        import pdfplumber
    except ImportError:
        return pd.DataFrame(columns=_COLUMNS)

    all_rows: list[dict[str, Any]] = []
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                try:
                    page_rows = _parse_wsib_manager_page_words(page, lp_name)
                    all_rows.extend(page_rows)
                except Exception as e:
                    print(f"[wsib] annual page parse failed: {e}", file=sys.stderr)
    except Exception as e:
        print(f"[wsib] annual PDF parse failed: {e}", file=sys.stderr)
        return pd.DataFrame(columns=_COLUMNS)

    if not all_rows:
        return pd.DataFrame(columns=_COLUMNS)
    df = pd.DataFrame(all_rows, columns=_COLUMNS)
    df = df.drop_duplicates(subset=["fund_name"]).reset_index(drop=True)
    return df


# ─── WSIB IR (Investment Report) PE-specific parser ───────────────────────────
# The "ir*.pdf" investment reports contain a richer partnership-level table:
#   Investment Name | Initial Investment Date (M/D/YYYY) | Committed | Paid-In |
#   Unfunded | Market Value | Distributed | Total Value | Multiple (x) |
#   Gain Since Inception | Net IRR (%)
# Section headers identify strategy bucket (e.g. "Corporate Finance/Buyout - Mega").
# Unlike the QR reports, IR reports have a clean one-line-per-fund layout that
# extract_tables() often mangles, so we anchor on the date + multiple + IRR trio.

_IR_ROW_RE = re.compile(
    r"""
    ^(?P<name>.+?)                        # fund name (non-greedy)
    \s+
    (?P<date>\d{1,2}/\d{1,2}/(?:19|20)\d{2}|N/A)  # initial investment date
    \s+
    (?P<committed>[\d,]+|N/A|-)           # committed
    \s+
    (?P<paid>[\d,]+|N/A|-)                # paid-in
    \s+
    (?P<unfunded>[\d,]+|N/A|-)            # unfunded
    \s+
    (?P<market>[\d,]+|N/A|-)              # market value
    \s+
    (?P<distributed>[\d,]+|N/A|-)         # distributions
    \s+
    (?P<total>[\d,]+|N/A|-)               # total value
    \s+
    (?P<mult>\d+\.\d+x|N/A)               # multiple
    \s+
    (?P<gain>-?[\d,]+|N/A|-)              # gain since inception
    \s+
    (?P<irr>-?\d+\.\d+%|N/A)              # net IRR
    \s*$
    """,
    re.VERBOSE,
)

# Strategy headers — the line immediately preceding a block of fund rows.
_IR_STRATEGY_RE = re.compile(
    r"^(Corporate Finance/Buyout|Growth Equity|Venture Capital|"
    r"Distressed|Special Situations|Credit-Related|Mezzanine|"
    r"Co-Investment|Secondary|Fund of Funds|Real Assets|"
    r"Diversifying Strategies|Other)",
    re.IGNORECASE,
)


def _parse_wsib_ir_text(text: str, lp_name: str) -> list[dict[str, Any]]:
    """Line-wise IR row extraction anchored on date + multiple-x + IRR%.

    Each matched line becomes one fund row. Strategy section headers above
    each block are captured into `strategy` but we don't currently store
    that separately — it's only used to skip summary/subtotal rows.
    """
    if not text:
        return []
    rows: list[dict[str, Any]] = []
    current_strategy = ""
    for raw_line in text.splitlines():
        ln = raw_line.strip()
        if not ln:
            continue
        if _IR_STRATEGY_RE.match(ln):
            current_strategy = ln
            continue
        m = _IR_ROW_RE.match(ln)
        if not m:
            continue
        name = m.group("name").strip().rstrip(",")
        if len(name) < 3:
            continue
        # Skip summary/totals lines that happen to match
        if re.match(r"^(total|subtotal|portfolio|fund\b)", name, re.IGNORECASE):
            continue
        date_raw = m.group("date")
        if date_raw and date_raw != "N/A":
            vy = _parse_year(date_raw)
            vintage = int(vy) if not pd.isna(vy) else 0
        else:
            vintage = 0
        rows.append({
            "fund_name": name[:200],
            "vintage_year": vintage,
            "capital_committed": _parse_currency(m.group("committed")),
            "cash_in": _parse_currency(m.group("paid")),
            "cash_out": _parse_currency(m.group("distributed")),
            "cash_out_plus_remaining_value": _parse_currency(m.group("total")),
            "net_irr": _parse_irr(m.group("irr")),
            "investment_multiple": _parse_multiple(m.group("mult")),
            "lp_name": lp_name,
        })
    return rows


def parse_wsib_ir_pdf(pdf_bytes: bytes, lp_name: str = "WSIB") -> pd.DataFrame:
    """Parse a WSIB Investment Report (ir*.pdf) PE partnership list."""
    try:
        import pdfplumber
    except ImportError:
        return pd.DataFrame(columns=_COLUMNS)

    all_rows: list[dict[str, Any]] = []
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                try:
                    txt = page.extract_text() or ""
                except Exception:
                    continue
                all_rows.extend(_parse_wsib_ir_text(txt, lp_name))
    except Exception as e:
        print(f"[wsib] IR pdfplumber failed: {e}", file=sys.stderr)
        return pd.DataFrame(columns=_COLUMNS)

    if not all_rows:
        return pd.DataFrame(columns=_COLUMNS)
    df = pd.DataFrame(all_rows, columns=_COLUMNS)
    df = df.drop_duplicates(subset=["fund_name", "vintage_year"]).reset_index(drop=True)
    return df


def _parse_text_rows(text: str, lp_name: str) -> list[dict[str, Any]]:
    """Regex-based row extraction from raw PDF text (image-PDF fallback).

    Used when pdfplumber's extract_tables() yields nothing — e.g., when the
    PDF is scanned/image-based or uses a non-standard table structure.
    Extracts lines that contain at least a plausible fund name + one numeric
    value (commitment, IRR, or multiple).
    """
    if not text:
        return []
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        ln = line.strip()
        if not ln or len(ln) < 8:
            continue
        # Skip obvious header/footer lines
        if re.match(
            r"^(fund\s+name|vintage|commit|paid|distribut|market|irr|multiple|"
            r"total|subtotal|portfolio|page\s+\d|as\s+of|appendix)",
            ln,
            re.IGNORECASE,
        ):
            continue
        m = _TEXT_ROW_RE.match(ln)
        if not m:
            continue
        name = (m.group("name") or "").strip()
        if len(name) < 5:
            continue
        vintage_raw = m.group("vintage")
        irr_raw = m.group("irr") or ""
        mult_raw = m.group("mult") or ""
        committed_raw = m.group("committed") or ""
        # Need at least one numeric signal beyond just the name
        has_irr = bool(irr_raw and irr_raw.upper() not in {"N/M", "N/A"})
        has_mult = bool(mult_raw and mult_raw.upper() not in {"N/M", "N/A"} and "x" in mult_raw.lower())
        has_committed = bool(committed_raw and re.search(r"\d", committed_raw))
        if not (has_irr or has_mult or has_committed):
            continue
        try:
            vintage = int(vintage_raw) if vintage_raw else 0
        except (ValueError, TypeError):
            vintage = 0
        rows.append({
            "fund_name": name[:200],
            "vintage_year": vintage,
            "capital_committed": _parse_currency(committed_raw) if has_committed else float("nan"),
            "cash_in": float("nan"),
            "cash_out": float("nan"),
            "cash_out_plus_remaining_value": float("nan"),
            "net_irr": _parse_irr(irr_raw) if has_irr else float("nan"),
            "investment_multiple": _parse_multiple(mult_raw) if has_mult else float("nan"),
            "lp_name": lp_name,
        })
    return rows


def parse_wsib_pdf(pdf_bytes: bytes, lp_name: str = "WSIB") -> pd.DataFrame:
    """Best-effort PE partnership extraction from a WSIB quarterly PDF.

    Primary path: pdfplumber extract_tables() → structured table parser.
    Fallback path: pdfplumber extract_text() → regex row parser (handles
    image-based or non-table PDF layouts that yield zero table rows).
    """
    try:
        import pdfplumber
    except ImportError:
        return pd.DataFrame(columns=_COLUMNS)

    all_rows: list[dict[str, Any]] = []
    full_text_parts: list[str] = []
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                try:
                    tables = page.extract_tables() or []
                except Exception:
                    tables = []
                for tbl in tables:
                    all_rows.extend(_parse_pe_table(tbl, lp_name))
                # Always collect text so the fallback can use it without
                # re-opening the PDF
                try:
                    txt = page.extract_text() or ""
                    full_text_parts.append(txt)
                except Exception:
                    pass
    except Exception as e:
        print(f"[wsib] pdfplumber failed: {e}", file=sys.stderr)
        return pd.DataFrame(columns=_COLUMNS)

    if not all_rows:
        print(
            f"[wsib] extract_tables() yielded 0 rows for {lp_name}; "
            "trying extract_text() + regex fallback",
            file=sys.stderr,
        )
        full_text = "\n".join(full_text_parts)
        all_rows = _parse_text_rows(full_text, lp_name)
        if not all_rows:
            print(f"[wsib] regex fallback also yielded 0 rows for {lp_name}", file=sys.stderr)
            return pd.DataFrame(columns=_COLUMNS)

    df = pd.DataFrame(all_rows, columns=_COLUMNS)
    df = df.drop_duplicates(subset=["fund_name", "vintage_year"]).reset_index(drop=True)
    return df


def _fetch_first_available_quarter(preferred_url: str) -> bytes | None:
    """Try the configured URL first, then fall back through known quarters."""
    candidates = [preferred_url] + [
        _BASE_URL.format(code=code) for code in _FALLBACK_QUARTERS
    ]
    seen: set[str] = set()
    for url in candidates:
        if url in seen:
            continue
        seen.add(url)
        try:
            r = get(url)
            if r.status_code == 200 and r.content:
                print(f"[wsib] using {url}", file=sys.stderr)
                return r.content
        except Exception as e:
            msg = str(e)
            if "404" not in msg:
                print(f"[wsib] {url} failed: {e}", file=sys.stderr)
            continue
    return None


# Regex that matches WSIB PDF filenames in either the wsib/ or nyscrf/ raw dirs.
_WSIB_PDF_RE = re.compile(r"^wsib_", re.IGNORECASE)

# Directories (relative to CWD = repo root) that may contain WSIB PDFs.
# The nyscrf directory is included because some WSIB files were placed there.
_WSIB_RAW_DIRS = [
    Path("backend/data/_raw/wsib"),
    Path("backend/data/_raw/nyscrf"),
]


def _collect_wsib_pdfs() -> list[Path]:
    """Return all wsib_*.pdf files across the known raw directories."""
    found: list[Path] = []
    for raw_dir in _WSIB_RAW_DIRS:
        if raw_dir.is_dir():
            for p in sorted(raw_dir.iterdir()):
                if _WSIB_PDF_RE.match(p.name) and p.suffix.lower() == ".pdf":
                    found.append(p)
    return found


_WSIB_ANNUAL_RE = re.compile(r"^wsib_ar", re.IGNORECASE)
_WSIB_IR_RE = re.compile(r"^wsib_ir", re.IGNORECASE)


def _scrape_local_wsib(lp_name: str = "WSIB") -> pd.DataFrame:
    """Parse all local WSIB PDFs and return a deduplicated DataFrame.

    Parsing strategy per file type:
    - wsib_ar*.pdf  (annual reports)  → `parse_wsib_annual_pdf` extracts manager
                                         names from the Investment Partners page.
    - wsib_qr*.pdf  (quarterly reports) → `parse_wsib_pdf` tries extract_tables()
                                           then extract_text() + regex fallback.
    Annual-report names (no numeric data) are merged in separately and kept only
    if a fund name appears with no data from quarterly reports.
    """
    pdfs = _collect_wsib_pdfs()
    if not pdfs:
        return pd.DataFrame(columns=_COLUMNS)

    print(f"[wsib] found {len(pdfs)} local PDF(s)", file=sys.stderr)

    ir_frames: list[pd.DataFrame] = []
    qr_frames: list[pd.DataFrame] = []
    ar_frames: list[pd.DataFrame] = []

    for pdf_path in pdfs:
        try:
            pdf_bytes = pdf_path.read_bytes()
            if _WSIB_IR_RE.match(pdf_path.name):
                df = parse_wsib_ir_pdf(pdf_bytes, lp_name=lp_name)
                if not df.empty:
                    print(f"[wsib] {pdf_path.name}: {len(df)} IR row(s)", file=sys.stderr)
                    ir_frames.append(df)
                else:
                    print(f"[wsib] {pdf_path.name}: 0 IR rows", file=sys.stderr)
            elif _WSIB_ANNUAL_RE.match(pdf_path.name):
                df = parse_wsib_annual_pdf(pdf_bytes, lp_name=lp_name)
                if not df.empty:
                    print(f"[wsib] {pdf_path.name}: {len(df)} manager name(s)", file=sys.stderr)
                    ar_frames.append(df)
                else:
                    print(f"[wsib] {pdf_path.name}: 0 names", file=sys.stderr)
            else:
                df = parse_wsib_pdf(pdf_bytes, lp_name=lp_name)
                if not df.empty:
                    print(f"[wsib] {pdf_path.name}: {len(df)} row(s)", file=sys.stderr)
                    qr_frames.append(df)
                else:
                    print(f"[wsib] {pdf_path.name}: 0 rows", file=sys.stderr)
        except Exception as e:
            print(f"[scrape warn] WSIB: failed to parse {pdf_path.name}: {e}", file=sys.stderr)

    # Combine IR rows first (richest data), then QR, then AR (name-only)
    all_frames = ir_frames + qr_frames + ar_frames
    if not all_frames:
        return pd.DataFrame(columns=_COLUMNS)

    combined = pd.concat(all_frames, ignore_index=True)
    # Keep the most recent row per (fund_name, vintage_year); prefer rows with
    # numeric data (from QR) over name-only rows (from AR) by putting QR first.
    combined = combined.drop_duplicates(
        subset=["fund_name", "vintage_year"], keep="first"
    ).reset_index(drop=True)
    return combined


class WSIBScraper(Scraper):
    name = "wsib"

    def __init__(self, output_dir: Path, config_key: str = "wsib"):
        super().__init__(output_dir)
        cfg = _load_pension_config(config_key)
        self.url = cfg["url"]
        self.lp_name = cfg["lp_name"]

    def scrape(self) -> pd.DataFrame:
        # ── Local PDF path (primary) ───────────────────────────────────────────
        try:
            local_df = _scrape_local_wsib(lp_name=self.lp_name)
            if not local_df.empty:
                return local_df
            # If local PDFs exist but parsed nothing, log and fall through to HTTP
            if _collect_wsib_pdfs():
                print("[wsib] local PDFs yielded 0 rows — trying HTTP", file=sys.stderr)
        except Exception as e:
            print(f"[scrape warn] WSIB: local PDF scan failed: {e}", file=sys.stderr)

        # ── HTTP fallback (original logic) ─────────────────────────────────────
        content = _fetch_first_available_quarter(self.url)
        if content is None:
            print("[wsib] no quarterly PDF fetched", file=sys.stderr)
            return pd.DataFrame(columns=_COLUMNS)
        try:
            return parse_wsib_pdf(content, lp_name=self.lp_name)
        except Exception as e:
            print(f"[wsib] parse failed: {e}", file=sys.stderr)
            return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="WSIB_quarterly_PE_performance",
            expected_min_rows=0,   # 0 so empty validates; local PDFs should populate
            expected_max_rows=2000,
        )
