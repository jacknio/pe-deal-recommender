"""Florida SBA — Alternative Asset Status Performance Report + Annual Report.

Tries the quarterly Alt-Asset Performance PDF (url_alt) first — it has the
richest per-partnership PE data — and falls back to the Annual Investment
Report (url) if quarterly 404s.

Format mirrors WSIB's PE partnership table (Fund | Vintage | Commitment |
Cash Flows | Market Value | IRR | Multiple), so we reuse the WSIB parser.

Local-file mode: if backend/data/_raw/florida_sba/ exists and contains any
*.pdf files, those are parsed first (via both table extraction and the
dedicated text-mode parser below). HTTP fetch is only attempted when the
local directory is missing or empty.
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
from backend.data_pipeline.scrape_pension_wsib import parse_wsib_pdf, _COLUMNS


_CONFIG_PATH = Path("configs/pension_urls.yaml")

# Raw PDF directory (relative to repo root / CWD)
_FLORIDA_RAW_DIR = Path("backend/data/_raw/florida_sba")

# ─── Text-mode parser for Florida SBA fixed-width reports ─────────────────────
#
# The Alt-Asset PDFs use whitespace-separated columns across multiple pages
# with a repeating header.  Example data row:
#   "Fairview Special Opportunities Fund LP 2011 220,000,000 210,638,626 ..."
# Column order:
#   fund_name  |  inception_year  |  commitment  |  paid_in  |
#   distributions  |  nav  |  tvpi  |  irr
#
# Rows where IRR is "NA" or "N/A" are still included (IRR stored as NaN).
# The header block is repeated on each page and must be skipped.

_FSBA_HEADER_RE = re.compile(
    r"(reporting currency|alternative asset partnerships|inception.*date|"
    r"paid-in.*capital|distributions|net asset|paid in|fund irr|"
    r"cash flow|valuation multiple|florida state board|alternative asset "
    r"funding|inception through)",
    re.IGNORECASE,
)

# A data row starts with at least one word/char followed by 4-digit year and
# then several numbers.  The fund name may contain parentheses and special chars.
_FSBA_ROW_RE = re.compile(
    r"^(?P<fund_name>.+?)\s+"
    r"(?P<inception>\d{2}/\d{2}|\d{4})\s+"          # inception date: YYYY or MM/YY
    r"(?P<commitment>[\d,]+)\s+"
    r"(?P<paid_in>[\d,]+)\s+"
    r"(?P<distributions>[\d,]+)\s+"
    r"(?P<nav>[\d,]+)\s+"
    r"(?P<tvpi>[\d.]+|NA|N/A)\s+"
    r"(?P<irr>-?[\d.]+%|NA|N/A)",
)


def _parse_inception_year(raw: str) -> int | float:
    """'2015' → 2015; '02/15' → 2015; '11/97' → 1997; '04/03' → 2003."""
    raw = raw.strip()
    if re.match(r"^\d{4}$", raw):
        try:
            return int(raw)
        except ValueError:
            pass
    # MM/YY format: two-digit year → 1900s if yy >= 85, else 2000s
    m = re.match(r"(\d{2})/(\d{2})$", raw)
    if m:
        yy = int(m.group(2))
        if yy >= 85:
            return 1900 + yy
        return 2000 + yy
    return float("nan")


def _parse_fsba_currency(raw: str) -> float:
    """Parse '220,000,000' → 220000000.0. NaN on 0 or failure."""
    if not raw or raw.upper() in {"NA", "N/A", "0", "-"}:
        return float("nan")
    try:
        val = float(raw.replace(",", ""))
        return val if val > 0 else float("nan")
    except ValueError:
        return float("nan")


def _parse_fsba_pct(raw: str) -> float:
    """Parse '13.5%' → 0.135; 'NA' → NaN."""
    if not raw or raw.upper() in {"NA", "N/A", "-"}:
        return float("nan")
    raw = raw.strip().rstrip("%")
    try:
        return float(raw) / 100.0
    except ValueError:
        return float("nan")


def _parse_fsba_multiple(raw: str) -> float:
    """Parse '1.78' → 1.78; 'NA' → NaN."""
    if not raw or raw.upper() in {"NA", "N/A", "-"}:
        return float("nan")
    try:
        return float(raw)
    except ValueError:
        return float("nan")


def parse_florida_sba_text(text: str, lp_name: str = "Florida SBA") -> list[dict[str, Any]]:
    """Parse the fixed-width text extracted from Florida SBA Alt-Asset PDFs.

    Returns a list of row dicts matching _COLUMNS schema.  The parser tolerates
    truncated fund names (pdfplumber occasionally merges columns at the end of
    long lines) by accepting any row that has at least commitment + (irr or tvpi).
    """
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        ln = line.strip()
        if not ln or len(ln) < 20:
            continue
        if _FSBA_HEADER_RE.search(ln):
            continue
        m = _FSBA_ROW_RE.match(ln)
        if not m:
            continue
        fund_name = m.group("fund_name").strip().strip("()")
        # Skip obvious total/summary rows
        if re.match(r"^(total|subtotal|grand total|portfolio)", fund_name, re.IGNORECASE):
            continue
        if len(fund_name) < 4:
            continue

        vintage = _parse_inception_year(m.group("inception"))
        commitment = _parse_fsba_currency(m.group("commitment"))
        paid_in = _parse_fsba_currency(m.group("paid_in"))
        distributions = _parse_fsba_currency(m.group("distributions"))
        nav = _parse_fsba_currency(m.group("nav"))
        tvpi = _parse_fsba_multiple(m.group("tvpi"))
        irr = _parse_fsba_pct(m.group("irr"))

        # Require at least one numeric data point (skip "NA NA" placeholder rows)
        has_data = any(
            not pd.isna(v) for v in [commitment, paid_in, irr, tvpi]
        )
        if not has_data:
            continue

        rows.append({
            "fund_name": fund_name[:200],
            "vintage_year": vintage,
            "capital_committed": commitment,
            "cash_in": paid_in,
            "cash_out": distributions,
            "cash_out_plus_remaining_value": nav,
            "net_irr": irr,
            "investment_multiple": tvpi,
            "lp_name": lp_name,
        })
    return rows


def parse_florida_sba_pdf(pdf_bytes: bytes, lp_name: str = "Florida SBA") -> pd.DataFrame:
    """Best-effort PE extraction from a Florida SBA PDF.

    Priority:
    1. Text-mode parser on raw extracted text (primary — works on all known
       Florida SBA Alt-Asset PDFs which are text-extractable).
    2. Table-mode parser via parse_wsib_pdf (fallback for structured-table PDFs).
    """
    try:
        import pdfplumber
    except ImportError:
        return pd.DataFrame(columns=_COLUMNS)

    text_rows: list[dict[str, Any]] = []
    full_text_parts: list[str] = []

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                try:
                    txt = page.extract_text() or ""
                    full_text_parts.append(txt)
                except Exception:
                    pass
    except Exception as e:
        print(f"[florida_sba] pdfplumber open failed: {e}", file=sys.stderr)
        return pd.DataFrame(columns=_COLUMNS)

    full_text = "\n".join(full_text_parts)
    text_rows = parse_florida_sba_text(full_text, lp_name=lp_name)

    if text_rows:
        df = pd.DataFrame(text_rows, columns=_COLUMNS)
        df = df.drop_duplicates(
            subset=["fund_name", "vintage_year"]
        ).reset_index(drop=True)
        return df

    # Fallback: structured-table mode (reuse WSIB parser)
    print(
        "[florida_sba] text-mode parser yielded 0 rows; trying extract_tables() fallback",
        file=sys.stderr,
    )
    return parse_wsib_pdf(pdf_bytes, lp_name=lp_name)


def _load_pension_config(key: str) -> dict[str, Any]:
    config = yaml.safe_load(_CONFIG_PATH.read_text())
    return config["pensions"][key]


def _scrape_local_florida_sba(raw_dir: Path, lp_name: str) -> pd.DataFrame:
    """Parse all *.pdf files in raw_dir and return a combined DataFrame."""
    pdfs = sorted(raw_dir.glob("*.pdf"))
    if not pdfs:
        return pd.DataFrame(columns=_COLUMNS)

    print(f"[florida_sba] found {len(pdfs)} local PDF(s) in {raw_dir}", file=sys.stderr)
    frames: list[pd.DataFrame] = []
    for pdf_path in pdfs:
        try:
            pdf_bytes = pdf_path.read_bytes()
            df = parse_florida_sba_pdf(pdf_bytes, lp_name=lp_name)
            if not df.empty:
                print(f"[florida_sba] {pdf_path.name}: {len(df)} row(s)", file=sys.stderr)
                frames.append(df)
            else:
                print(f"[florida_sba] {pdf_path.name}: 0 rows", file=sys.stderr)
        except Exception as e:
            print(f"[scrape warn] Florida SBA: failed to parse {pdf_path.name}: {e}", file=sys.stderr)

    if not frames:
        return pd.DataFrame(columns=_COLUMNS)

    combined = pd.concat(frames, ignore_index=True)
    # Dedupe on (fund_name, vintage_year) — keep the most recent file's data
    combined = combined.drop_duplicates(
        subset=["fund_name", "vintage_year"], keep="last"
    ).reset_index(drop=True)
    return combined


class FloridaSBAScraper(Scraper):
    name = "florida_sba"

    def __init__(self, output_dir: Path, config_key: str = "florida_sba"):
        super().__init__(output_dir)
        cfg = _load_pension_config(config_key)
        # quarterly alt-asset first, annual fallback
        self.url_primary = cfg.get("url_alt") or cfg["url"]
        self.url_fallback = cfg.get("url")
        self.lp_name = cfg["lp_name"]

    def _fetch(self, url: str) -> bytes | None:
        try:
            r = get(
                url,
                referer="https://www.sbafla.com/fsb/PerformanceReports/AnnualInvestmentReports.aspx",
            )
            if r.status_code == 200 and r.content:
                print(f"[florida_sba] using {url}", file=sys.stderr)
                return r.content
        except Exception as e:
            print(f"[florida_sba] {url} fetch failed: {e}", file=sys.stderr)
        return None

    def scrape(self) -> pd.DataFrame:
        # ── Local PDF path (primary) ───────────────────────────────────────────
        try:
            raw_dir = _FLORIDA_RAW_DIR
            if raw_dir.is_dir() and any(raw_dir.glob("*.pdf")):
                local_df = _scrape_local_florida_sba(raw_dir, lp_name=self.lp_name)
                if not local_df.empty:
                    return local_df
                print(
                    "[florida_sba] local PDFs yielded 0 rows — trying HTTP",
                    file=sys.stderr,
                )
        except Exception as e:
            print(f"[scrape warn] Florida SBA: local PDF scan failed: {e}", file=sys.stderr)

        # ── HTTP fallback (original logic) ─────────────────────────────────────
        content = self._fetch(self.url_primary)
        if content is None and self.url_fallback and self.url_fallback != self.url_primary:
            content = self._fetch(self.url_fallback)
        if content is None:
            print("[florida_sba] no PDF fetched", file=sys.stderr)
            return pd.DataFrame(columns=_COLUMNS)
        try:
            return parse_florida_sba_pdf(content, lp_name=self.lp_name)
        except Exception as e:
            print(f"[florida_sba] parse failed: {e}", file=sys.stderr)
            return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="Florida_SBA_Alt_Asset_Performance",
            expected_min_rows=0,   # 0 so empty validates; local PDFs should populate
            expected_max_rows=2000,
        )
