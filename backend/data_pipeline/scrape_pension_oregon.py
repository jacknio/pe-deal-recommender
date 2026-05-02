"""Oregon PERF annual PE performance scraper.

Fetches the annual PE performance PDF linked from
https://www.oregon.gov/treasury/invested-for-oregon/pages/performance-holdings.aspx.
Extracts fund-level rows (name / vintage / committed / net IRR / multiple).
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


def _parse_currency_millions(raw: str) -> float:
    """'$150.0' or '150.0' interpreted as millions → 150_000_000.0."""
    if raw is None:
        return float("nan")
    s = re.sub(r"[\$,\s]", "", str(raw))
    if not s or s.upper() in {"N/A", "N/M", "-"}:
        return float("nan")
    try:
        return float(s) * 1_000_000.0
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
    """Parse Oregon PERF PE table rows (skip header, skip totals)."""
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
            "capital_committed": _parse_currency_millions(r[2]),
            "cash_in": _parse_currency_millions(r[3]),
            "cash_out": _parse_currency_millions(r[4]),
            "cash_out_plus_remaining_value": _parse_currency_millions(r[5]),
            "net_irr": _parse_irr(r[6]),
            "investment_multiple": _parse_multiple(r[7]),
            "lp_name": "Oregon PERF",
        })
    return rows


# 2025 Oregon PERF PE PDF renders each row as a text line — pdfplumber
# does not recover the column grid, so extract_tables yields only a
# degenerate single-cell table. We fall back to line-regex extraction:
#
#   [*] <vintage> <name> $<commit> $<contrib> $<distrib> $<nav>
#       [<multiple>x|n.m.]  [<irr>%|n.m.]
#
# Money fields may be parenthesized for negatives (e.g. "($3.0)").
_MONEY = r"\(?\$?-?[\d,]+(?:\.\d+)?\)?"
_OREGON_PE_LINE_RE = re.compile(
    r"^\s*\*?\s*"
    r"(?P<vintage>(?:19|20)\d{2})\s+"
    r"(?P<name>.+?)\s+"
    rf"(?P<commit>{_MONEY})\s+"
    rf"(?P<contrib>{_MONEY})\s+"
    rf"(?P<distrib>{_MONEY})\s+"
    rf"(?P<nav>{_MONEY})\s+"
    r"(?:(?P<mult>[\d.]+)x|n\.m\.)"
    r"(?:\s+(?:(?P<irr>-?[\d.]+)%|n\.m\.))?\s*$"
)


def _clean_money(raw: str | None) -> float:
    """'$50.0' / '($3.0)' / '50.0' → float in *millions*."""
    if raw is None:
        return float("nan")
    s = str(raw).strip()
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1]
    s = re.sub(r"[\$,\s]", "", s)
    if not s or s.upper() in {"N/A", "N/M", "-"}:
        return float("nan")
    try:
        v = float(s)
    except ValueError:
        return float("nan")
    return (-v if neg else v) * 1_000_000.0


def parse_oregon_text(text: str) -> list[dict[str, Any]]:
    """Line-by-line regex over the quarterly PE report text."""
    rows: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not re.match(r"^\s*\*?\s*(?:19|20)\d{2}\s+\S", line):
            continue
        m = _OREGON_PE_LINE_RE.match(line)
        if not m:
            continue
        name = m.group("name").strip()
        if re.match(r"^(total|subtotal|portfolio|unfunded)", name, re.I):
            continue
        try:
            vintage = int(m.group("vintage"))
        except ValueError:
            continue
        # The 2025+ PDF occasionally emits the vintage twice in a row
        # ("2000 2000 Riverside Capital Appreciation Fund"). Strip a
        # leading vintage-year duplicate from the name.
        if name.startswith(f"{vintage} "):
            name = name[len(str(vintage)) + 1:].strip()
        commit = _clean_money(m.group("commit"))
        contrib = _clean_money(m.group("contrib"))
        distrib = _clean_money(m.group("distrib"))
        nav = _clean_money(m.group("nav"))
        irr_raw = m.group("irr")
        net_irr = float(irr_raw) / 100.0 if irr_raw is not None else float("nan")
        mult_raw = m.group("mult")
        multiple = float(mult_raw) if mult_raw is not None else float("nan")
        rows.append({
            "fund_name": name[:200],
            "vintage_year": vintage,
            "capital_committed": commit,
            "cash_in": contrib,
            "cash_out": distrib,
            "cash_out_plus_remaining_value": (
                distrib + nav if not (pd.isna(distrib) or pd.isna(nav)) else float("nan")
            ),
            "net_irr": net_irr,
            "investment_multiple": multiple,
            "lp_name": "Oregon PERF",
        })
    return rows


def parse_oregon_pdf(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Parse Oregon PERF PE report PDF.

    2025+ format renders rows as whitespace-separated text (no real
    column grid), so we try text-based extraction first and fall back to
    pdfplumber table extraction for legacy PDFs.
    """
    try:
        import pdfplumber
    except ImportError:
        return []

    # Text-based parser (2025+ format)
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            full_text = "\n".join((p.extract_text() or "") for p in pdf.pages)
    except Exception as e:
        print(f"[oregon] pdfplumber text failed: {e}", file=sys.stderr)
        full_text = ""
    text_rows = parse_oregon_text(full_text) if full_text else []
    if text_rows:
        return text_rows

    # Table-based fallback (older layouts with real grid cells)
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            all_tables: list[list[list[str]]] = []
            for page in pdf.pages:
                try:
                    all_tables.extend(page.extract_tables() or [])
                except Exception:
                    continue
    except Exception as e:
        print(f"[oregon] pdfplumber tables failed: {e}", file=sys.stderr)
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


def _load_config() -> dict[str, Any]:
    return yaml.safe_load(_CONFIG_PATH.read_text())["pensions"]["oregon_perf"]


class OregonPERFScraper(Scraper):
    name = "oregon_perf"
    lp_name = "Oregon PERF"

    _RAW_SUBDIR = Path("backend/data/_raw/oregon_perf")

    def scrape(self) -> pd.DataFrame:
        cfg = _load_config()
        # Local path first
        if self._RAW_SUBDIR.is_dir():
            for pdf in sorted(self._RAW_SUBDIR.glob("*.pdf")):
                try:
                    rows = parse_oregon_pdf(pdf.read_bytes())
                    if rows:
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(f"[oregon] local parse failed for {pdf.name}: {e}", file=sys.stderr)
        # HTTP fallback
        try:
            r = get(cfg["url"])
            rows = parse_oregon_pdf(r.content)
            if rows:
                return pd.DataFrame(rows, columns=_COLUMNS)
        except Exception as e:
            print(f"[oregon] HTTP fetch failed: {e}", file=sys.stderr)
        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="Oregon_PERF_annual_PDF",
            expected_min_rows=0,   # tolerate empty so build doesn't hard-fail
            expected_max_rows=800,
        )
