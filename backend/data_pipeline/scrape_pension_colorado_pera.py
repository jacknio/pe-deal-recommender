"""Colorado PERA private equity holdings scraper.

Fetches the annual Private Equity Holdings PDF from copera.org which lists
fund-level data (vintage year, capital committed, net IRR, multiple) as of
December 31 each year.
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

_LP_NAME = "Colorado PERA"


def _parse_currency_millions(raw: str) -> float:
    """'$150.0' or '150.0' interpreted as millions → 150_000_000.0."""
    if raw is None:
        return float("nan")
    s = re.sub(r"[\$,\s]", "", str(raw))
    if not s or s.upper() in {"N/A", "N/M", "-", ""}:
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


def _parse_currency_dollars(raw: str) -> float:
    """'5,000,000' → 5_000_000.0 (already absolute dollars, no millions multiplier)."""
    if raw is None:
        return float("nan")
    s = re.sub(r"[\$,\s]", "", str(raw))
    if not s or s.upper() in {"N/A", "N/M", "-", ""}:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _extract_rows_from_table(table: list[list[str]]) -> list[dict[str, Any]]:
    """Parse Colorado PERA PE holdings table rows (skip header, skip totals).

    2024 PDF columns: Vintage Year | Investment | Capital Committed |
    Capital Contributed | Capital Distributed | Since-Inception IRR %
    (amounts are absolute dollars, not $M).
    """
    rows: list[dict[str, Any]] = []
    for r in table[1:]:  # skip header
        if len(r) < 3:
            continue
        try:
            vintage = int(str(r[0]).strip())
        except (ValueError, TypeError):
            continue
        name = (r[1] or "").strip() if len(r) > 1 else ""
        if not name or re.match(r"^(total|subtotal|portfolio|private equity)", name, re.I):
            continue
        if "\n" in name or "\r" in name or len(name) > 120:
            continue
        committed = _parse_currency_dollars(r[2]) if len(r) > 2 else float("nan")
        contributed = _parse_currency_dollars(r[3]) if len(r) > 3 else float("nan")
        distributed = _parse_currency_dollars(r[4]) if len(r) > 4 else float("nan")
        net_irr = _parse_irr(r[5]) if len(r) > 5 else float("nan")
        rows.append({
            "fund_name": name[:200],
            "vintage_year": vintage,
            "capital_committed": committed,
            "cash_in": contributed,
            "cash_out": distributed,
            "cash_out_plus_remaining_value": float("nan"),
            "net_irr": net_irr,
            "investment_multiple": float("nan"),
            "lp_name": _LP_NAME,
        })
    return rows


def parse_colorado_pera_pdf(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Parse Colorado PERA PE Holdings PDF using pdfplumber table extraction."""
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
        print(f"[colorado_pera] pdfplumber failed: {e}", file=sys.stderr)
        return []

    rows: list[dict[str, Any]] = []
    for tbl in all_tables:
        if not tbl or len(tbl[0]) < 4:
            continue
        header_joined = " ".join((c or "").lower() for c in tbl[0])
        if "vintage" not in header_joined and "partnership" not in header_joined and "investment" not in header_joined:
            continue
        rows.extend(_extract_rows_from_table(tbl))
    return rows


class ColoradoPERAScraper(Scraper):
    name = "colorado_pera"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/colorado_pera")

    def scrape(self) -> pd.DataFrame:
        cfg = yaml.safe_load(_CONFIG_PATH.read_text())["pensions"]["colorado_pera"]
        if self._RAW_SUBDIR.is_dir():
            for pdf in sorted(self._RAW_SUBDIR.glob("*.pdf")):
                try:
                    rows = parse_colorado_pera_pdf(pdf.read_bytes())
                    if rows:
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(f"[colorado_pera] local parse failed for {pdf.name}: {e}", file=sys.stderr)
        try:
            r = get(cfg["url"])
            rows = parse_colorado_pera_pdf(r.content)
            if rows:
                return pd.DataFrame(rows, columns=_COLUMNS)
        except Exception as e:
            print(f"[colorado_pera] HTTP fetch failed: {e}", file=sys.stderr)
        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="Colorado_PERA_PE_Holdings_PDF",
            expected_min_rows=0,
            expected_max_rows=500,
        )
