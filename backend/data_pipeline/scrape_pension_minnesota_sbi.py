"""Minnesota State Board of Investment (SBI) private markets scraper.

Fetches the quarterly Private Markets Investments Asset Listing PDF from msbi.us
which contains fund-level data: fund name, vintage year, commitment, contributions,
distributions, market value, IRR, and investment multiple.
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

_LP_NAME = "Minnesota SBI"


def _parse_currency(raw: str) -> float:
    """'27,536,937,235' → 27_536_937_235.0 (already absolute dollars)."""
    if raw is None:
        return float("nan")
    s = re.sub(r"[\$,\s]", "", str(raw))
    if not s or s.upper() in {"N/A", "N/M", "-", ""}:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _parse_currency_millions(raw: str) -> float:
    """Interprets values in millions → raw USD. '$150.0' → 150_000_000.0."""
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


def _extract_rows_from_table(table: list[list[str]]) -> list[dict[str, Any]]:
    """Parse Minnesota SBI private markets asset listing table.

    Expected columns: Fund Name | Vintage | Commitment ($M) | Contributions ($M) |
    Distributions ($M) | Market Value ($M) | IRR (%) | Multiple (TVPI)
    """
    rows: list[dict[str, Any]] = []
    for r in table[1:]:  # skip header
        if len(r) < 4:
            continue
        name = (r[0] or "").strip()
        if not name or re.match(r"^(total|subtotal|private equity|private credit|real asset)", name, re.I):
            continue
        try:
            vintage = int(str(r[1]).strip())
        except (ValueError, TypeError):
            continue
        committed = _parse_currency_millions(r[2]) if len(r) > 2 else float("nan")
        cash_in = _parse_currency_millions(r[3]) if len(r) > 3 else float("nan")
        cash_out = _parse_currency_millions(r[4]) if len(r) > 4 else float("nan")
        nav = _parse_currency_millions(r[5]) if len(r) > 5 else float("nan")
        cash_out_plus_rv = (
            cash_out + nav
            if not (pd.isna(cash_out) or pd.isna(nav))
            else float("nan")
        )
        net_irr = _parse_irr(r[6]) if len(r) > 6 else float("nan")
        multiple = _parse_multiple(r[7]) if len(r) > 7 else float("nan")
        rows.append({
            "fund_name": name[:200],
            "vintage_year": vintage,
            "capital_committed": committed,
            "cash_in": cash_in,
            "cash_out": cash_out,
            "cash_out_plus_remaining_value": cash_out_plus_rv,
            "net_irr": net_irr,
            "investment_multiple": multiple,
            "lp_name": _LP_NAME,
        })
    return rows


# 2025 PDF format: fund rows are text lines ending with vintage year.
# Pattern: <fund name> <committed> <contrib> <distrib> <remaining> <nav> <mult> <irr> <vintage>
# Vintage year filter limits to 1980-2030 to avoid false positives on random integers.
_MN_SBI_FUND_LINE_RE = re.compile(
    r"^(?P<name>.+?)\s+"
    r"(?P<committed>-?[\d,]+)\s+(?P<contrib>-?[\d,]+)\s+(?P<distrib>-?[\d,]+)\s+"
    r"(?P<remaining>-?[\d,]+)\s+(?P<nav>-?[\d,]+)\s+"
    r"(?:(?P<mult>-?[\d.]+)\s+(?P<irr>-?[\d.]+)\s+)?"
    r"(?P<vintage>(?:19|20)\d{2})\s*$"
)

# Minnesota SBI groups the report into asset-class sections. Only keep PE.
_MN_SBI_PE_HEADERS = ("Private Equity", "Venture Capital", "Growth Equity", "Buyouts")
_MN_SBI_NON_PE_HEADERS = (
    "Private Credit", "Private Debt", "Real Estate", "Real Assets",
    "Infrastructure", "Natural Resources", "Timber",
)


def parse_minnesota_sbi_pdf(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Parse Minnesota SBI Private Markets Asset Listing PDF (text-based)."""
    try:
        import pdfplumber
    except ImportError:
        return []
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            full_text = "\n".join((p.extract_text() or "") for p in pdf.pages)
    except Exception as e:
        print(f"[minnesota_sbi] pdfplumber failed: {e}", file=sys.stderr)
        return []

    rows: list[dict[str, Any]] = []
    in_pe_section = False
    for raw in full_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        # Track section boundaries: lines that *start* with a known asset-class header.
        for h in _MN_SBI_PE_HEADERS:
            if line.startswith(h + " "):
                in_pe_section = True
                break
        else:
            for h in _MN_SBI_NON_PE_HEADERS:
                if line.startswith(h + " "):
                    in_pe_section = False
                    break
        if not in_pe_section:
            continue
        m = _MN_SBI_FUND_LINE_RE.match(line)
        if not m:
            continue
        name = m.group("name").strip()
        # Skip aggregate manager rows (usually have no vintage; we already
        # require vintage, so this catches name = section header).
        if name in _MN_SBI_PE_HEADERS or re.match(r"^(total|subtotal|portfolio)", name, re.I):
            continue
        try:
            vintage = int(m.group("vintage"))
        except (TypeError, ValueError):
            continue
        committed = _parse_currency(m.group("committed"))
        contrib = _parse_currency(m.group("contrib"))
        distrib = _parse_currency(m.group("distrib"))
        nav = _parse_currency(m.group("nav"))
        multiple = _parse_multiple(m.group("mult")) if m.group("mult") else float("nan")
        irr_raw = m.group("irr")
        net_irr = (_parse_irr(irr_raw) if irr_raw else float("nan"))
        rows.append({
            "fund_name": name[:200],
            "vintage_year": vintage,
            "capital_committed": committed,
            "cash_in": contrib,
            "cash_out": distrib,
            "cash_out_plus_remaining_value": (
                distrib + nav if not (pd.isna(distrib) or pd.isna(nav)) else float("nan")
            ),
            "net_irr": net_irr,
            "investment_multiple": multiple,
            "lp_name": _LP_NAME,
        })
    return rows


class MinnesotaSBIScraper(Scraper):
    name = "minnesota_sbi"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/minnesota_sbi")

    def scrape(self) -> pd.DataFrame:
        cfg = yaml.safe_load(_CONFIG_PATH.read_text())["pensions"]["minnesota_sbi"]
        if self._RAW_SUBDIR.is_dir():
            for pdf in sorted(self._RAW_SUBDIR.glob("*.pdf")):
                try:
                    rows = parse_minnesota_sbi_pdf(pdf.read_bytes())
                    if rows:
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(f"[minnesota_sbi] local parse failed for {pdf.name}: {e}", file=sys.stderr)
        try:
            r = get(cfg["url"])
            rows = parse_minnesota_sbi_pdf(r.content)
            if rows:
                return pd.DataFrame(rows, columns=_COLUMNS)
        except Exception as e:
            print(f"[minnesota_sbi] HTTP fetch failed: {e}", file=sys.stderr)
        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="Minnesota_SBI_Private_Markets_Asset_Listing_PDF",
            expected_min_rows=0,
            expected_max_rows=600,
        )
