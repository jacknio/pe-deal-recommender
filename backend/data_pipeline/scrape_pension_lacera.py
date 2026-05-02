"""Los Angeles County Employees Retirement Association (LACERA) private equity scraper.

Fetches the quarterly investment holdings data from lacera.com/accountability/investment-holdings.
LACERA publishes its private equity partnership holdings with fund name,
vintage year, committed capital, and performance metrics.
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

_LP_NAME = "LACERA"


def _parse_currency(raw: str) -> float:
    """'$250,000,000' → 250_000_000.0."""
    if raw is None:
        return float("nan")
    s = re.sub(r"[\$,\s]", "", str(raw))
    if not s or s.upper() in {"N/A", "N/M", "-", ""}:
        return float("nan")
    try:
        return float(s)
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
    """Parse LACERA PE holdings table rows.

    Expected columns: Fund Name | Vintage Year | Commitment | Contributions |
    Distributions | Fair Value | Net IRR | Multiple
    """
    rows: list[dict[str, Any]] = []
    for r in table[1:]:  # skip header
        if len(r) < 3:
            continue
        name = (r[0] or "").strip()
        if not name or re.match(r"^(total|subtotal|private equity|portfolio)", name, re.I):
            continue
        try:
            vintage = int(str(r[1]).strip())
        except (ValueError, TypeError):
            continue
        committed = _parse_currency(r[2]) if len(r) > 2 else float("nan")
        cash_in = _parse_currency(r[3]) if len(r) > 3 else float("nan")
        cash_out = _parse_currency(r[4]) if len(r) > 4 else float("nan")
        nav = _parse_currency(r[5]) if len(r) > 5 else float("nan")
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


# 2025 Private Markets Holdings Report format: data lines are text, not tables.
# Each PE row ends with: <vintage> <5 currency values> <multiple> <irr%>
# Prefix is <fund_name> <manager> "Private Equity" — we combine name+manager as fund_name.
_LACERA_PE_LINE_RE = re.compile(
    r"^(?P<prefix>.+?)\s+Private Equity\s+(?P<vintage>\d{4})\s+"
    r"(?P<committed>[\d,]+\.\d{2})\s+(?P<contrib>[\d,]+\.\d{2})\s+"
    r"(?P<distrib>[\d,]+\.\d{2})\s+(?P<remaining>-?[\d,]+\.\d{2})\s+"
    r"(?P<nav>-?[\d,]+\.\d{2})\s+(?P<mult>-?[\d.]+)\s+(?P<irr>-?[\d.]+)%\s*$"
)


def parse_lacera_text(text: str) -> list[dict[str, Any]]:
    """Parse LACERA Private Markets Holdings Report by scanning text lines.

    The 2025 PDF renders fund rows as whitespace-separated text, not tables.
    """
    rows: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if " Private Equity " not in line:
            continue
        m = _LACERA_PE_LINE_RE.match(line)
        if not m:
            continue
        name = m.group("prefix").strip()
        if re.match(r"^(total|subtotal|private equity|portfolio)", name, re.I):
            continue
        try:
            vintage = int(m.group("vintage"))
        except ValueError:
            continue
        committed = _parse_currency(m.group("committed"))
        contrib = _parse_currency(m.group("contrib"))
        distrib = _parse_currency(m.group("distrib"))
        nav = _parse_currency(m.group("nav"))
        net_irr = _parse_irr(m.group("irr"))
        multiple = _parse_multiple(m.group("mult"))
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


def parse_lacera_pdf(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Parse LACERA PE holdings PDF — try text-based parser first, then tables."""
    try:
        import pdfplumber
    except ImportError:
        return []

    # Text-based parser (2025 format — single-layer text, no real table structure)
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            full_text = "\n".join((p.extract_text() or "") for p in pdf.pages)
    except Exception as e:
        print(f"[lacera] pdfplumber text failed: {e}", file=sys.stderr)
        full_text = ""
    text_rows = parse_lacera_text(full_text) if full_text else []
    if text_rows:
        return text_rows

    # Table-based fallback (older formats with real tabular cells)
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            all_tables: list[list[list[str]]] = []
            for page in pdf.pages:
                try:
                    all_tables.extend(page.extract_tables() or [])
                except Exception:
                    continue
    except Exception as e:
        print(f"[lacera] pdfplumber failed: {e}", file=sys.stderr)
        return []

    rows: list[dict[str, Any]] = []
    for tbl in all_tables:
        if not tbl or len(tbl[0]) < 3:
            continue
        header_joined = " ".join((c or "").lower() for c in tbl[0])
        if "vintage" not in header_joined:
            continue
        if "fund" not in header_joined and "partnership" not in header_joined and "investment" not in header_joined:
            continue
        rows.extend(_extract_rows_from_table(tbl))
    return rows


def parse_lacera_html(html: str) -> list[dict[str, Any]]:
    """Parse LACERA investment holdings HTML page."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return []
    soup = BeautifulSoup(html, "html.parser")
    rows: list[dict[str, Any]] = []
    for table in soup.find_all("table"):
        headers = [th.get_text(strip=True).lower() for th in table.find_all("th")]
        if not headers:
            continue
        if "vintage" not in " ".join(headers):
            continue
        tbl_rows: list[list[str]] = [headers]
        for tr in table.find_all("tr")[1:]:
            cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
            if cells:
                tbl_rows.append(cells)
        rows.extend(_extract_rows_from_table(tbl_rows))
    return rows


class LACERAScraper(Scraper):
    name = "lacera"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/lacera")

    def scrape(self) -> pd.DataFrame:
        cfg = yaml.safe_load(_CONFIG_PATH.read_text())["pensions"]["lacera"]
        if self._RAW_SUBDIR.is_dir():
            for pdf in sorted(self._RAW_SUBDIR.glob("*.pdf")):
                try:
                    rows = parse_lacera_pdf(pdf.read_bytes())
                    if rows:
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(f"[lacera] local parse failed for {pdf.name}: {e}", file=sys.stderr)
        try:
            r = get(cfg["url"])
            content_type = r.headers.get("content-type", "")
            if "pdf" in content_type or cfg.get("source_type") == "pdf":
                rows = parse_lacera_pdf(r.content)
            else:
                rows = parse_lacera_html(r.text)
            if rows:
                return pd.DataFrame(rows, columns=_COLUMNS)
        except Exception as e:
            print(f"[lacera] HTTP fetch failed: {e}", file=sys.stderr)
        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="LACERA_PE_Holdings",
            expected_min_rows=0,
            expected_max_rows=600,
        )
