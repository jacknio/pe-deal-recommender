"""PSERS Private Markets Combined Portfolio Report scraper."""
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


def _parse_currency(raw: str) -> float:
    """'$250,000,000' → 250_000_000.0."""
    if raw is None:
        return float("nan")
    s = re.sub(r"[\$,\s]", "", str(raw))
    if not s or s.upper() in {"N/A", "N/M", "-"}:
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
    return float(m.group(0)) / 100.0 if m else float("nan")


def _parse_multiple(raw: str) -> float:
    if raw is None:
        return float("nan")
    s = str(raw).strip().lower().rstrip("x")
    if s in {"n/a", "n/m", "-", ""}:
        return float("nan")
    m = re.match(r"^-?[\d.]+", s)
    return float(m.group(0)) if m else float("nan")


def _extract_rows_from_table(table: list[list[str]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in table[1:]:
        if len(r) < 8:
            continue
        name = (r[0] or "").strip()
        if not name or re.match(r"^(total|subtotal)", name, re.I):
            continue
        try:
            vintage = int(str(r[1]).strip())
        except (ValueError, TypeError):
            continue
        rows.append({
            "fund_name": name[:200],
            "vintage_year": vintage,
            "capital_committed": _parse_currency(r[2]),
            "cash_in": _parse_currency(r[3]),
            "cash_out": _parse_currency(r[4]),
            "cash_out_plus_remaining_value": _parse_currency(r[5]),
            "net_irr": _parse_irr(r[6]),
            "investment_multiple": _parse_multiple(r[7]),
            "lp_name": "PSERS",
        })
    return rows


def parse_psers_pdf(pdf_bytes: bytes) -> list[dict[str, Any]]:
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
        print(f"[psers] pdfplumber failed: {e}", file=sys.stderr)
        return []
    rows: list[dict[str, Any]] = []
    for tbl in all_tables:
        if not tbl or len(tbl[0]) < 8:
            continue
        header = " ".join((c or "").lower() for c in tbl[0])
        if "partnership" not in header and "fund" not in header:
            continue
        rows.extend(_extract_rows_from_table(tbl))
    return rows


def _map_psers_pe_rows_to_columns(pe_df: pd.DataFrame) -> pd.DataFrame:
    """Adapt `scrape_pension_psers_pe.PSERSPrivateEquityParser.run()`
    output (fund_name / gp_firm_name / vintage_year /
    commitment_usd_millions / realized_irr / realized_multiple) to
    the PSERS scraper's `_COLUMNS` schema used by build_dataset
    (fund_name / vintage_year / capital_committed / cash_in /
    cash_out / cash_out_plus_remaining_value / net_irr /
    investment_multiple / lp_name). Fields the PE parser doesn't
    expose (cash flows beyond the commitment) are left NaN.
    """
    if pe_df is None or len(pe_df) == 0:
        return pd.DataFrame(columns=_COLUMNS)
    out = pd.DataFrame({
        "fund_name": pe_df["fund_name"].astype(str),
        "vintage_year": pe_df["vintage_year"],
        "capital_committed": pe_df["commitment_usd_millions"] * 1_000_000.0,
        "cash_in": float("nan"),
        "cash_out": float("nan"),
        "cash_out_plus_remaining_value": float("nan"),
        "net_irr": pe_df["realized_irr"],
        "investment_multiple": pe_df["realized_multiple"],
        "lp_name": "PSERS",
    }, columns=_COLUMNS)
    return out


class PSERSScraper(Scraper):
    name = "psers"
    lp_name = "PSERS"

    _RAW_SUBDIR = Path("backend/data/_raw/psers")

    def scrape(self) -> pd.DataFrame:
        # Prefer the text-based parser in `scrape_pension_psers_pe`
        # (D14 fixed the 2025 Q3 layout regression the table-based
        # `parse_psers_pdf` below couldn't handle — new PDFs render
        # PE rows as free-form text, not tables). Fall back to the
        # legacy table parser + HTTP refetch for older/other formats.
        try:
            from backend.data_pipeline.scrape_pension_psers_pe import (
                PSERSPrivateEquityParser,
            )
            pe_df = PSERSPrivateEquityParser(raw_dir=self._RAW_SUBDIR).run()
            if pe_df is not None and len(pe_df) > 0:
                return _map_psers_pe_rows_to_columns(pe_df)
        except Exception as e:
            print(f"[psers] PE parser failed, falling back to table parser: {e}", file=sys.stderr)

        cfg = yaml.safe_load(_CONFIG_PATH.read_text())["pensions"]["psers"]
        if self._RAW_SUBDIR.is_dir():
            for pdf in sorted(self._RAW_SUBDIR.glob("*.pdf")):
                try:
                    rows = parse_psers_pdf(pdf.read_bytes())
                    if rows:
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(f"[psers] local parse failed for {pdf.name}: {e}", file=sys.stderr)
        try:
            r = get(cfg["url"])
            rows = parse_psers_pdf(r.content)
            if rows:
                return pd.DataFrame(rows, columns=_COLUMNS)
        except Exception as e:
            print(f"[psers] HTTP fetch failed: {e}", file=sys.stderr)
        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="PSERS_Private_Markets_annual_PDF",
            expected_min_rows=0,
            expected_max_rows=800,
        )
