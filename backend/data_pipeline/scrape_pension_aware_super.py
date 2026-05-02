"""Aware Super portfolio holdings disclosure scraper (XLSX/CSV).

Aware Super (formerly First State Super, ~$180B AUM) is required by APRA's
'Your Future, Your Super' reform to publish biannual portfolio holdings
disclosures. Files are served as XLSX and CSV from a CDN path pattern:

  https://aware.com.au/content/dam/aware/au/en/documents/member/disclosure/
  phd/portfolio-holdings-disclosure/<OptionName>.xlsx

The High-Growth option carries the largest PE / alternative allocation.
The scraper tries High-Growth first, then falls back to the main PHD page
to discover the most recent disclosure URL.

The XLSX/CSV follows the APRA PHD template with columns:
  - Investment name
  - Asset class
  - % of option
  - Market value (AUD)
  - Additional look-through columns

IRR and investment multiple are not published in the PHD filing.
Currency: AUD. capital_committed is set from the AUD market value column.

FX note: 1 AUD ≈ 0.63 USD as of 2026-04. Conversion omitted; callers
should apply an FX factor if USD normalisation is required.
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
_LP_NAME = "Aware Super"

_COLUMNS = [
    "fund_name", "vintage_year", "capital_committed",
    "cash_in", "cash_out", "cash_out_plus_remaining_value",
    "net_irr", "investment_multiple", "lp_name",
]

# APRA PHD asset class strings indicating private markets / alternatives
_PE_CLASS_RE = re.compile(
    r"private\s+equity|unlisted\s+equity|private\s+market|private\s+credit"
    r"|infrastructure|alternative|venture|buyout|real\s+asset|real\s+estate"
    r"|property|hedge\s+fund",
    re.IGNORECASE,
)

_SKIP_NAMES = {
    "nan", "total", "subtotal", "grand total", "investment name",
    "asset name", "name", "",
}

# Additional XLSX option URLs to try if the primary is unavailable
_FALLBACK_URLS = [
    "https://aware.com.au/content/dam/aware/au/en/documents/member/disclosure/phd/portfolio-holdings-disclosure/Accumulation-High-Growth.xlsx",
    "https://aware.com.au/content/dam/aware/au/en/documents/member/disclosure/phd/portfolio-holdings-disclosure/Accumulation-High-Growth.csv",
    "https://aware.com.au/content/dam/aware/au/en/documents/member/disclosure/phd/portfolio-holdings-disclosure/Accumulation-Socially-Conscious.xlsx",
]


def _load_config() -> dict[str, Any]:
    return yaml.safe_load(_CONFIG_PATH.read_text())["pensions"]["aware_super"]


def _parse_aud(raw: Any) -> float:
    """Parse AUD value string → float."""
    if raw is None or (isinstance(raw, float) and raw != raw):
        return float("nan")
    s = re.sub(r"[A-Za-z$,\s]", "", str(raw)).strip()
    if not s or s in {"-", "N/A", "N/M"}:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def extract_rows_from_df(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Extract private-market rows from APRA PHD DataFrame."""
    if df.empty or len(df.columns) < 2:
        return []

    cols_lower = [str(c).strip().lower() for c in df.columns]

    name_idx = next(
        (i for i, c in enumerate(cols_lower)
         if any(k in c for k in ("name", "investment", "security"))),
        0,
    )
    class_idx = next(
        (i for i, c in enumerate(cols_lower)
         if any(k in c for k in ("class", "type", "category", "sector", "asset"))),
        1 if len(cols_lower) > 1 else None,
    )
    value_idx = next(
        (i for i, c in enumerate(cols_lower)
         if any(k in c for k in ("value", "aud", "amount", "market"))),
        len(cols_lower) - 1,
    )

    _TOTAL_PREFIX_RE = re.compile(r"^\s*(total|subtotal|grand total|sub total)\b", re.IGNORECASE)

    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        name = str(row.iloc[name_idx] if name_idx < len(row) else "").strip()
        if name.lower() in _SKIP_NAMES or _TOTAL_PREFIX_RE.match(name):
            continue

        asset_class = ""
        if class_idx is not None and class_idx < len(row):
            asset_class = str(row.iloc[class_idx] or "").strip()

        if not _PE_CLASS_RE.search(asset_class):
            continue

        value = _parse_aud(row.iloc[value_idx] if value_idx < len(row) else None)

        rows.append({
            "fund_name": name[:200],
            "vintage_year": 0,
            "capital_committed": value,
            "cash_in": float("nan"),
            "cash_out": float("nan"),
            "cash_out_plus_remaining_value": float("nan"),
            "net_irr": float("nan"),
            "investment_multiple": float("nan"),
            "lp_name": _LP_NAME,
        })
    return rows


def parse_aware_super_xlsx(content: bytes) -> list[dict[str, Any]]:
    """Parse Aware Super PHD XLSX file."""
    try:
        xls = pd.ExcelFile(io.BytesIO(content))
        all_rows: list[dict[str, Any]] = []
        for sheet_name in xls.sheet_names:
            try:
                df = pd.read_excel(xls, sheet_name=sheet_name, header=0, dtype=str)
                all_rows.extend(extract_rows_from_df(df))
            except Exception as e:
                print(f"[aware_super] sheet '{sheet_name}' error: {e}", file=sys.stderr)
        return all_rows
    except Exception as e:
        print(f"[aware_super] XLSX parse error: {e}", file=sys.stderr)
        return []


def parse_aware_super_csv(content: bytes) -> list[dict[str, Any]]:
    """Parse Aware Super PHD CSV file."""
    try:
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                text = content.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            text = content.decode("latin-1", errors="replace")
        df = pd.read_csv(io.StringIO(text), header=0, dtype=str)
        return extract_rows_from_df(df)
    except Exception as e:
        print(f"[aware_super] CSV parse error: {e}", file=sys.stderr)
        return []


class AwareSuperScraper(Scraper):
    """Aware Super APRA portfolio holdings disclosure scraper.

    Fetches the PHD XLSX/CSV from the Aware Super CDN and extracts
    private market / alternative investment rows. IRR and multiple are
    not disclosed; those fields are NaN.

    Currency: AUD (capital_committed in raw AUD, not USD).
    """

    name = "aware_super"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/aware_super")

    def _parse_content(self, content: bytes, url: str) -> list[dict[str, Any]]:
        if url.lower().endswith(".csv"):
            return parse_aware_super_csv(content)
        return parse_aware_super_xlsx(content)

    def _try_local(self) -> list[dict[str, Any]]:
        if not self._RAW_SUBDIR.is_dir():
            return []
        for f in sorted(self._RAW_SUBDIR.iterdir(), reverse=True):
            if f.suffix.lower() in (".xlsx", ".xls", ".csv"):
                try:
                    rows = self._parse_content(f.read_bytes(), str(f))
                    if rows:
                        print(f"[aware_super] loaded {len(rows)} rows from {f.name}", file=sys.stderr)
                        return rows
                except Exception as e:
                    print(f"[aware_super] local parse failed {f.name}: {e}", file=sys.stderr)
        return []

    def scrape(self) -> pd.DataFrame:
        rows = self._try_local()
        if not rows:
            cfg = _load_config()
            candidate_urls = [cfg.get("url_data")] + _FALLBACK_URLS
            candidate_urls = [u for u in candidate_urls if u]
            referer = "https://aware.com.au/member/what-we-offer/investments/what-we-invest-in/portfolio-holdings-disclosure"
            for url in candidate_urls:
                try:
                    r = get(url, referer=referer, timeout=45.0)
                    rows = self._parse_content(r.content, url)
                    if rows:
                        print(f"[aware_super] HTTP ({url}): {len(rows)} PE rows", file=sys.stderr)
                        break
                except Exception as e:
                    print(f"[aware_super] HTTP failed {url}: {e}", file=sys.stderr)
        if not rows:
            print("[aware_super] no data — returning empty DataFrame", file=sys.stderr)
            return pd.DataFrame(columns=_COLUMNS)
        return pd.DataFrame(rows, columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="AwareSuper_PHD_XLSX",
            expected_min_rows=0,
            expected_max_rows=2000,
        )
