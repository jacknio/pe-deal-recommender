"""NZ Super Fund portfolio holdings scraper (XLSX).

NZ Super publishes biannual portfolio disclosures at:
  https://nzsuperfund.nz/publications/disclosures/annual-equity-listings/

The XLSX lists listed equities, direct investments, and external investment
mandates — including private equity / private market fund commitments. The
scraper filters for rows whose asset class / investment type column contains
PE-related keywords ("Private", "Alternative", "Fund", "Infrastructure",
"Venture", "Buyout", "Growth Equity"), which captures PE fund commitments
alongside other alternative mandates.

Currency: NZD (amounts reported in NZD millions in the fund's XLSX).
IRR is not published; net_irr and investment_multiple are emitted as NaN.
capital_committed is in raw NZD (millions field × 1 000 000).

FX note: 1 NZD ≈ 0.59 USD as of 2026-04. Conversion is intentionally
omitted here; callers should apply an FX factor if USD normalisation
is required.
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
_LP_NAME = "NZ Super"

_COLUMNS = [
    "fund_name", "vintage_year", "capital_committed",
    "cash_in", "cash_out", "cash_out_plus_remaining_value",
    "net_irr", "investment_multiple", "lp_name",
]

# Keywords that indicate a private market / alternative investment holding.
# NZ Super uses "External managers" mandates; external alternative mandates
# include PE funds, real assets, and similar.
_PRIVATE_MARKET_KEYWORDS = re.compile(
    r"private|equity|venture|buyout|infrastructure|credit|real asset"
    r"|alternative|growth equity|co-invest|secondar|distressed"
    r"|partners|capital fund|capital partners|management lp|management llp"
    r"|fund [ivxlcdm]+\b",
    re.IGNORECASE,
)

# Known header synonyms across different XLSX versions
_NAME_COLS = {"investment name", "fund name", "investment", "name", "manager", "manager name"}
_CLASS_COLS = {"asset class", "asset type", "type", "investment type", "category"}
_VALUE_COLS = {"market value", "value (nzd)", "value nzd", "nzd value", "value", "holding value"}
_COMMIT_COLS = {"committed", "commitment", "capital committed", "committed nzd"}


def _load_config() -> dict[str, Any]:
    cfg = yaml.safe_load(_CONFIG_PATH.read_text())
    return cfg["pensions"]["nz_super"]


def _find_col(df_columns: list[str], candidates: set[str]) -> str | None:
    """Return the first df column whose normalised name is in the candidate set."""
    for c in df_columns:
        if c.strip().lower() in candidates:
            return c
    return None


def _parse_nzd_millions(raw: Any) -> float:
    """Parse a value that is in NZD millions → raw NZD (float)."""
    if raw is None or (isinstance(raw, float) and raw != raw):
        return float("nan")
    s = re.sub(r"[NZ$,\s]", "", str(raw)).strip()
    if not s or s.upper() in {"N/A", "N/M", "-", ""}:
        return float("nan")
    try:
        return float(s) * 1_000_000.0
    except ValueError:
        return float("nan")


def _parse_raw_value(raw: Any) -> float:
    """Parse a raw numeric NZD value (no millions scaling)."""
    if raw is None or (isinstance(raw, float) and raw != raw):
        return float("nan")
    s = re.sub(r"[NZ$,\s]", "", str(raw)).strip()
    if not s or s.upper() in {"N/A", "N/M", "-", ""}:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _is_private_market_row(name: str, asset_class: str) -> bool:
    """Return True if either the name or asset_class hints at a PE/alt holding."""
    text = f"{name} {asset_class}"
    return bool(_PRIVATE_MARKET_KEYWORDS.search(text))


def extract_rows_from_dataframe(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Extract private-market rows from the parsed XLSX DataFrame.

    The XLSX may contain one or more sheets; callers pass one sheet at a time.
    Returns list of row dicts in _COLUMNS schema.
    """
    cols = [str(c) for c in df.columns]
    name_col = _find_col(cols, _NAME_COLS)
    class_col = _find_col(cols, _CLASS_COLS)
    value_col = _find_col(cols, _VALUE_COLS)
    commit_col = _find_col(cols, _COMMIT_COLS)

    if name_col is None:
        return []

    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        name = str(row.get(name_col, "") or "").strip()
        if not name or name.lower() in {"nan", "total", "subtotal", "grand total"}:
            continue
        asset_class = str(row.get(class_col, "") or "") if class_col else ""
        if not _is_private_market_row(name, asset_class):
            continue

        # Prefer committed column if present; fall back to market value
        if commit_col:
            committed = _parse_raw_value(row.get(commit_col))
        elif value_col:
            committed = _parse_raw_value(row.get(value_col))
        else:
            committed = float("nan")

        rows.append({
            "fund_name": name[:200],
            "vintage_year": 0,           # not disclosed
            "capital_committed": committed,
            "cash_in": float("nan"),
            "cash_out": float("nan"),
            "cash_out_plus_remaining_value": float("nan"),
            "net_irr": float("nan"),
            "investment_multiple": float("nan"),
            "lp_name": _LP_NAME,
        })
    return rows


def parse_nz_super_xlsx(xlsx_bytes: bytes) -> list[dict[str, Any]]:
    """Parse NZ Super portfolio disclosure XLSX, returning PE/alt rows."""
    try:
        xls = pd.ExcelFile(io.BytesIO(xlsx_bytes))
    except Exception as e:
        print(f"[nz_super] ExcelFile open failed: {e}", file=sys.stderr)
        return []

    all_rows: list[dict[str, Any]] = []
    for sheet_name in xls.sheet_names:
        try:
            df = pd.read_excel(xls, sheet_name=sheet_name, header=0)
            df.columns = [str(c).strip() for c in df.columns]
            all_rows.extend(extract_rows_from_dataframe(df))
        except Exception as e:
            print(f"[nz_super] sheet '{sheet_name}' failed: {e}", file=sys.stderr)
            continue

    # Deduplicate by fund name (same fund may appear across multiple option sheets)
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for r in all_rows:
        key = r["fund_name"].lower()
        if key not in seen:
            seen.add(key)
            deduped.append(r)
    return deduped


class NZSuperScraper(Scraper):
    """NZ Super Fund portfolio disclosure scraper.

    Fetches the biannual XLSX from nzsuperfund.nz/publications/disclosures/
    annual-equity-listings/ and extracts private market / alternative investment
    rows. IRR and multiple are not published; those fields are NaN.

    Currency: NZD (capital_committed in raw NZD, not USD).
    """

    name = "nz_super"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/nz_super")

    def _try_local(self) -> list[dict[str, Any]]:
        if not self._RAW_SUBDIR.is_dir():
            return []
        for f in sorted(self._RAW_SUBDIR.glob("*.xlsx"), reverse=True):
            try:
                rows = parse_nz_super_xlsx(f.read_bytes())
                if rows:
                    print(f"[nz_super] loaded {len(rows)} rows from {f.name}", file=sys.stderr)
                    return rows
            except Exception as e:
                print(f"[nz_super] local parse failed for {f.name}: {e}", file=sys.stderr)
        return []

    def scrape(self) -> pd.DataFrame:
        rows = self._try_local()
        if not rows:
            cfg = _load_config()
            url = cfg.get("url_data") or cfg.get("url")
            try:
                r = get(url, timeout=30.0)
                rows = parse_nz_super_xlsx(r.content)
                print(f"[nz_super] fetched {len(rows)} PE rows via HTTP", file=sys.stderr)
            except Exception as e:
                print(f"[nz_super] HTTP fetch failed: {e}", file=sys.stderr)
                rows = []
        if not rows:
            print("[nz_super] no data extracted — returning empty DataFrame", file=sys.stderr)
            return pd.DataFrame(columns=_COLUMNS)
        return pd.DataFrame(rows, columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="NZ_Super_Portfolio_Disclosure_XLSX",
            expected_min_rows=0,    # tolerate empty — XLSX format can change
            expected_max_rows=500,
        )
