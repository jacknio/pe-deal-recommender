"""UniSuper portfolio holdings disclosure scraper (XLSX via API).

UniSuper is required by APRA's 'Your Future, Your Super' reform to publish
biannual portfolio holdings disclosures. The download is served via an API
endpoint that returns an XLSX file:

  https://www.unisuper.com.au/api/sitecore/investment/GetPortfolioHoldingsFile

The XLSX contains one sheet per investment option; each sheet follows the
APRA PHD column template:
  - Investment name
  - Asset class / category
  - % of option
  - Market value (AUD)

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
_LP_NAME = "UniSuper"

_COLUMNS = [
    "fund_name", "vintage_year", "capital_committed",
    "cash_in", "cash_out", "cash_out_plus_remaining_value",
    "net_irr", "investment_multiple", "lp_name",
]

# APRA PHD asset class strings for private market / alternative assets
_PE_CLASS_RE = re.compile(
    r"private\s+equity|unlisted\s+equity|private\s+market|private\s+credit"
    r"|infrastructure|alternative|venture|buyout|real\s+asset|real\s+estate"
    r"|property",
    re.IGNORECASE,
)

_SKIP_NAMES = {
    "nan", "total", "subtotal", "grand total", "investment name",
    "asset name", "name", "",
}


def _load_config() -> dict[str, Any]:
    return yaml.safe_load(_CONFIG_PATH.read_text())["pensions"]["unisuper"]


def _parse_aud(raw: Any) -> float:
    """Parse an AUD value → float. Handles commas and $ prefix."""
    if raw is None or (isinstance(raw, float) and raw != raw):
        return float("nan")
    s = re.sub(r"[A-Za-z$,\s]", "", str(raw)).strip()
    if not s or s in {"-", "N/A", "N/M"}:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def extract_rows_from_sheet(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Extract private-market rows from one APRA PHD sheet."""
    if df.empty or len(df.columns) < 2:
        return []

    cols_lower = [str(c).strip().lower() for c in df.columns]

    # Locate name column (col 0 by default)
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


def parse_unisuper_xlsx(xlsx_bytes: bytes) -> list[dict[str, Any]]:
    """Parse UniSuper PHD XLSX, returning private-market rows from all sheets."""
    try:
        xls = pd.ExcelFile(io.BytesIO(xlsx_bytes))
    except Exception as e:
        print(f"[unisuper] ExcelFile open failed: {e}", file=sys.stderr)
        return []

    all_rows: list[dict[str, Any]] = []
    for sheet_name in xls.sheet_names:
        try:
            df = pd.read_excel(xls, sheet_name=sheet_name, header=0, dtype=str)
            sheet_rows = extract_rows_from_sheet(df)
            all_rows.extend(sheet_rows)
            if sheet_rows:
                print(
                    f"[unisuper] sheet '{sheet_name}': {len(sheet_rows)} PE rows",
                    file=sys.stderr,
                )
        except Exception as e:
            print(f"[unisuper] sheet '{sheet_name}' error: {e}", file=sys.stderr)

    # Deduplicate by fund name (same manager appears in multiple option sheets)
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for r in all_rows:
        key = r["fund_name"].lower()
        if key not in seen:
            seen.add(key)
            deduped.append(r)
    return deduped


class UniSuperScraper(Scraper):
    """UniSuper APRA portfolio holdings disclosure scraper.

    Fetches the PHD XLSX from the UniSuper API endpoint and extracts
    private market / alternative investment rows. IRR and multiple are
    not disclosed; those fields are NaN.

    Currency: AUD (capital_committed in raw AUD, not USD).
    """

    name = "unisuper"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/unisuper")

    def _try_local(self) -> list[dict[str, Any]]:
        if not self._RAW_SUBDIR.is_dir():
            return []
        for f in sorted(self._RAW_SUBDIR.glob("*.xlsx"), reverse=True):
            try:
                rows = parse_unisuper_xlsx(f.read_bytes())
                if rows:
                    print(f"[unisuper] loaded {len(rows)} rows from {f.name}", file=sys.stderr)
                    return rows
            except Exception as e:
                print(f"[unisuper] local parse failed {f.name}: {e}", file=sys.stderr)
        return []

    def scrape(self) -> pd.DataFrame:
        rows = self._try_local()
        if not rows:
            cfg = _load_config()
            url = cfg.get("url_data") or cfg.get("url")
            try:
                # The API endpoint may require a Referer header
                referer = "https://www.unisuper.com.au/investments/our-investment-options/option-holdings"
                r = get(url, referer=referer, timeout=45.0)
                rows = parse_unisuper_xlsx(r.content)
                print(f"[unisuper] HTTP: {len(rows)} PE rows", file=sys.stderr)
            except Exception as e:
                print(f"[unisuper] HTTP fetch failed: {e}", file=sys.stderr)
                rows = []
        if not rows:
            print("[unisuper] no data — returning empty DataFrame", file=sys.stderr)
            return pd.DataFrame(columns=_COLUMNS)
        return pd.DataFrame(rows, columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="UniSuper_PHD_XLSX",
            expected_min_rows=0,
            expected_max_rows=2000,
        )
