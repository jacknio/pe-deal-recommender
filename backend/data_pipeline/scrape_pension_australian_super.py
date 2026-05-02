"""AustralianSuper portfolio holdings disclosure scraper (CSV/XLSX).

AustralianSuper is required by APRA's 'Your Future, Your Super' reform to
publish biannual portfolio holdings disclosures within 90 days of 30 June
and 31 December. Files are published in CSV (primary) and XLSX formats for
each investment option.

Source page: https://www.australiansuper.com/investments/what-we-invest-in
Primary file (Balanced option, largest PE allocation):
  https://www.australiansuper.com/-/media/australian-super/files/investments/
  portfolio-holdings/balanced-option-portfolio-holdings.csv

The CSV structure follows the APRA-mandated PHD template:
  Column 0: Investment name
  Column 1: Asset class / category (e.g. "Private Equity", "Unlisted Equity")
  Column 2: % of option (float)
  Column 3: Value (AUD)
  ...additional columns per APRA template

IRR and investment multiple are not included in the PHD filing.
Currency: AUD. capital_committed is set from the AUD market value field.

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
_LP_NAME = "AustralianSuper"

_COLUMNS = [
    "fund_name", "vintage_year", "capital_committed",
    "cash_in", "cash_out", "cash_out_plus_remaining_value",
    "net_irr", "investment_multiple", "lp_name",
]

# Asset class keywords that indicate private equity / alternatives
_PE_CLASS_RE = re.compile(
    r"private\s+equity|unlisted\s+equity|private\s+credit|private\s+market"
    r"|infrastructure|alternative|venture|buyout|real\s+asset",
    re.IGNORECASE,
)

# Fund name keywords that help identify PE manager mandates even if misclassified
_PE_NAME_RE = re.compile(
    r"\bfund\b|\bpartners?\b|\bcapital\b|\bventure\b|\bbuyout\b"
    r"|\bequity\b|\binfrastructure\b|\bcredit\b|\bmanagement\b",
    re.IGNORECASE,
)


def _load_config() -> dict[str, Any]:
    return yaml.safe_load(_CONFIG_PATH.read_text())["pensions"]["australian_super"]


def _parse_aud(raw: Any) -> float:
    """Parse an AUD value string → float. Handles commas, $ prefix, etc."""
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
    """Parse APRA PHD DataFrame into _COLUMNS schema rows.

    The APRA template has at least: investment name (col 0), asset class (col 1),
    value (col 3 or last numeric). We handle both positional and name-based access.
    """
    if df.empty or len(df.columns) < 2:
        return []

    # Normalise column names
    cols = [str(c).strip().lower() for c in df.columns]
    raw_cols = list(df.columns)

    # Try to find columns by keyword
    name_idx = next(
        (i for i, c in enumerate(cols) if any(k in c for k in ("name", "investment", "asset name"))),
        0,
    )
    class_idx = next(
        (i for i, c in enumerate(cols) if any(k in c for k in ("class", "type", "category", "sector"))),
        1 if len(cols) > 1 else None,
    )
    value_idx = next(
        (i for i, c in enumerate(cols) if any(k in c for k in ("value", "amount", "aud", "market"))),
        len(cols) - 1,
    )

    _SKIP_SET = {"nan", "total", "subtotal", "grand total", "investment name", "asset name"}
    _TOTAL_PREFIX_RE = re.compile(r"^\s*(total|subtotal|grand total|sub total)\b", re.IGNORECASE)

    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        name = str(row.iloc[name_idx] if name_idx < len(row) else "").strip()
        if not name or name.lower() in _SKIP_SET or _TOTAL_PREFIX_RE.match(name):
            continue

        asset_class = ""
        if class_idx is not None and class_idx < len(row):
            asset_class = str(row.iloc[class_idx] or "").strip()

        # Filter: keep if asset_class is PE/alt OR name looks like a fund
        if not _PE_CLASS_RE.search(asset_class) and not _PE_NAME_RE.search(name):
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


def parse_australian_super_csv(content: bytes) -> list[dict[str, Any]]:
    """Parse AustralianSuper PHD CSV file."""
    try:
        # Try UTF-8 first, then latin-1
        for enc in ("utf-8", "latin-1", "utf-8-sig"):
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
        print(f"[australian_super] CSV parse error: {e}", file=sys.stderr)
        return []


def parse_australian_super_xlsx(content: bytes) -> list[dict[str, Any]]:
    """Parse AustralianSuper PHD XLSX file."""
    try:
        xls = pd.ExcelFile(io.BytesIO(content))
        all_rows: list[dict[str, Any]] = []
        for sheet in xls.sheet_names:
            try:
                df = pd.read_excel(xls, sheet_name=sheet, header=0, dtype=str)
                all_rows.extend(extract_rows_from_df(df))
            except Exception as e:
                print(f"[australian_super] sheet '{sheet}' error: {e}", file=sys.stderr)
        return all_rows
    except Exception as e:
        print(f"[australian_super] XLSX parse error: {e}", file=sys.stderr)
        return []


class AustralianSuperScraper(Scraper):
    """AustralianSuper APRA portfolio holdings disclosure scraper.

    Fetches the APRA PHD CSV (Balanced option) from australiansuper.com and
    extracts private equity / alternative investment rows.

    IRR and multiple are not disclosed in PHD filings; those fields are NaN.
    Currency: AUD (capital_committed in raw AUD, not USD).
    """

    name = "australian_super"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/australian_super")

    def _try_local(self) -> list[dict[str, Any]]:
        if not self._RAW_SUBDIR.is_dir():
            return []
        for f in sorted(self._RAW_SUBDIR.iterdir(), reverse=True):
            if f.suffix.lower() == ".csv":
                try:
                    rows = parse_australian_super_csv(f.read_bytes())
                    if rows:
                        return rows
                except Exception as e:
                    print(f"[australian_super] local CSV failed {f.name}: {e}", file=sys.stderr)
            elif f.suffix.lower() in (".xlsx", ".xls"):
                try:
                    rows = parse_australian_super_xlsx(f.read_bytes())
                    if rows:
                        return rows
                except Exception as e:
                    print(f"[australian_super] local XLSX failed {f.name}: {e}", file=sys.stderr)
        return []

    def scrape(self) -> pd.DataFrame:
        rows = self._try_local()
        if not rows:
            cfg = _load_config()
            url = cfg.get("url_data") or cfg.get("url")
            try:
                r = get(url, timeout=45.0)
                content_type = r.headers.get("Content-Type", "").lower()
                if "excel" in content_type or "spreadsheet" in content_type or url.endswith((".xlsx", ".xls")):
                    rows = parse_australian_super_xlsx(r.content)
                else:
                    rows = parse_australian_super_csv(r.content)
                print(f"[australian_super] HTTP: {len(rows)} PE rows", file=sys.stderr)
            except Exception as e:
                print(f"[australian_super] HTTP fetch failed: {e}", file=sys.stderr)
                rows = []
        if not rows:
            print("[australian_super] no data — returning empty DataFrame", file=sys.stderr)
            return pd.DataFrame(columns=_COLUMNS)
        return pd.DataFrame(rows, columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="AustralianSuper_PHD_CSV",
            expected_min_rows=0,
            expected_max_rows=1000,
        )
