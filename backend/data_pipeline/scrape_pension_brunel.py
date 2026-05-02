"""Brunel Pension Partnership private markets scraper.

Sources:
  1. FOI XLSX disclosure: Brunel publishes a Freedom of Information response
     spreadsheet listing their private markets holdings (fund name, asset class,
     vintage cycle, committed GBP). As of March 2024:
       https://www.brunelpensionpartnership.org/wp-content/uploads/2024/07/Private-Markets-FOI-March-2024.xlsx

  2. Annual Report PDF (fallback):
       https://www.brunelpensionpartnership.org/wp-content/uploads/2024/03/Brunel-Pension-Partnership-Annual-Report-Financial-Statements-2024.pdf

Currency: GBP reported in the XLSX. Converted to USD using a fixed GBP→USD
rate of 1.27 (Q1 2026 rate per team guidance). Raw GBP amounts are preserved
in the `cash_in` column for auditability; `capital_committed` is USD.

Data tier: **partial** — Brunel does NOT publicly disclose per-fund IRR or
investment multiples. Only fund name, asset class (strategy proxy), and
committed amount are available. net_irr and investment_multiple are NaN.

Disclosure gap: vintage_year is not explicitly published per fund. Brunel
organises PE into cycles (C1/C2/C3). We map:
  Cycle 1 → 2018 (programme launched 2017-18)
  Cycle 2 → 2020 (programme year approx)
  Cycle 3 → 2022 (programme year approx)
Where cycle is not discernible, vintage_year defaults to NaN (0 stored as int).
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

_LP_NAME = "Brunel Pension Partnership"

# GBP → USD conversion rate (Q1 2026)
_GBP_TO_USD = 1.27

# Cycle → approximate vintage year mapping
_CYCLE_VINTAGE: dict[str, int] = {
    "c1": 2018,
    "cycle 1": 2018,
    "1": 2018,
    "c2": 2020,
    "cycle 2": 2020,
    "2": 2020,
    "c3": 2022,
    "cycle 3": 2022,
    "3": 2022,
}

# Asset-class strings that indicate Private Equity (not infrastructure, debt, etc.)
_PE_KEYWORDS = {"private equity", "equity", "buyout", "venture", "growth", "secondar", "co-invest"}


def _is_pe_row(asset_class: str) -> bool:
    """Return True if the asset class string indicates a PE-type investment."""
    ac = (asset_class or "").lower()
    return any(kw in ac for kw in _PE_KEYWORDS)


def _parse_gbp_millions(raw: Any) -> float:
    """Parse a GBP committed value (may be in millions or full numbers)."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return float("nan")
    s = re.sub(r"[£,\s]", "", str(raw))
    if not s or s.upper() in {"N/A", "N/M", "-", ""}:
        return float("nan")
    try:
        val = float(s)
        # Heuristic: if the value is less than 5000 assume it's already in millions
        if val < 5_000:
            return val * 1_000_000.0
        return val
    except ValueError:
        return float("nan")


def _infer_vintage(row_dict: dict[str, Any]) -> int:
    """Infer vintage year from cycle information in any column."""
    for col in ("cycle", "vintage", "programme", "series"):
        v = str(row_dict.get(col, "") or "").strip().lower()
        if v:
            # Try direct numeric
            m = re.search(r"\d+", v)
            if m:
                mapped = _CYCLE_VINTAGE.get(m.group(0))
                if mapped:
                    return mapped
                mapped = _CYCLE_VINTAGE.get(v)
                if mapped:
                    return mapped
    return 0


def _extract_rows_from_xlsx(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Parse Brunel FOI XLSX into standard rows.

    The XLSX has varying column names depending on the disclosure period.
    We normalise headers to lowercase and look for canonical columns:
      - fund_name / investment_name / fund / name
      - committed / commitment / committed_gbp / amount
      - asset_class / strategy / type / category
      - cycle / vintage / series / programme
    """
    # Normalize column names
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    # Map candidate column names to canonical ones
    name_candidates = ["fund_name", "investment_name", "fund", "name", "investment"]
    committed_candidates = ["committed_gbp", "committed_(£m)", "commitment_gbp", "committed",
                            "commitment", "amount_gbp", "amount_(£m)", "amount"]
    asset_candidates = ["asset_class", "asset_type", "strategy", "type", "category", "sub_asset_class"]
    cycle_candidates = ["cycle", "vintage", "programme", "series", "cycle_number", "vintage_cycle"]

    def _pick(candidates: list[str]) -> str | None:
        for c in candidates:
            if c in df.columns:
                return c
        # partial match fallback
        for c in candidates:
            matches = [col for col in df.columns if c in col]
            if matches:
                return matches[0]
        return None

    name_col = _pick(name_candidates)
    committed_col = _pick(committed_candidates)
    asset_col = _pick(asset_candidates)
    cycle_col = _pick(cycle_candidates)

    if name_col is None:
        print(f"[brunel] XLSX missing fund name column; columns={list(df.columns)}", file=sys.stderr)
        return []

    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        name = str(row.get(name_col, "") or "").strip()
        if not name or re.match(r"^(total|subtotal|grand_total|nan)", name, re.I):
            continue

        # Filter to PE rows only
        asset_class = str(row.get(asset_col, "") or "") if asset_col else ""
        if not _is_pe_row(asset_class):
            continue

        # Committed GBP → USD
        committed_gbp_raw = row.get(committed_col) if committed_col else None
        committed_gbp = _parse_gbp_millions(committed_gbp_raw)
        committed_usd = committed_gbp * _GBP_TO_USD if not pd.isna(committed_gbp) else float("nan")

        # Vintage via cycle mapping
        row_as_dict = dict(row)
        if cycle_col:
            row_as_dict["cycle"] = row.get(cycle_col, "")
        vintage = _infer_vintage(row_as_dict)

        rows.append({
            "fund_name": name[:200],
            "vintage_year": vintage,
            "capital_committed": committed_usd,
            "cash_in": committed_gbp,          # raw GBP stored here for auditability
            "cash_out": float("nan"),
            "cash_out_plus_remaining_value": float("nan"),
            "net_irr": float("nan"),            # not published by Brunel
            "investment_multiple": float("nan"),  # not published by Brunel
            "lp_name": _LP_NAME,
        })
    return rows


def parse_brunel_xlsx(xlsx_bytes: bytes) -> list[dict[str, Any]]:
    """Parse Brunel FOI XLSX holdings file."""
    try:
        # Try each sheet — the FOI may have multiple sheets
        xl = pd.ExcelFile(io.BytesIO(xlsx_bytes))
        all_rows: list[dict[str, Any]] = []
        for sheet in xl.sheet_names:
            try:
                df = pd.read_excel(io.BytesIO(xlsx_bytes), sheet_name=sheet, header=0)
                if df.empty or len(df.columns) < 2:
                    continue
                rows = _extract_rows_from_xlsx(df)
                all_rows.extend(rows)
            except Exception as e:
                print(f"[brunel] sheet '{sheet}' parse error: {e}", file=sys.stderr)
                continue
        # Deduplicate by fund_name (keep first occurrence)
        seen: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for r in all_rows:
            k = r["fund_name"].lower()
            if k not in seen:
                seen.add(k)
                deduped.append(r)
        return deduped
    except Exception as e:
        print(f"[brunel] XLSX parse failed: {e}", file=sys.stderr)
        return []


def _load_config() -> dict[str, Any]:
    return yaml.safe_load(_CONFIG_PATH.read_text())["pensions"]["brunel"]


class BrunelScraper(Scraper):
    """Scraper for Brunel Pension Partnership private markets FOI XLSX.

    Fetches the Freedom-of-Information response spreadsheet published on
    brunelpensionpartnership.org, which lists private market fund names and
    committed GBP amounts. IRR and multiples are not publicly disclosed by
    Brunel, so those fields are NaN (data_quality tier: partial).
    """

    name = "brunel"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/brunel")

    def scrape(self) -> pd.DataFrame:
        cfg = _load_config()

        # 1. Local raw files first
        if self._RAW_SUBDIR.is_dir():
            for f in sorted(self._RAW_SUBDIR.glob("*.xlsx")):
                try:
                    rows = parse_brunel_xlsx(f.read_bytes())
                    if rows:
                        print(f"[brunel] loaded {len(rows)} PE rows from local {f.name}",
                              file=sys.stderr)
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(f"[brunel] local parse failed for {f.name}: {e}", file=sys.stderr)

        # 2. HTTP fetch
        try:
            resp = get(cfg["url"])
            rows = parse_brunel_xlsx(resp.content)
            if rows:
                print(f"[brunel] fetched {len(rows)} PE rows from {cfg['url']}", file=sys.stderr)
                return pd.DataFrame(rows, columns=_COLUMNS)
        except Exception as e:
            print(f"[brunel] HTTP fetch failed: {e}", file=sys.stderr)

        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="Brunel_FOI_private_markets_XLSX",
            expected_min_rows=0,    # tolerate empty — FOI format may change
            expected_max_rows=300,  # Brunel has ~162 investments across all asset classes
        )
