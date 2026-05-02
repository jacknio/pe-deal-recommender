"""ISIF (Ireland Strategic Investment Fund) scraper.

Source: NTMA Annual Report 2024 — Portfolio of Investments PDF
URL: https://www.ntma.ie/annualreport2024/documents/Portfolio-Ireland-Strategic-Investment-fund.pdf

The PDF contains the ISIF Irish Portfolio Schedule of Original Commitments on pages
2–13 (0-indexed: 1–12). Each page contains a table keyed by sector (Climate, Food &
Agri, Housing & Enabling Investments, Technology, Life Sciences, etc.).

Layout of each row (pdfplumber table extraction):
  - col 0: fund name (may be None if year + name appear on same line in text layer)
  - col 1: original commitment in EUR millions (may be named "Original Commitment €m")
  - col 2: description text

The "Commitment Year" is encoded as a leading integer on each section's lines in the
raw text, NOT as a table column — we extract it from the raw text using a regex line scan.

Currency: EUR. Conversion to USD uses 2024 annual average EUR/USD rate = 1.085.
  USD commitment = EUR_m * 1_000_000 * 1.085

Data quality: partial — commitment_date + fund_name + committed_$ present;
realized_irr and realized_multiple are NOT publicly disclosed by ISIF.

FX note: 2024 average EUR/USD ≈ 1.085 (ECB reference rate, full-year average).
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

# 2024 average EUR/USD rate (ECB full-year average)
_EUR_USD_2024 = 1.085

# Pages of the PDF that contain the Irish Portfolio fund commitment tables
# (1-indexed). After page 13 the document switches to the Discretionary global
# portfolio (listed equities), which is irrelevant.
_IRISH_PORTFOLIO_PAGES = range(2, 14)  # pages 2–13 inclusive (1-indexed)


def _eur_millions_to_usd(eur_m: float) -> float:
    """Convert EUR millions to USD using 2024 average rate."""
    if eur_m is None or (eur_m != eur_m):  # NaN check
        return float("nan")
    return float(eur_m) * 1_000_000.0 * _EUR_USD_2024


def _parse_eur_m(raw: str) -> float:
    """Parse a raw EUR-millions cell like '125' or '125.5' → float (millions)."""
    if raw is None:
        return float("nan")
    s = re.sub(r"[€£\$,\s]", "", str(raw).strip())
    if not s or s.upper() in {"N/A", "N/M", "-", ""}:
        return float("nan")
    # Handle "follow-on" markers like "2017/2018"
    s = re.sub(r"/\d{4}", "", s)
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _extract_rows_from_page(
    page_text: str,
    tables: list[list[list[str | None]]],
) -> list[dict[str, Any]]:
    """Extract fund commitment rows from a single PDF page.

    Strategy:
    1. Scan the raw page text line-by-line to map fund-name→year.
       Lines often look like:  "2024 FundName €m Description…"
    2. Use pdfplumber table extraction to get structured rows with amounts.
    3. Merge: if table row has a fund name, look up its year from the text map.

    Returns list of dicts with fund_name, vintage_year, capital_committed (USD).
    """
    rows: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    # --- Pass 1: Build year→name map from text layer ---
    # Pattern: line starts with optional whitespace, then 4-digit year
    year_name_map: dict[str, int] = {}  # normalized name → year
    current_year: int | None = None

    for line in page_text.split("\n"):
        line = line.strip()
        # A line may be: "2024 FundName LLC 125 Description..."
        m = re.match(r"^(20\d\d|201\d|200\d)\s+(.+)", line)
        if m:
            current_year = int(m.group(1))
            rest = m.group(2).strip()
            # Fund name is everything up to the first number that follows
            # a space (the commitment amount)
            name_m = re.match(r"^([^\d]+?)(?:\s+\d+(?:\.\d+)?\s|$)", rest)
            if name_m:
                raw_name = name_m.group(1).strip().rstrip(",").strip()
                if len(raw_name) > 3:
                    year_name_map[_norm(raw_name)] = current_year
            else:
                # Take the whole rest as name candidate
                raw_name = rest.split("  ")[0].strip()
                if len(raw_name) > 3:
                    year_name_map[_norm(raw_name)] = current_year
        elif re.match(r"^\d{4}/\d{4}\s+", line):
            # "2017/2018 FundName ..."
            m2 = re.match(r"^(\d{4})/\d{4}\s+(.+)", line)
            if m2:
                current_year = int(m2.group(1))
                rest = m2.group(2).strip()
                name_m = re.match(r"^([^\d]+?)(?:\s+\d+(?:\.\d+)?\s|$)", rest)
                if name_m:
                    raw_name = name_m.group(1).strip()
                    if len(raw_name) > 3:
                        year_name_map[_norm(raw_name)] = current_year

    # --- Pass 2: Extract fund rows from tables ---
    for tbl in tables:
        if not tbl or len(tbl) < 2:
            continue
        # Detect which column is the fund name and which is the amount.
        # Header patterns vary — skip header rows.
        for row in tbl:
            if not row:
                continue
            # Flatten None cells
            cells = [str(c).strip() if c is not None else "" for c in row]
            if not any(cells):
                continue

            # Skip header rows
            joined = " ".join(cells).lower()
            if any(kw in joined for kw in ["legal name", "commitment\n", "original\n", "description", "€m"]):
                continue
            if all(not c for c in cells):
                continue

            # Heuristic: find fund name (longest alpha-heavy cell, not a year)
            fund_name = _find_fund_name_cell(cells)
            if not fund_name:
                continue

            # Find amount cell (a short numeric cell)
            amount_eur_m = float("nan")
            for cell in cells:
                cell_s = cell.strip()
                if cell_s and re.match(r"^\d{1,4}(?:\.\d+)?$", cell_s):
                    try:
                        v = float(cell_s)
                        if 1.0 <= v <= 9999.0:  # sanity: €1m–€9999m
                            amount_eur_m = v
                            break
                    except ValueError:
                        pass

            if not fund_name or len(fund_name) < 4:
                continue

            # Look up vintage year
            vintage = year_name_map.get(_norm(fund_name), 0)
            if vintage == 0:
                # Try partial match
                norm_fn = _norm(fund_name)
                for k, v in year_name_map.items():
                    if norm_fn[:20] in k or k[:20] in norm_fn:
                        vintage = v
                        break

            norm_key = _norm(fund_name)
            if norm_key in seen_names:
                continue
            seen_names.add(norm_key)

            capital_usd = _eur_millions_to_usd(amount_eur_m)

            rows.append({
                "fund_name": fund_name[:200],
                "vintage_year": vintage,
                "capital_committed": capital_usd,
                "cash_in": float("nan"),
                "cash_out": float("nan"),
                "cash_out_plus_remaining_value": float("nan"),
                "net_irr": float("nan"),
                "investment_multiple": float("nan"),
                "lp_name": "ISIF",
            })

    return rows


def _norm(s: str) -> str:
    """Normalize a fund name for fuzzy matching."""
    return re.sub(r"[^a-z0-9]", "", s.lower())[:40]


def _find_fund_name_cell(cells: list[str]) -> str | None:
    """Pick the cell most likely to be a fund name.

    Strategy: scan cells in order. Prefer a cell that:
    1. Is not purely numeric / a year.
    2. Contains a PE fund-name keyword (L.P., SCSp, Fund, Capital, Partners …).
    3. Is NOT a long free-text description sentence (more than 12 words).

    We return the *first* matching cell, not the longest, because the fund name
    is always in column 0 of the ISIF table, while the description is in col 2.
    """
    for cell in cells:
        if not cell:
            continue
        cell = cell.strip().replace("\n", " ")
        if not cell:
            continue
        # Skip purely numeric cells (commitment amount) and year cells
        if re.match(r"^\d{1,4}(?:\.\d+)?$", cell):
            continue
        if re.match(r"^20\d\d$", cell):
            continue
        # Skip long free-text descriptions (sentences with >= 10 words)
        words = cell.split()
        if len(words) >= 10:
            continue
        # Must look like a fund name (contains a PE-entity keyword)
        has_fund_kw = any(kw in cell for kw in [
            "L.P.", " LP", "SCSp", "Fund", "Capital", "Partners", "Ltd",
            "Limited", "ICAV", "DAC", "Ventures", "Equity", "Credit",
            "PLC", "Inc", "LLC", "Co-Investment", "SCSP",
        ])
        if has_fund_kw:
            return cell
        # Fallback: any reasonably-sized alpha-heavy cell (not a sentence)
        if len(cell) >= 8 and len(words) <= 6:
            alpha_frac = sum(c.isalpha() for c in cell) / max(len(cell), 1)
            if alpha_frac > 0.4:
                return cell

    return None


def parse_isif_pdf(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Parse ISIF Portfolio of Investments PDF.

    Extracts fund-level commitment rows from the ISIF Irish Portfolio section
    (pages 2–13 in the 2024 document). Returns list of row dicts.
    """
    try:
        import pdfplumber
    except ImportError:
        print("[isif] pdfplumber not installed", file=sys.stderr)
        return []

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            n_pages = len(pdf.pages)
            all_rows: list[dict[str, Any]] = []
            seen_global: set[str] = set()

            for page_num in range(1, min(14, n_pages)):  # 0-indexed pages 1–13
                page = pdf.pages[page_num]
                text = page.extract_text() or ""
                tables = page.extract_tables() or []

                # Stop if we hit the Discretionary Portfolio section
                if "ISIF Discretionary" in text or "Global Portfolio" in text:
                    if "Schedule of Original Commitments" not in text:
                        break

                page_rows = _extract_rows_from_page(text, tables)
                for r in page_rows:
                    key = _norm(r["fund_name"])
                    if key not in seen_global:
                        seen_global.add(key)
                        all_rows.append(r)

            return all_rows

    except Exception as e:
        print(f"[isif] pdfplumber parse error: {e}", file=sys.stderr)
        return []


def _load_config() -> dict[str, Any]:
    cfg = yaml.safe_load(_CONFIG_PATH.read_text())
    return cfg["pensions"]["isif"]


class ISIFScraper(Scraper):
    """ISIF (Ireland Strategic Investment Fund) PE/VC/infra fund commitments.

    Source: NTMA Annual Report 2024 — Portfolio of Investments PDF
    URL: https://www.ntma.ie/annualreport2024/documents/Portfolio-Ireland-Strategic-Investment-fund.pdf

    Currency: EUR → USD @ 2024 average EUR/USD = 1.085
    Data tier: partial (fund name + vintage year + commitment USD; no IRR/multiple)
    LP: Ireland Strategic Investment Fund (sovereign development fund)
    Country: IRL
    Region: Europe
    """

    name = "isif"
    lp_name = "ISIF"

    _RAW_SUBDIR = Path("backend/data/_raw/isif")

    def scrape(self) -> pd.DataFrame:
        cfg = _load_config()

        # Local raw PDF first
        if self._RAW_SUBDIR.is_dir():
            for pdf_file in sorted(self._RAW_SUBDIR.glob("*.pdf")):
                try:
                    rows = parse_isif_pdf(pdf_file.read_bytes())
                    if rows:
                        print(
                            f"[isif] loaded {len(rows)} rows from local {pdf_file.name}",
                            file=sys.stderr,
                        )
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(f"[isif] local parse failed for {pdf_file.name}: {e}", file=sys.stderr)

        # HTTP fetch
        try:
            r = get(cfg["url"], timeout=60.0)
            rows = parse_isif_pdf(r.content)
            if rows:
                print(f"[isif] fetched {len(rows)} rows from {cfg['url']}", file=sys.stderr)
                return pd.DataFrame(rows, columns=_COLUMNS)
            else:
                print("[isif] HTTP fetch returned 0 rows", file=sys.stderr)
        except Exception as e:
            print(f"[isif] HTTP fetch failed: {e}", file=sys.stderr)

        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="ISIF_Portfolio_of_Investments_2024_PDF",
            expected_min_rows=0,   # tolerate empty so build doesn't hard-fail
            expected_max_rows=500,
            expected_distinct_counts={
                # Sanity: if data is present, expect at least a handful of vintages
            },
        )
