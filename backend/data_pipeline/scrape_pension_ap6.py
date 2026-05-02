"""AP6 (Sjätte AP-fonden / Sixth Swedish National Pension Fund) scraper.

Source: AP6 Holdings List (Innehavslista) — "Equities and holdings in unlisted
funds and companies" published annually by AP2 (AP6 was merged into AP2 in 2025).

URL (2025 holdings, last published):
  https://ap2.se/wp-content/uploads/2026/02/AP6-Innehavslista_Aktier-och-andelar_2025-12-31.pdf

AP6 was a PE-only Swedish buffer fund, 100% allocated to private equity (buyout,
co-investments, venture/growth, secondaries). As of end-2025 it has been wound down
and merged into AP2. The holdings list discloses fund names and capital share %
but NOT commitment amounts, IRR, or multiples (Swedish funds have partial disclosure).

Data tier: thin — fund name present; vintage_year inferred from fund sequence name
where possible; capital_committed = NaN (not disclosed); IRR/multiple = NaN.

Currency: SEK. No USD conversion required (amounts not disclosed).
AUM note: AP6 reported SEK 77.1bn at end-2024 (≈ USD 6.9bn at 2024 avg SEK/USD 0.090).

Country: SWE  |  Region: Europe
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

# Known fund-name→vintage mappings for AP6 portfolio members whose names encode the year
# (e.g. "EQT VIII" → 2015, "AlpInvest Secondaries Fund VI" → 2016)
# This is supplementary; most vintages are inferred via regex on the roman/arabic suffix.
_KNOWN_VINTAGES: dict[str, int] = {
    "accent equity 2012": 2012,
    "ae intressenter kb (accent equity 2008": 2008,
}


def _infer_vintage_from_name(name: str) -> int:
    """Try to infer vintage year from fund name.

    Heuristics:
    - 4-digit year in name: "Accent Equity 2012 L.P." → 2012
    - Roman numeral suffix hinting at sequence: map I→2005, II→2007, ..., X→2019
      (approximate — different GPs have different cadences)
    - If nothing found, return 0 (unknown).
    """
    # 4-digit year embedded
    m = re.search(r"\b(20\d\d|199\d)\b", name)
    if m:
        return int(m.group(1))

    # Known mappings (lower-normalized)
    norm = name.lower().strip()
    for kw, yr in _KNOWN_VINTAGES.items():
        if norm.startswith(kw):
            return yr

    # Roman numeral → approximate vintage (coarse mapping)
    roman_map = {
        "i": 2005, "ii": 2007, "iii": 2009, "iv": 2011, "v": 2012,
        "vi": 2014, "vii": 2015, "viii": 2016, "ix": 2018, "x": 2019,
        "xi": 2021, "xii": 2022, "xiii": 2023,
    }
    # Look for trailing roman numeral in the name
    m_roman = re.search(
        r"\b(xiii|xii|xi|x|ix|viii|vii|vi|v|iv|iii|ii|i)\b",
        name.lower(),
    )
    if m_roman:
        return roman_map.get(m_roman.group(1), 0)

    return 0


def _extract_rows_from_pdf_text(text: str) -> list[dict[str, Any]]:
    """Extract fund rows from AP6 holdings list text.

    The document is a simple line-by-line list:
      Fund Name  [tab or spaces]  Capital share %
    or:
      Fund Name  Pending information on capital share

    We extract all lines that look like fund names (they're long enough and
    don't look like headers).
    """
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    lines = text.split("\n")

    in_funds_section = False

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Detect section start
        if "Funds" in line and "Capital share" in line:
            in_funds_section = True
            continue

        # Skip header lines
        if any(kw in line for kw in [
            "Sjätte AP-fonden", "AP6", "Equities and holdings",
            "Total holdings", "Equities", "Co-investments",
            "Capital share", "Holdings", "In liquidation",
        ]):
            continue

        # Switch to equities section → stop PE extraction
        if re.match(r"^[A-Z][a-z]+ [A-Z]", line) and "%" not in line and len(line) < 20:
            # Possible country header like "United States" or company name
            pass  # Keep going — equities also relevant to ignore

        if not in_funds_section:
            # Look for first fund-like line
            if re.search(r"\b(Fund|Partners|Capital|Equity|Ventures|L\.P\.|LP|SCSp|AB|KB)\b", line):
                in_funds_section = True

        if not in_funds_section:
            continue

        # Strip trailing percentage or "Pending..." annotations
        clean = re.sub(r"\s+\d+,\d+%$", "", line).strip()
        clean = re.sub(r"\s+Pending.*$", "", clean).strip()
        clean = re.sub(r"\s+In liquidation$", "", clean).strip()
        clean = re.sub(r"\s+\d+\.\d+%$", "", clean).strip()

        if not clean or len(clean) < 5:
            continue

        # Must look like a fund name
        if not re.search(r"\b(Fund|Partners|Capital|Equity|Ventures|L\.P\.|SCSp|AB|KB|BV|LP|LLC|Feeder|Co-Invest|Investment)\b", clean):
            continue

        norm_key = re.sub(r"[^a-z0-9]", "", clean.lower())[:50]
        if norm_key in seen:
            continue
        seen.add(norm_key)

        vintage = _infer_vintage_from_name(clean)

        rows.append({
            "fund_name": clean[:200],
            "vintage_year": vintage,
            "capital_committed": float("nan"),  # not disclosed
            "cash_in": float("nan"),
            "cash_out": float("nan"),
            "cash_out_plus_remaining_value": float("nan"),
            "net_irr": float("nan"),
            "investment_multiple": float("nan"),
            "lp_name": "AP6",
        })

    return rows


def parse_ap6_pdf(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Parse AP6 Holdings List PDF (AP6-Innehavslista)."""
    try:
        import pdfplumber
    except ImportError:
        print("[ap6] pdfplumber not installed", file=sys.stderr)
        return []

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            all_text = ""
            for page in pdf.pages:
                text = page.extract_text() or ""
                all_text += text + "\n"
    except Exception as e:
        print(f"[ap6] pdfplumber failed: {e}", file=sys.stderr)
        return []

    return _extract_rows_from_pdf_text(all_text)


def _load_config() -> dict[str, Any]:
    cfg = yaml.safe_load(_CONFIG_PATH.read_text())
    return cfg["pensions"]["ap6"]


class AP6Scraper(Scraper):
    """AP6 (Sixth Swedish National Pension Fund) PE fund holdings scraper.

    Extracts fund names from the AP6 Holdings List PDF. This is a thin-tier
    source: commitment amounts, IRR, and multiples are not publicly disclosed.
    Fund names and inferred vintages are extracted. capital_committed = NaN.

    Source: AP2 website (AP6 merged into AP2 in 2025)
    URL: https://ap2.se/wp-content/uploads/2026/02/AP6-Innehavslista_Aktier-och-andelar_2025-12-31.pdf
    Currency: SEK (amounts not disclosed)
    Country: SWE  |  Region: Europe
    """

    name = "ap6"
    lp_name = "AP6"

    _RAW_SUBDIR = Path("backend/data/_raw/ap6")

    def scrape(self) -> pd.DataFrame:
        cfg = _load_config()

        # Local raw PDF first
        if self._RAW_SUBDIR.is_dir():
            for pdf_file in sorted(self._RAW_SUBDIR.glob("*.pdf")):
                try:
                    rows = parse_ap6_pdf(pdf_file.read_bytes())
                    if rows:
                        print(
                            f"[ap6] loaded {len(rows)} rows from local {pdf_file.name}",
                            file=sys.stderr,
                        )
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(f"[ap6] local parse failed for {pdf_file.name}: {e}", file=sys.stderr)

        # HTTP fetch
        try:
            r = get(cfg["url"], timeout=60.0)
            rows = parse_ap6_pdf(r.content)
            print(f"[ap6] fetched {len(rows)} rows from HTTP", file=sys.stderr)
            return pd.DataFrame(rows, columns=_COLUMNS) if rows else pd.DataFrame(columns=_COLUMNS)
        except Exception as e:
            print(f"[ap6] HTTP fetch failed: {e}", file=sys.stderr)

        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="AP6_Innehavslista_Holdings_PDF",
            expected_min_rows=0,
            expected_max_rows=300,
        )
