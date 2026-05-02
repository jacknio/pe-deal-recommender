"""CPPIB Private Equity relationships parser.

Parses the CPPIB PE holdings text file emitted from the browser-rendered
HTML page at
https://www.cppinvestments.com/wp-content/uploads/YYYY/MM/PI_Holdings_EN_*.html
(CPPIB's public discloses fund relationships every quarter; the exact
URL changes).

Emits per-fund rows with vintage + commitment + paid-in-capital.
Realized IRR and realized multiple are NOT in CPPIB's disclosures by
policy — those columns are present but always null.

Usage (once wired into enrich_lp_realized_irr.py):
    from backend.data_pipeline.scrape_pension_cppib_pe import CPPIBPrivateEquityParser
    df = CPPIBPrivateEquityParser().run()
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


_DEFAULT_RAW_DIR = Path("backend/data/_raw/cppib")


def parse_cppib_pe_holdings(text: str) -> pd.DataFrame:
    """Parse one pipe-delimited CPPIB PE holdings text document.

    Returns a DataFrame with columns: fund_name, currency, vintage_year,
    deal_commitment, paid_in_capital. Rows that don't have exactly 5
    pipe-separated fields, or whose vintage year or numeric fields fail
    to parse, are silently dropped.
    """
    rows: list[dict] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 5:
            continue
        # Skip the column header itself
        if parts[0].lower() == "relationship":
            continue
        name, currency, vintage_s, commit_s, paid_s = parts
        try:
            vintage = int(vintage_s)
            commit = float(commit_s.replace(",", ""))
            paid = float(paid_s.replace(",", ""))
        except ValueError:
            continue
        # Sanity ranges: CPPIB's oldest fund dates around 2001, youngest 2026.
        if not (1980 <= vintage <= 2030):
            continue
        rows.append({
            "fund_name": name,
            "currency": currency,
            "vintage_year": vintage,
            "deal_commitment": commit,
            "paid_in_capital": paid,
        })
    return pd.DataFrame(rows, columns=[
        "fund_name", "currency", "vintage_year",
        "deal_commitment", "paid_in_capital",
    ])


class CPPIBPrivateEquityParser:
    """Reads every .txt under backend/data/_raw/cppib/ and concatenates
    their parsed rows. Adds realized_irr + realized_multiple columns as
    nulls (CPPIB does not disclose these).
    """

    def __init__(self, raw_dir: Path | None = None):
        self.raw_dir = Path(raw_dir) if raw_dir is not None else _DEFAULT_RAW_DIR

    def run(self) -> pd.DataFrame:
        frames = []
        if self.raw_dir.exists():
            for path in sorted(self.raw_dir.glob("*.txt")):
                text = path.read_text(encoding="utf-8")
                frames.append(parse_cppib_pe_holdings(text))
        if frames:
            df = pd.concat(frames, ignore_index=True)
        else:
            df = pd.DataFrame(columns=[
                "fund_name", "currency", "vintage_year",
                "deal_commitment", "paid_in_capital",
            ])
        df["realized_irr"] = None
        df["realized_multiple"] = None
        return df
