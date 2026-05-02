"""Korea NPS (National Pension Service) scraper — STUB.

The Korea National Pension Service publishes an English-language Annual Report
at https://www.nps.or.kr/html/download/obligation/2024_NPS_SR_ENG.pdf and
maintains an investment management portal at https://fund.nps.or.kr/eng/.

The English annual report contains only aggregate alternative investment data
(e.g., "Alternative investments: 15.5% of total assets"). Fund-level private
equity partnership data is published in Korean-language supplementary annexes
without a machine-readable structure.

A full scraper would require:
  - Korean-language PDF parsing (pdfplumber + Korean OCR / text extraction)
  - Translation or direct regex over Korean fund names
  - Access to the full Korean annual report (not the abridged English version)

This stub returns an empty DataFrame and logs a warning so the build
continues without hard-failing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from backend.data_pipeline.base import Scraper, ScrapeContract


_COLUMNS = [
    "fund_name", "vintage_year", "capital_committed",
    "cash_in", "cash_out", "cash_out_plus_remaining_value",
    "net_irr", "investment_multiple", "lp_name",
]


class KoreaNPSScraper(Scraper):
    """Korea NPS stub scraper.

    The English annual report lacks per-fund PE detail; Korean annexes
    are not machine-readable without specialised parsing. Returns empty
    DataFrame. See configs/pension_urls.yaml `korea_nps` entry.
    """

    name = "korea_nps"
    lp_name = "Korea NPS"

    def scrape(self) -> pd.DataFrame:
        print(
            "[stub] Korea NPS: English annual report contains only aggregate PE data; "
            "Korean-language fund-level annexes require specialised parsing — skipping.",
            file=sys.stderr,
        )
        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="KoreaNPS_stub",
            expected_min_rows=0,
            expected_max_rows=1,
        )
