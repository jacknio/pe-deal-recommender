"""Future Fund (Australia) scraper — STUB.

The Future Fund publishes quarterly portfolio update PDFs at:
  https://www.futurefund.gov.au/investment/investment-performance/portfolio-updates

These PDFs disclose asset-class aggregate allocations only (e.g., "Private
Equity 16.4% of portfolio"). No per-fund partnership commitment data is
disclosed in any public document. A full scraper would require either:
  - A Freedom of Information (FOI) request to the Future Fund Board of Guardians
  - Direct engagement with the investor relations team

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


class FutureFundAUScraper(Scraper):
    """Future Fund (Australia) stub scraper.

    No per-fund PE commitment data is publicly available. Returns empty
    DataFrame. See configs/pension_urls.yaml `future_fund_au` entry for
    the skip rationale.
    """

    name = "future_fund_au"
    lp_name = "Future Fund"

    def scrape(self) -> pd.DataFrame:
        print(
            "[stub] Future Fund (Australia): quarterly PDFs contain only asset-class "
            "aggregates — no per-fund PE commitment data publicly available; skipping.",
            file=sys.stderr,
        )
        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="FutureFund_AU_stub",
            expected_min_rows=0,
            expected_max_rows=1,
        )
