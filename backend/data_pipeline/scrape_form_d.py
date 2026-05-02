"""SEC EDGAR Form D scraper — named private placements (PE/VC funds + others).

Uses EDGAR's full-text search API (efts.sec.gov) — official, free, no rate
limit beyond ~10 req/sec courtesy. Output schema matches the funds table
columns required by Profile Contract v1.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from backend.data_pipeline.base import Scraper, ScrapeContract
from backend.data_pipeline.http import get


SEARCH_URL = "https://efts.sec.gov/LATEST/search-index?q=&forms=D"


def _fetch_search_page(start: date, end: date, page_from: int) -> dict:
    url = f"{SEARCH_URL}&dateRange=custom&startdt={start.isoformat()}&enddt={end.isoformat()}&from={page_from}"
    r = get(url)
    return r.json()


class FormDScraper(Scraper):
    name = "form_d"

    def __init__(self, output_dir: Path, start_year: int = 2014, end_year: int = 2024):
        super().__init__(output_dir)
        self.start_year = start_year
        self.end_year = end_year

    def scrape(self) -> pd.DataFrame:
        rows: list[dict] = []
        for year in range(self.start_year, self.end_year + 1):
            for half_start_month in (1, 7):
                start = date(year, half_start_month, 1)
                end = date(year, half_start_month + 5, 28)
                page = 0
                while True:
                    data = _fetch_search_page(start, end, page)
                    hits = data.get("hits", {}).get("hits", [])
                    if not hits:
                        break
                    for h in hits:
                        src = h.get("_source", {})
                        accession = src.get("adsh", "")
                        cik = src.get("ciks", [None])[0]
                        rows.append({
                            "fund_id_temp": accession.replace("-", ""),
                            "name": src.get("display_names", [""])[0] if src.get("display_names") else "",
                            "gp_firm_name_raw": src.get("display_names", [""])[0] if src.get("display_names") else "",
                            "filing_date": src.get("file_date", ""),
                            "vintage_year": year,
                            "vintage_half": "H1" if half_start_month == 1 else "H2",
                            "cik": cik,
                            "accession_number": accession,
                        })
                    if len(hits) < 10:
                        break
                    page += 10
                    if page > 200:  # politeness cap
                        break
        return pd.DataFrame(rows)

    def contract(self) -> ScrapeContract:
        years = self.end_year - self.start_year + 1
        return ScrapeContract(
            source_name="SEC_EDGAR_Form_D",
            expected_min_rows=years * 200,
            expected_max_rows=years * 50_000,
            expected_distinct_counts={
                "vintage_year": (1, years),
                "vintage_half": (1, 2),
            },
        )
