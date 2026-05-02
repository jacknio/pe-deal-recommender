"""CalPERS PEP Fund Performance scraper.

Parses the HTML data table on
https://www.calpers.ca.gov/investments/about-investment-office/investment-organization/pep-fund-performance
into a pd.DataFrame matching the pension-fund schema used by
backend/data_pipeline/build_dataset.py.

URL is loaded from configs/pension_urls.yaml so it can be swapped without
code changes. Scraper is pure HTML parsing — no file download, no browser
needed at runtime.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from bs4 import BeautifulSoup

from backend.data_pipeline.base import Scraper, ScrapeContract
from backend.data_pipeline.http import get


_CONFIG_PATH = Path("configs/pension_urls.yaml")


def _load_pension_config(key: str) -> dict[str, Any]:
    config = yaml.safe_load(_CONFIG_PATH.read_text())
    return config["pensions"][key]


def _parse_currency(raw: str) -> float:
    """Parse "$100,000,000" → 100_000_000.0. Empty / non-numeric → NaN."""
    if raw is None:
        return float("nan")
    s = raw.strip().replace("$", "").replace(",", "").replace("\u00a0", "")
    if not s:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _parse_irr(raw: str) -> float:
    """Parse "5.7%" → 0.057. "N/M" / empty → NaN."""
    if raw is None:
        return float("nan")
    s = raw.strip()
    if s.upper() in {"N/M", "N/A", ""}:
        return float("nan")
    m = re.match(r"^-?[\d.]+", s.replace(",", ""))
    if not m:
        return float("nan")
    try:
        return float(m.group(0)) / 100.0
    except ValueError:
        return float("nan")


def _parse_multiple(raw: str) -> float:
    """Parse "1.4x" → 1.4. "N/M" / empty → NaN."""
    if raw is None:
        return float("nan")
    s = raw.strip()
    if s.upper() in {"N/M", "N/A", ""}:
        return float("nan")
    m = re.match(r"^-?[\d.]+", s.replace(",", ""))
    if not m:
        return float("nan")
    try:
        return float(m.group(0))
    except ValueError:
        return float("nan")


def parse_calpers_html(html: str) -> pd.DataFrame:
    """Parse a CalPERS PEP Fund Performance page HTML into a DataFrame.

    Exposed as a module-level helper so tests can exercise it with a
    fixture HTML string without touching the network.
    """
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if table is None:
        raise ValueError("CalPERS: no <table> found in HTML")

    rows: list[dict[str, Any]] = []
    tbody = table.find("tbody") or table
    for tr in tbody.find_all("tr"):
        cells = tr.find_all(["td", "th"])
        if len(cells) < 8:
            continue
        texts = [c.get_text(strip=True) for c in cells]
        # Skip header / search-input rows — vintage year must be numeric
        try:
            vintage_year = int(texts[1])
        except (ValueError, IndexError):
            continue
        rows.append({
            "fund_name": texts[0],
            "vintage_year": vintage_year,
            "capital_committed": _parse_currency(texts[2]),
            "cash_in": _parse_currency(texts[3]),
            "cash_out": _parse_currency(texts[4]),
            "cash_out_plus_remaining_value": _parse_currency(texts[5]),
            "net_irr": _parse_irr(texts[6]),
            "investment_multiple": _parse_multiple(texts[7]),
            "lp_name": "CalPERS",
        })
    return pd.DataFrame(rows)


class CalPERSScraper(Scraper):
    name = "calpers"

    def __init__(self, output_dir: Path, config_key: str = "calpers"):
        super().__init__(output_dir)
        cfg = _load_pension_config(config_key)
        self.url = cfg["url"]
        self.lp_name = cfg["lp_name"]

    def scrape(self) -> pd.DataFrame:
        r = get(self.url)
        return parse_calpers_html(r.text)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="CalPERS_PEP_Fund_Performance",
            expected_min_rows=200,         # Conservative — CalPERS has ~500-1500
            expected_max_rows=5000,
            expected_distinct_counts={
                "vintage_year": (10, 60),  # Typical: ~30-40 years of PE history
            },
        )
