"""NYC TRS scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_nyc_trs import (
    NYCTRSScraper,
    _extract_rows_from_table,
)


def test_nyc_trs_parser_extracts_known_row():
    """Fixture table mimicking NYC TRS monthly PE supplemental details format."""
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "TVPI"],
        ["General Atlantic Fund I", "2018", "$100,000,000", "$95,000,000", "$60,000,000", "$130,000,000", "22.1%", "2.00x"],
        ["Permira Fund VIII", "2020", "$150,000,000", "$120,000,000", "$25,000,000", "$165,000,000", "16.3%", "1.58x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "General Atlantic Fund I"
    assert rows[0]["vintage_year"] == 2018
    assert rows[0]["capital_committed"] == pytest.approx(100_000_000.0)
    assert rows[0]["net_irr"] == pytest.approx(0.221)
    assert rows[0]["investment_multiple"] == pytest.approx(2.00)
    assert rows[0]["lp_name"] == "NYC TRS"


def test_nyc_trs_parser_skips_totals():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Total Private Equity", "", "$7,000,000,000", "", "", "", "", ""],
        ["Nordic Capital X", "2021", "$75,000,000", "$50,000,000", "$5,000,000", "$60,000,000", "9.5%", "1.30x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "Nordic Capital X"


def test_nyc_trs_parser_handles_missing_data():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Early Stage Venture Fund 2025", "2025", "$25,000,000", "$0", "$0", "$0", "N/M", "N/M"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert math.isnan(rows[0]["net_irr"])


def test_nyc_trs_scraper_constructs(tmp_path: Path):
    s = NYCTRSScraper(output_dir=tmp_path)
    assert s.name == "nyc_trs"
    assert s.lp_name == "NYC TRS"


def test_nyc_trs_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = NYCTRSScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(100)],
        "vintage_year": [2010 + (i % 15) for i in range(100)],
    })
    s.contract().validate(df)
