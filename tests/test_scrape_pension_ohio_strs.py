"""Ohio STRS scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_ohio_strs import (
    OhioSTRSScraper,
    _extract_rows_from_table,
)


def test_ohio_strs_parser_extracts_known_row():
    """Fixture table mimicking Ohio STRS ACFR PE fund schedule format."""
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "Fair Value", "Net IRR", "TVPI"],
        ["Carlyle Partners VIII", "2020", "$200,000,000", "$165,000,000", "$55,000,000", "$230,000,000", "18.3%", "1.73x"],
        ["Audax Private Equity V", "2018", "$100,000,000", "$95,000,000", "$70,000,000", "$115,000,000", "23.1%", "1.95x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "Carlyle Partners VIII"
    assert rows[0]["vintage_year"] == 2020
    assert rows[0]["capital_committed"] == pytest.approx(200_000_000.0)
    assert rows[0]["net_irr"] == pytest.approx(0.183)
    assert rows[0]["investment_multiple"] == pytest.approx(1.73)
    assert rows[0]["lp_name"] == "Ohio STRS"


def test_ohio_strs_parser_skips_totals():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "Fair Value", "Net IRR", "TVPI"],
        ["Total Private Equity", "", "$5,000,000,000", "", "", "", "", ""],
        ["Sofinnova Partners IX", "2021", "$50,000,000", "$30,000,000", "$2,000,000", "$38,000,000", "7.8%", "1.33x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1


def test_ohio_strs_parser_handles_nm():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "Fair Value", "Net IRR", "TVPI"],
        ["Fund 2025", "2025", "$25,000,000", "$2,000,000", "$0", "$2,050,000", "N/M", "N/M"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert math.isnan(rows[0]["net_irr"])


def test_ohio_strs_scraper_constructs(tmp_path: Path):
    s = OhioSTRSScraper(output_dir=tmp_path)
    assert s.name == "ohio_strs"
    assert s.lp_name == "Ohio STRS"


def test_ohio_strs_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = OhioSTRSScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(100)],
        "vintage_year": [2010 + (i % 15) for i in range(100)],
    })
    s.contract().validate(df)
