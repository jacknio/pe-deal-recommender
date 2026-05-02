"""Maryland SRPS scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_maryland_srps import (
    MarylandSRPSScraper,
    _extract_rows_from_table,
)


def test_maryland_srps_parser_extracts_known_row():
    """Fixture table mimicking Maryland SRPS CAFR PE schedule format."""
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Apax Fund X", "2019", "$400,000,000", "$360,000,000", "$150,000,000", "$480,000,000", "20.1%", "1.75x"],
        ["CVC Capital Partners VIII", "2020", "$250,000,000", "$175,000,000", "$40,000,000", "$235,000,000", "15.3%", "1.57x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "Apax Fund X"
    assert rows[0]["vintage_year"] == 2019
    assert rows[0]["capital_committed"] == pytest.approx(400_000_000.0)
    assert rows[0]["net_irr"] == pytest.approx(0.201)
    assert rows[0]["investment_multiple"] == pytest.approx(1.75)
    assert rows[0]["lp_name"] == "Maryland SRPS"


def test_maryland_srps_parser_skips_totals():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Total Private Equity", "", "$15,000,000,000", "", "", "", "", ""],
        ["EQT Fund XI", "2021", "$200,000,000", "$140,000,000", "$10,000,000", "$175,000,000", "11.4%", "1.32x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "EQT Fund XI"


def test_maryland_srps_scraper_constructs(tmp_path: Path):
    s = MarylandSRPSScraper(output_dir=tmp_path)
    assert s.name == "maryland_srps"
    assert s.lp_name == "Maryland SRPS"


def test_maryland_srps_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = MarylandSRPSScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(120)],
        "vintage_year": [2010 + (i % 14) for i in range(120)],
    })
    s.contract().validate(df)
