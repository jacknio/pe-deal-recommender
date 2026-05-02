"""SFERS scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_sfers import (
    SFERSScraper,
    _extract_rows_from_table,
)


def test_sfers_parser_extracts_known_row():
    """Fixture table mimicking SFERS board meeting PE update format."""
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "Fair Value", "Net IRR", "TVPI"],
        ["Fortress Credit Opportunity Fund VI", "2022", "$75,000,000", "$45,000,000", "$5,000,000", "$52,000,000", "8.5%", "1.27x"],
        ["Resurgens Technology Partners III", "2023", "$35,000,000", "$10,000,000", "$0", "$11,000,000", "N/M", "N/M"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "Fortress Credit Opportunity Fund VI"
    assert rows[0]["vintage_year"] == 2022
    assert rows[0]["capital_committed"] == pytest.approx(75_000_000.0)
    assert rows[0]["net_irr"] == pytest.approx(0.085)
    assert rows[0]["investment_multiple"] == pytest.approx(1.27)
    assert rows[0]["lp_name"] == "SFERS"


def test_sfers_parser_handles_nm():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "Fair Value", "Net IRR", "TVPI"],
        ["New Fund 2024", "2024", "$20,000,000", "$2,000,000", "$0", "$2,100,000", "N/M", "N/M"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert math.isnan(rows[0]["net_irr"])
    assert math.isnan(rows[0]["investment_multiple"])


def test_sfers_parser_skips_totals():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "Fair Value", "Net IRR", "TVPI"],
        ["Total Private Equity", "", "$5,000,000,000", "", "", "", "", ""],
        ["OrbiMed Advisors Fund VIII", "2021", "$50,000,000", "$35,000,000", "$8,000,000", "$45,000,000", "14.3%", "1.51x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1


def test_sfers_scraper_constructs(tmp_path: Path):
    s = SFERSScraper(output_dir=tmp_path)
    assert s.name == "sfers"
    assert s.lp_name == "SFERS"


def test_sfers_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = SFERSScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(80)],
        "vintage_year": [2012 + (i % 12) for i in range(80)],
    })
    s.contract().validate(df)
