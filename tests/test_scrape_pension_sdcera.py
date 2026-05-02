"""SDCERA scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_sdcera import (
    SDCERAScraper,
    _extract_rows_from_table,
)


def test_sdcera_parser_extracts_known_row():
    """Fixture table mimicking SDCERA ACFR PE partnership schedule format."""
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "Fair Value", "Net IRR", "TVPI"],
        ["Advent International GPE X", "2019", "$150,000,000", "$135,000,000", "$55,000,000", "$200,000,000", "21.4%", "1.89x"],
        ["Francisco Partners VI", "2021", "$100,000,000", "$70,000,000", "$10,000,000", "$90,000,000", "12.2%", "1.43x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "Advent International GPE X"
    assert rows[0]["vintage_year"] == 2019
    assert rows[0]["capital_committed"] == pytest.approx(150_000_000.0)
    assert rows[0]["net_irr"] == pytest.approx(0.214)
    assert rows[0]["investment_multiple"] == pytest.approx(1.89)
    assert rows[0]["lp_name"] == "SDCERA"


def test_sdcera_parser_cash_out_plus_rv():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "Fair Value", "Net IRR", "TVPI"],
        ["Vista Equity Partners Fund VII", "2019", "$100,000,000", "$90,000,000", "$40,000,000", "$120,000,000", "18.5%", "1.78x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert rows[0]["cash_out_plus_remaining_value"] == pytest.approx(160_000_000.0)


def test_sdcera_parser_skips_totals():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "Fair Value", "Net IRR", "TVPI"],
        ["Total Private Equity", "", "$3,000,000,000", "", "", "", "", ""],
        ["Clearlake Capital Partners VIII", "2021", "$75,000,000", "$50,000,000", "$5,000,000", "$62,000,000", "11.3%", "1.34x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1


def test_sdcera_scraper_constructs(tmp_path: Path):
    s = SDCERAScraper(output_dir=tmp_path)
    assert s.name == "sdcera"
    assert s.lp_name == "SDCERA"


def test_sdcera_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = SDCERAScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(80)],
        "vintage_year": [2010 + (i % 14) for i in range(80)],
    })
    s.contract().validate(df)
