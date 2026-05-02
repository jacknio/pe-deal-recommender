"""NJ DOI scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_nj_doi import (
    NJDOIScraper,
    _extract_rows_from_table,
    _parse_currency,
    _parse_irr,
    _parse_multiple,
)


def test_nj_doi_parser_extracts_known_row():
    """Fixture table mimicking NJ DOI Investment Reporting Package PE section."""
    fixture = [
        ["Fund Name", "Vintage", "Commitment", "Funded", "Remaining", "Distributions", "Net IRR", "Multiple"],
        ["Hellman & Friedman Capital Partners X", "2021", "250000000", "175000000", "75000000", "50000000", "18.5%", "1.52x"],
        ["Silver Lake Partners VII", "2020", "300000000", "270000000", "30000000", "90000000", "22.3%", "1.73x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "Hellman & Friedman Capital Partners X"
    assert rows[0]["vintage_year"] == 2021
    assert rows[0]["capital_committed"] == pytest.approx(250_000_000.0)
    assert rows[0]["net_irr"] == pytest.approx(0.185)
    assert rows[0]["investment_multiple"] == pytest.approx(1.52)
    assert rows[0]["lp_name"] == "NJ DOI"


def test_nj_doi_parser_skips_totals():
    fixture = [
        ["Fund Name", "Vintage", "Commitment", "Funded", "Remaining", "Distributions", "Net IRR", "Multiple"],
        ["Total Private Equity", "", "5000000000", "", "", "", "", ""],
        ["Vista Equity Partners Fund VIII", "2019", "200000000", "180000000", "20000000", "75000000", "19.1%", "1.68x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "Vista Equity Partners Fund VIII"


def test_nj_doi_parser_handles_nm_irr():
    fixture = [
        ["Fund Name", "Vintage", "Commitment", "Funded", "Remaining", "Distributions", "Net IRR", "Multiple"],
        ["Emerging Fund 2024", "2024", "50000000", "5000000", "45000000", "0", "N/M", "N/M"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert math.isnan(rows[0]["net_irr"])
    assert math.isnan(rows[0]["investment_multiple"])


def test_parse_currency_nj():
    assert _parse_currency("250000000") == pytest.approx(250_000_000.0)
    assert _parse_currency("$250,000,000") == pytest.approx(250_000_000.0)
    assert math.isnan(_parse_currency("N/A"))
    assert math.isnan(_parse_currency(None))


def test_parse_irr_nj():
    assert _parse_irr("18.5%") == pytest.approx(0.185)
    assert math.isnan(_parse_irr("-"))
    assert math.isnan(_parse_irr("N/M"))


def test_parse_multiple_nj():
    assert _parse_multiple("1.52x") == pytest.approx(1.52)
    assert _parse_multiple("2.10") == pytest.approx(2.10)
    assert math.isnan(_parse_multiple(""))


def test_nj_doi_scraper_constructs(tmp_path: Path):
    s = NJDOIScraper(output_dir=tmp_path)
    assert s.name == "nj_doi"
    assert s.lp_name == "NJ DOI"


def test_nj_doi_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = NJDOIScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(150)],
        "vintage_year": [2015 + (i % 10) for i in range(150)],
    })
    s.contract().validate(df)
