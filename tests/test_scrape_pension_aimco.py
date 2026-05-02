"""Tests for AIMCo scraper — network-free."""
from __future__ import annotations

from pathlib import Path

import math
import pytest

from backend.data_pipeline.scrape_pension_aimco import (
    AIMCoScraper,
    _extract_rows_from_table,
    _parse_currency_cad_millions,
    _parse_irr,
    _parse_multiple,
    _CAD_TO_USD,
)


# ── Parser-unit tests ─────────────────────────────────────────────────────────

def test_aimco_parser_extracts_known_row():
    """Fixture a hypothetical AIMCo PE fund table."""
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called (CAD $M)",
         "Distributions (CAD $M)", "NAV (CAD $M)", "Net IRR", "TVPI"],
        ["Hellman & Friedman Capital Partners XI", "2022", "350.0", "140.0",
         "10.0", "160.0", "12.9%", "1.21x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    r = rows[0]
    assert r["fund_name"] == "Hellman & Friedman Capital Partners XI"
    assert r["vintage_year"] == 2022
    assert r["capital_committed"] == pytest.approx(350.0 * 1_000_000.0 * _CAD_TO_USD)
    assert r["net_irr"] == pytest.approx(0.129)
    assert r["investment_multiple"] == pytest.approx(1.21)
    assert r["lp_name"] == "AIMCo"


def test_aimco_parser_skips_totals():
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Total PE Portfolio", "", "11800.0", "8000.0", "2000.0", "8500.0", "12.9%", "1.3x"],
        ["EQT IX", "2020", "200.0", "160.0", "40.0", "180.0", "14.2%", "1.38x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "EQT IX"


def test_aimco_parser_multiple_rows_with_nm():
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Nordic Capital X", "2022", "180.0", "60.0", "0.0", "65.0", "N/M", "N/M"],
        ["Cinven Fund VIII", "2019", "140.0", "130.0", "50.0", "140.0", "11.5%", "1.46x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert math.isnan(rows[0]["net_irr"])
    assert rows[1]["net_irr"] == pytest.approx(0.115)


# ── Currency / IRR / multiple parsers ─────────────────────────────────────────

def test_aimco_currency_cad_millions():
    assert _parse_currency_cad_millions("350.0") == pytest.approx(350.0 * 1e6 * _CAD_TO_USD)
    assert _parse_currency_cad_millions("$2,000.0") == pytest.approx(2000.0 * 1e6 * _CAD_TO_USD)
    assert math.isnan(_parse_currency_cad_millions("N/A"))
    assert math.isnan(_parse_currency_cad_millions(None))


def test_aimco_irr_parser():
    assert _parse_irr("12.9%") == pytest.approx(0.129)
    assert _parse_irr("-3.0%") == pytest.approx(-0.03)
    assert math.isnan(_parse_irr("N/M"))
    assert math.isnan(_parse_irr(""))


def test_aimco_multiple_parser():
    assert _parse_multiple("1.21x") == pytest.approx(1.21)
    assert _parse_multiple("2.00") == pytest.approx(2.00)
    assert math.isnan(_parse_multiple("N/M"))
    assert math.isnan(_parse_multiple(None))


# ── Scraper construction ───────────────────────────────────────────────────────

def test_aimco_scraper_constructs(tmp_path: Path):
    s = AIMCoScraper(output_dir=tmp_path)
    assert s.name == "aimco"
    assert s.lp_name == "AIMCo"


def test_aimco_scraper_returns_empty_without_raw_dir(tmp_path: Path):
    import pandas as pd
    s = AIMCoScraper(output_dir=tmp_path)
    s._RAW_SUBDIR = tmp_path / "nonexistent"
    df = s.scrape()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    expected_cols = {
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    }
    assert set(df.columns) == expected_cols


def test_aimco_contract_validates_empty(tmp_path: Path):
    import pandas as pd
    s = AIMCoScraper(output_dir=tmp_path)
    df = pd.DataFrame(columns=[
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    ])
    s.contract().validate(df)
