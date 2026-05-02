"""Tests for BCI scraper — network-free."""
from __future__ import annotations

from pathlib import Path

import math
import pytest

from backend.data_pipeline.scrape_pension_bci import (
    BCIScraper,
    _extract_rows_from_table,
    _parse_currency_cad_millions,
    _parse_irr,
    _parse_multiple,
    _CAD_TO_USD,
)


# ── Parser-unit tests ─────────────────────────────────────────────────────────

def test_bci_parser_extracts_known_row():
    """Fixture a hypothetical BCI PE fund table (from an Investment Inventory)."""
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called (CAD $M)",
         "Distributions (CAD $M)", "NAV (CAD $M)", "Net IRR", "TVPI"],
        ["Bain Capital Fund XIV", "2020", "300.0", "220.0", "80.0", "260.0", "15.2%", "1.55x"],
        ["Advent International GPE IX", "2019", "200.0", "190.0", "90.0", "180.0", "12.8%", "1.42x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2

    r0 = rows[0]
    assert r0["fund_name"] == "Bain Capital Fund XIV"
    assert r0["vintage_year"] == 2020
    assert r0["capital_committed"] == pytest.approx(300.0 * 1_000_000.0 * _CAD_TO_USD)
    assert r0["net_irr"] == pytest.approx(0.152)
    assert r0["investment_multiple"] == pytest.approx(1.55)
    assert r0["lp_name"] == "BCI"

    r1 = rows[1]
    assert r1["fund_name"] == "Advent International GPE IX"
    assert r1["vintage_year"] == 2019


def test_bci_parser_skips_totals():
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Total", "", "10000.0", "6000.0", "1500.0", "7000.0", "13.0%", "1.5x"],
        ["GTCR Fund XIV", "2021", "150.0", "80.0", "10.0", "90.0", "11.0%", "1.25x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "GTCR Fund XIV"


def test_bci_parser_handles_nm():
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["New Fund 2024", "2024", "100.0", "5.0", "0.0", "4.5", "N/M", "N/M"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert math.isnan(rows[0]["net_irr"])
    assert math.isnan(rows[0]["investment_multiple"])


# ── Currency / IRR / multiple parsers ─────────────────────────────────────────

def test_bci_currency_cad_millions():
    assert _parse_currency_cad_millions("300.0") == pytest.approx(300.0 * 1e6 * _CAD_TO_USD)
    assert math.isnan(_parse_currency_cad_millions("-"))
    assert math.isnan(_parse_currency_cad_millions(None))
    assert math.isnan(_parse_currency_cad_millions("N/A"))


def test_bci_irr_parser():
    assert _parse_irr("15.2%") == pytest.approx(0.152)
    assert math.isnan(_parse_irr("N/M"))
    assert math.isnan(_parse_irr(None))


def test_bci_multiple_parser():
    assert _parse_multiple("1.55x") == pytest.approx(1.55)
    assert _parse_multiple("1.0") == pytest.approx(1.0)
    assert math.isnan(_parse_multiple("N/M"))


# ── Scraper construction ───────────────────────────────────────────────────────

def test_bci_scraper_constructs(tmp_path: Path):
    s = BCIScraper(output_dir=tmp_path)
    assert s.name == "bci"
    assert s.lp_name == "BCI"


def test_bci_scraper_returns_empty_without_raw_dir(tmp_path: Path):
    import pandas as pd
    s = BCIScraper(output_dir=tmp_path)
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


def test_bci_contract_validates_empty(tmp_path: Path):
    import pandas as pd
    s = BCIScraper(output_dir=tmp_path)
    df = pd.DataFrame(columns=[
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    ])
    s.contract().validate(df)
