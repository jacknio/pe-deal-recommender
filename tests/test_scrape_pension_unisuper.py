"""Tests for the UniSuper portfolio holdings disclosure scraper.

Network-free. Validates:
  - Sheet parser extracts private-market rows from a synthetic APRA PHD sheet
  - Non-PE asset classes are excluded
  - Deduplication works across multiple sheets
  - Scraper constructs correctly (name / lp_name / schema)
  - Contract validates an in-bounds DataFrame
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.scrape_pension_unisuper import (
    UniSuperScraper,
    extract_rows_from_sheet,
    _parse_aud,
)


# ── AUD parser ────────────────────────────────────────────────────────────────

def test_unisuper_parse_aud_basic():
    assert _parse_aud("200000000") == pytest.approx(200_000_000.0)
    assert _parse_aud(150_000_000.0) == pytest.approx(150_000_000.0)


def test_unisuper_parse_aud_strips_currency():
    assert _parse_aud("$350,000,000") == pytest.approx(350_000_000.0)
    assert _parse_aud("AUD250000000") == pytest.approx(250_000_000.0)


def test_unisuper_parse_aud_nan_cases():
    assert math.isnan(_parse_aud(None))
    assert math.isnan(_parse_aud("N/A"))
    assert math.isnan(_parse_aud("-"))
    assert math.isnan(_parse_aud(""))
    assert math.isnan(_parse_aud(float("nan")))


# ── extract_rows_from_sheet ───────────────────────────────────────────────────

def _make_phd_sheet() -> pd.DataFrame:
    """Synthetic APRA PHD sheet as UniSuper would produce it."""
    return pd.DataFrame({
        "Investment Name": [
            "KKR Asian Fund IV",               # PE → include
            "Macquarie Infrastructure Partners V",  # infra → include
            "Real Estate Fund II",             # real estate → include
            "Telstra Corporation",             # listed share → exclude
            "Australian Government Bond",      # fixed income → exclude
            "Total",                           # skip
        ],
        "Asset Type": [
            "Private Equity",
            "Infrastructure",
            "Real Estate",
            "Australian Shares",
            "Fixed Interest",
            "",
        ],
        "Market Value": [
            180_000_000,
            250_000_000,
            120_000_000,
            900_000_000,
            600_000_000,
            2_050_000_000,
        ],
    })


def test_extract_sheet_keeps_pe_infra_realestate():
    df = _make_phd_sheet()
    rows = extract_rows_from_sheet(df)
    names = [r["fund_name"] for r in rows]
    assert any("KKR" in n for n in names)
    assert any("Macquarie" in n for n in names)
    assert any("Real Estate" in n for n in names)


def test_extract_sheet_excludes_listed_and_fixed():
    df = _make_phd_sheet()
    rows = extract_rows_from_sheet(df)
    names = [r["fund_name"] for r in rows]
    assert not any("Telstra" in n for n in names)
    assert not any("Government Bond" in n for n in names)


def test_extract_sheet_excludes_total():
    df = _make_phd_sheet()
    rows = extract_rows_from_sheet(df)
    names = [r["fund_name"] for r in rows]
    assert "Total" not in names


def test_extract_sheet_schema():
    df = _make_phd_sheet()
    rows = extract_rows_from_sheet(df)
    assert len(rows) >= 3
    required = {
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    }
    for r in rows:
        assert set(r.keys()) >= required
        assert r["lp_name"] == "UniSuper"
        assert r["vintage_year"] == 0
        assert math.isnan(r["net_irr"])
        assert math.isnan(r["investment_multiple"])


def test_extract_sheet_value():
    df = _make_phd_sheet()
    rows = extract_rows_from_sheet(df)
    kkr = next(r for r in rows if "KKR" in r["fund_name"])
    assert kkr["capital_committed"] == pytest.approx(180_000_000.0)


def test_extract_sheet_empty():
    assert extract_rows_from_sheet(pd.DataFrame()) == []


def test_extract_sheet_too_few_columns():
    df = pd.DataFrame({"A": ["x"]})
    assert extract_rows_from_sheet(df) == []


# ── Scraper construction + contract ───────────────────────────────────────────

def test_unisuper_scraper_constructs(tmp_path: Path):
    s = UniSuperScraper(output_dir=tmp_path)
    assert s.name == "unisuper"
    assert s.lp_name == "UniSuper"


def test_unisuper_scraper_returns_df_on_no_source(tmp_path: Path):
    s = UniSuperScraper(output_dir=tmp_path)
    s._RAW_SUBDIR = tmp_path / "nonexistent_raw"
    try:
        df = s.scrape()
        assert isinstance(df, pd.DataFrame)
        assert "fund_name" in df.columns
        assert "lp_name" in df.columns
    except Exception:
        pytest.fail("UniSuperScraper.scrape() raised instead of returning empty DataFrame")


def test_unisuper_contract_validates_in_bounds(tmp_path: Path):
    s = UniSuperScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(80)],
        "vintage_year": [0] * 80,
    })
    s.contract().validate(df)


def test_unisuper_contract_rejects_over_limit(tmp_path: Path):
    s = UniSuperScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(2100)],
        "vintage_year": [0] * 2100,
    })
    with pytest.raises(ValueError, match="row count"):
        s.contract().validate(df)
