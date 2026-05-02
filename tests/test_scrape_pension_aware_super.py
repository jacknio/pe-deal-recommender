"""Tests for the Aware Super portfolio holdings disclosure scraper.

Network-free. Validates:
  - DataFrame extractor keeps PE / alternative rows, drops listed equity
  - CSV byte parser works end-to-end with fixture content
  - AUD value parsing handles edge cases
  - Scraper constructs correctly (name / lp_name / schema)
  - Contract validates an in-bounds DataFrame
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.scrape_pension_aware_super import (
    AwareSuperScraper,
    extract_rows_from_df,
    parse_aware_super_csv,
    _parse_aud,
)


# ── AUD parser ────────────────────────────────────────────────────────────────

def test_aware_parse_aud_basic():
    assert _parse_aud("300000000") == pytest.approx(300_000_000.0)
    assert _parse_aud(75_500_000.5) == pytest.approx(75_500_000.5)


def test_aware_parse_aud_handles_commas_and_symbols():
    assert _parse_aud("$450,000,000") == pytest.approx(450_000_000.0)


def test_aware_parse_aud_nan():
    assert math.isnan(_parse_aud(None))
    assert math.isnan(_parse_aud("N/A"))
    assert math.isnan(_parse_aud("-"))
    assert math.isnan(_parse_aud(""))
    assert math.isnan(_parse_aud(float("nan")))


# ── extract_rows_from_df ──────────────────────────────────────────────────────

def _make_aware_phd_df() -> pd.DataFrame:
    """Synthetic APRA PHD sheet for Aware Super High-Growth option."""
    return pd.DataFrame({
        "Investment Name": [
            "Advent International GPE X",       # PE → include
            "Stonepeak Infrastructure Partners IV",  # infra → include
            "Aware Super Property Trust",        # real estate → include
            "Westpac Banking Corporation",       # Australian shares → exclude
            "iShares MSCI World ETF",            # international equity → exclude
            "Grand Total",                       # skip
        ],
        "Asset Class": [
            "Private Equity",
            "Infrastructure",
            "Property",
            "Australian Shares",
            "International Shares",
            "",
        ],
        "% of Option": [
            "0.6%", "1.1%", "0.8%", "3.5%", "4.2%", "100%",
        ],
        "Market Value": [
            620_000_000,
            1_100_000_000,
            800_000_000,
            3_500_000_000,
            4_200_000_000,
            10_220_000_000,
        ],
    })


def test_aware_extract_keeps_pe_infra_property():
    df = _make_aware_phd_df()
    rows = extract_rows_from_df(df)
    names = [r["fund_name"] for r in rows]
    assert any("Advent" in n for n in names)
    assert any("Stonepeak" in n for n in names)
    assert any("Property Trust" in n for n in names)


def test_aware_extract_excludes_listed_equity():
    df = _make_aware_phd_df()
    rows = extract_rows_from_df(df)
    names = [r["fund_name"] for r in rows]
    assert not any("Westpac" in n for n in names)
    assert not any("iShares" in n for n in names)


def test_aware_extract_excludes_totals():
    df = _make_aware_phd_df()
    rows = extract_rows_from_df(df)
    names = [r["fund_name"] for r in rows]
    assert "Grand Total" not in names
    assert "Total" not in names


def test_aware_extract_schema():
    df = _make_aware_phd_df()
    rows = extract_rows_from_df(df)
    assert len(rows) >= 3
    required = {
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    }
    for r in rows:
        assert set(r.keys()) >= required
        assert r["lp_name"] == "Aware Super"
        assert r["vintage_year"] == 0
        assert math.isnan(r["net_irr"])
        assert math.isnan(r["investment_multiple"])


def test_aware_extract_capital_committed_value():
    df = _make_aware_phd_df()
    rows = extract_rows_from_df(df)
    advent = next(r for r in rows if "Advent" in r["fund_name"])
    assert advent["capital_committed"] == pytest.approx(620_000_000.0)


def test_aware_extract_empty_df():
    assert extract_rows_from_df(pd.DataFrame()) == []


# ── CSV byte parser ────────────────────────────────────────────────────────────

_FIXTURE_CSV = (
    "Investment Name,Asset Class,% of Option,Market Value\n"
    "Bain Capital Fund XIV,Private Equity,0.3%,300000000\n"
    "Global Infrastructure Fund III,Infrastructure,0.5%,500000000\n"
    "Commonwealth Bank,Australian Shares,2.5%,2500000000\n"
    "Subtotal Private Equity,,0.3%,300000000\n"
)


def test_aware_csv_parser_extracts_pe():
    rows = parse_aware_super_csv(_FIXTURE_CSV.encode("utf-8"))
    names = [r["fund_name"] for r in rows]
    assert any("Bain" in n for n in names)
    assert any("Infrastructure" in n for n in names)
    assert not any("Commonwealth Bank" in n for n in names)


def test_aware_csv_lp_name():
    rows = parse_aware_super_csv(_FIXTURE_CSV.encode("utf-8"))
    assert all(r["lp_name"] == "Aware Super" for r in rows)


def test_aware_csv_empty():
    assert parse_aware_super_csv(b"") == []


# ── Scraper construction + contract ───────────────────────────────────────────

def test_aware_super_scraper_constructs(tmp_path: Path):
    s = AwareSuperScraper(output_dir=tmp_path)
    assert s.name == "aware_super"
    assert s.lp_name == "Aware Super"


def test_aware_super_scraper_returns_df_on_no_source(tmp_path: Path):
    s = AwareSuperScraper(output_dir=tmp_path)
    s._RAW_SUBDIR = tmp_path / "nonexistent_raw"
    try:
        df = s.scrape()
        assert isinstance(df, pd.DataFrame)
        assert "fund_name" in df.columns
        assert "lp_name" in df.columns
    except Exception:
        pytest.fail("AwareSuperScraper.scrape() raised instead of returning empty DataFrame")


def test_aware_super_contract_validates_in_bounds(tmp_path: Path):
    s = AwareSuperScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(150)],
        "vintage_year": [0] * 150,
    })
    s.contract().validate(df)


def test_aware_super_contract_rejects_over_limit(tmp_path: Path):
    s = AwareSuperScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(2100)],
        "vintage_year": [0] * 2100,
    })
    with pytest.raises(ValueError, match="row count"):
        s.contract().validate(df)
