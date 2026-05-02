"""Tests for the NZ Super Fund portfolio holdings scraper.

Network-free. Validates:
  - Parser extracts private-market rows from a synthetic XLSX-like DataFrame
  - Rows with non-PE asset classes are excluded
  - Scraper constructs correctly (name / lp_name / schema)
  - Contract validates an in-bounds DataFrame
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.scrape_pension_nz_super import (
    NZSuperScraper,
    extract_rows_from_dataframe,
    _parse_nzd_millions,
    _parse_raw_value,
    _is_private_market_row,
)


# ── Parser unit tests ──────────────────────────────────────────────────────────

def test_parse_nzd_millions_basic():
    assert _parse_nzd_millions("100.0") == pytest.approx(100_000_000.0)
    assert _parse_nzd_millions("250") == pytest.approx(250_000_000.0)


def test_parse_nzd_millions_strips_currency_symbols():
    assert _parse_nzd_millions("NZ$500.5") == pytest.approx(500_500_000.0)
    assert _parse_nzd_millions("$200") == pytest.approx(200_000_000.0)


def test_parse_nzd_millions_handles_nan_and_none():
    assert math.isnan(_parse_nzd_millions(None))
    assert math.isnan(_parse_nzd_millions("N/A"))
    assert math.isnan(_parse_nzd_millions("-"))
    assert math.isnan(_parse_nzd_millions(""))


def test_parse_raw_value_basic():
    assert _parse_raw_value(123_456_789.0) == pytest.approx(123_456_789.0)
    assert _parse_raw_value("50000000") == pytest.approx(50_000_000.0)


def test_is_private_market_row_matches_pe_keywords():
    assert _is_private_market_row("Blackstone Capital Partners IX", "")
    assert _is_private_market_row("", "Private Equity")
    assert _is_private_market_row("Global Infra Fund III", "Infrastructure")
    assert _is_private_market_row("NB Co-Investment", "Alternative Assets")


def test_is_private_market_row_rejects_listed_equities():
    assert not _is_private_market_row("Apple Inc.", "Listed Equities")
    assert not _is_private_market_row("BHP Group", "Australian Shares")
    assert not _is_private_market_row("US Treasury Bond", "Fixed Income")


# ── extract_rows_from_dataframe ────────────────────────────────────────────────

def _make_fixture_df() -> pd.DataFrame:
    """Minimal synthetic NZ Super XLSX DataFrame."""
    return pd.DataFrame({
        "Investment Name": [
            "Blackstone Capital Partners IX",       # PE fund → include
            "Global Infrastructure Partners IV",    # infra → include
            "Apple Inc.",                           # listed equity → exclude
            "US Treasury Bond 2030",                # fixed income → exclude
            "NB Co-Investment Fund III",            # co-invest / alternative → include
            "Total",                                # total row → exclude
        ],
        "Asset Class": [
            "Private Equity",
            "Infrastructure",
            "Listed Equities",
            "Fixed Income",
            "Alternative Assets",
            "",
        ],
        "Market Value": [
            150_000_000,
            200_000_000,
            500_000_000,
            100_000_000,
            75_000_000,
            1_025_000_000,
        ],
    })


def test_extract_rows_keeps_pe_rows():
    df = _make_fixture_df()
    rows = extract_rows_from_dataframe(df)
    names = [r["fund_name"] for r in rows]
    assert any("Blackstone" in n for n in names)
    assert any("Infrastructure" in n for n in names)
    assert any("Co-Investment" in n for n in names)


def test_extract_rows_excludes_listed_equities_and_fixed_income():
    df = _make_fixture_df()
    rows = extract_rows_from_dataframe(df)
    names = [r["fund_name"] for r in rows]
    assert not any("Apple" in n for n in names)
    assert not any("Treasury" in n for n in names)


def test_extract_rows_excludes_total_row():
    df = _make_fixture_df()
    rows = extract_rows_from_dataframe(df)
    names = [r["fund_name"] for r in rows]
    assert "Total" not in names


def test_extract_rows_schema_compliance():
    df = _make_fixture_df()
    rows = extract_rows_from_dataframe(df)
    assert len(rows) >= 3
    required = {
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    }
    for r in rows:
        assert set(r.keys()) >= required
        assert r["lp_name"] == "NZ Super"
        assert r["vintage_year"] == 0          # not published
        assert math.isnan(r["net_irr"])        # not published
        assert math.isnan(r["investment_multiple"])  # not published


def test_extract_rows_capital_committed_value():
    df = _make_fixture_df()
    rows = extract_rows_from_dataframe(df)
    blackstone_row = next(r for r in rows if "Blackstone" in r["fund_name"])
    # Market value column is used directly (no millions multiplier for raw numeric)
    assert blackstone_row["capital_committed"] == pytest.approx(150_000_000.0)


def test_extract_rows_empty_df():
    rows = extract_rows_from_dataframe(pd.DataFrame())
    assert rows == []


# ── Scraper construction + contract ───────────────────────────────────────────

def test_nz_super_scraper_constructs(tmp_path: Path):
    s = NZSuperScraper(output_dir=tmp_path)
    assert s.name == "nz_super"
    assert s.lp_name == "NZ Super"


def test_nz_super_scraper_returns_empty_without_source(tmp_path: Path):
    """Without a local raw file or network, scraper must return empty (not raise)."""
    s = NZSuperScraper(output_dir=tmp_path)
    # Override _RAW_SUBDIR to a non-existent path so local check short-circuits
    s._RAW_SUBDIR = tmp_path / "nonexistent_raw"
    # We cannot hit the network in tests, so we monkeypatch scrape() only if
    # the file doesn't exist — since the HTTP call will fail in test env,
    # we just verify the scraper returns a DataFrame (possibly empty)
    # and doesn't raise.
    try:
        df = s.scrape()
        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == [
            "fund_name", "vintage_year", "capital_committed",
            "cash_in", "cash_out", "cash_out_plus_remaining_value",
            "net_irr", "investment_multiple", "lp_name",
        ]
    except Exception:
        # If HTTP failed (expected in test env), that's acceptable — but the
        # scraper must have caught it internally. This path should not be reached.
        pytest.fail("NZSuperScraper.scrape() raised instead of returning empty DataFrame")


def test_nz_super_contract_validates_in_bounds(tmp_path: Path):
    s = NZSuperScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(50)],
        "vintage_year": [0] * 50,
    })
    s.contract().validate(df)  # should not raise


def test_nz_super_contract_rejects_over_limit(tmp_path: Path):
    s = NZSuperScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(600)],
        "vintage_year": [0] * 600,
    })
    with pytest.raises(ValueError, match="row count"):
        s.contract().validate(df)
