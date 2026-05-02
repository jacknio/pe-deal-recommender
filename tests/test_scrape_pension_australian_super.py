"""Tests for the AustralianSuper portfolio holdings disclosure scraper.

Network-free. Validates:
  - CSV parser extracts PE / unlisted equity rows from an APRA PHD fixture
  - Non-PE asset classes are excluded
  - AUD value parsing handles edge cases
  - Scraper constructs correctly (name / lp_name / schema)
  - Contract validates an in-bounds DataFrame
"""
from __future__ import annotations

import io
import math
from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.scrape_pension_australian_super import (
    AustralianSuperScraper,
    extract_rows_from_df,
    parse_australian_super_csv,
    _parse_aud,
)


# ── AUD parser ────────────────────────────────────────────────────────────────

def test_parse_aud_basic():
    assert _parse_aud("100000000") == pytest.approx(100_000_000.0)
    assert _parse_aud(250_000_000.0) == pytest.approx(250_000_000.0)


def test_parse_aud_strips_symbols():
    assert _parse_aud("$500,000,000") == pytest.approx(500_000_000.0)
    assert _parse_aud("AUD 75000000") == pytest.approx(75_000_000.0)


def test_parse_aud_returns_nan_on_bad_input():
    assert math.isnan(_parse_aud(None))
    assert math.isnan(_parse_aud("N/A"))
    assert math.isnan(_parse_aud("-"))
    assert math.isnan(_parse_aud(""))
    assert math.isnan(_parse_aud(float("nan")))


# ── extract_rows_from_df ──────────────────────────────────────────────────────

def _make_phd_df() -> pd.DataFrame:
    """Minimal synthetic APRA PHD DataFrame for AustralianSuper."""
    return pd.DataFrame({
        "Investment Name": [
            "Blackstone Capital Partners IX LP",      # PE → include
            "KKR North America Fund XIV",              # PE → include
            "Infrastructure Debt Fund III",            # infra → include
            "BHP Group Limited",                       # listed equity → exclude
            "Commonwealth Bank of Australia",          # listed equity → exclude
            "Total Private Equity",                    # total → exclude
        ],
        "Asset Class": [
            "Private Equity",
            "Private Equity",
            "Infrastructure",
            "Australian Shares",
            "Australian Shares",
            "",
        ],
        "% of Option": [
            "0.5%", "0.3%", "0.2%", "2.1%", "1.8%", "1.0%",
        ],
        "Market Value (AUD)": [
            500_000_000,
            300_000_000,
            200_000_000,
            2_100_000_000,
            1_800_000_000,
            1_000_000_000,
        ],
    })


def test_extract_rows_keeps_pe_and_infra():
    df = _make_phd_df()
    rows = extract_rows_from_df(df)
    names = [r["fund_name"] for r in rows]
    assert any("Blackstone" in n for n in names)
    assert any("KKR" in n for n in names)
    assert any("Infrastructure" in n for n in names)


def test_extract_rows_excludes_listed_equities():
    df = _make_phd_df()
    rows = extract_rows_from_df(df)
    names = [r["fund_name"] for r in rows]
    assert not any("BHP" in n for n in names)
    assert not any("Commonwealth Bank" in n for n in names)


def test_extract_rows_excludes_total_rows():
    df = _make_phd_df()
    rows = extract_rows_from_df(df)
    names = [r["fund_name"] for r in rows]
    assert not any("Total" in n for n in names)


def test_extract_rows_schema_compliance():
    df = _make_phd_df()
    rows = extract_rows_from_df(df)
    assert len(rows) >= 3
    required = {
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    }
    for r in rows:
        assert set(r.keys()) >= required
        assert r["lp_name"] == "AustralianSuper"
        assert r["vintage_year"] == 0          # not in PHD
        assert math.isnan(r["net_irr"])        # not in PHD
        assert math.isnan(r["investment_multiple"])  # not in PHD


def test_extract_rows_capital_committed():
    df = _make_phd_df()
    rows = extract_rows_from_df(df)
    kkr = next(r for r in rows if "KKR" in r["fund_name"])
    assert kkr["capital_committed"] == pytest.approx(300_000_000.0)


def test_extract_rows_empty_df():
    assert extract_rows_from_df(pd.DataFrame()) == []


# ── CSV parser ────────────────────────────────────────────────────────────────

_FIXTURE_CSV = (
    "Investment Name,Asset Class,% of Option,Market Value (AUD)\n"
    "Apollo Fund IX LP,Private Equity,0.4%,400000000\n"
    "Carlyle Partners VIII,Private Equity,0.2%,200000000\n"
    "ASX 200 ETF,Australian Shares,5.0%,5000000000\n"
    "Total Private Equity,,0.6%,600000000\n"
)


def test_parse_csv_extracts_pe_rows():
    rows = parse_australian_super_csv(_FIXTURE_CSV.encode("utf-8"))
    names = [r["fund_name"] for r in rows]
    assert any("Apollo" in n for n in names)
    assert any("Carlyle" in n for n in names)
    assert not any("ASX" in n for n in names)
    assert not any("Total" in n for n in names)


def test_parse_csv_lp_name():
    rows = parse_australian_super_csv(_FIXTURE_CSV.encode("utf-8"))
    assert all(r["lp_name"] == "AustralianSuper" for r in rows)


def test_parse_csv_empty_content():
    rows = parse_australian_super_csv(b"")
    assert rows == []


# ── Scraper construction + contract ───────────────────────────────────────────

def test_australian_super_scraper_constructs(tmp_path: Path):
    s = AustralianSuperScraper(output_dir=tmp_path)
    assert s.name == "australian_super"
    assert s.lp_name == "AustralianSuper"


def test_australian_super_scraper_returns_df_on_no_source(tmp_path: Path):
    s = AustralianSuperScraper(output_dir=tmp_path)
    s._RAW_SUBDIR = tmp_path / "nonexistent_raw"
    try:
        df = s.scrape()
        assert isinstance(df, pd.DataFrame)
        assert "fund_name" in df.columns
        assert "lp_name" in df.columns
    except Exception:
        pytest.fail("AustralianSuperScraper.scrape() raised instead of returning empty DataFrame")


def test_australian_super_contract_validates_in_bounds(tmp_path: Path):
    s = AustralianSuperScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(100)],
        "vintage_year": [0] * 100,
    })
    s.contract().validate(df)


def test_australian_super_contract_rejects_over_limit(tmp_path: Path):
    s = AustralianSuperScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(1100)],
        "vintage_year": [0] * 1100,
    })
    with pytest.raises(ValueError, match="row count"):
        s.contract().validate(df)
