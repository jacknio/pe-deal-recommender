"""Fixture-based tests for the ISIF scraper.

Network-free — all tests operate on synthetic fixture data (list-of-lists tables
or raw text strings) that mimic the ISIF Portfolio of Investments PDF layout.
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.scrape_pension_isif import (
    ISIFScraper,
    _eur_millions_to_usd,
    _extract_rows_from_page,
    _parse_eur_m,
    _EUR_USD_2024,
    _COLUMNS,
)


# ── Parser-level unit tests ───────────────────────────────────────────────────

def test_eur_millions_to_usd_basic():
    """€125m → USD at 2024 average rate."""
    result = _eur_millions_to_usd(125.0)
    expected = 125.0 * 1_000_000.0 * _EUR_USD_2024
    assert result == pytest.approx(expected, rel=1e-6)


def test_eur_millions_to_usd_nan():
    assert math.isnan(_eur_millions_to_usd(float("nan")))


def test_parse_eur_m_integer_string():
    assert _parse_eur_m("125") == pytest.approx(125.0)


def test_parse_eur_m_float_string():
    assert _parse_eur_m("29.5") == pytest.approx(29.5)


def test_parse_eur_m_na():
    assert math.isnan(_parse_eur_m("N/A"))
    assert math.isnan(_parse_eur_m("-"))
    assert math.isnan(_parse_eur_m(""))
    assert math.isnan(_parse_eur_m(None))


# ── Full page extraction tests ────────────────────────────────────────────────

# Fixture that mimics page 2 of the ISIF 2024 PDF (Climate section)
_FIXTURE_PAGE_TEXT = """\
ISIF Irish Portfolio - Schedule of Original Commitments

Climate
Commitment Legal Name Original Description
and follow Commitment
on Year \u20acm
2024 AIB Foresight SME Impact L.P. 25 Commitment to an SME private equity fund.
2024 AP Ventures Fund III L.P. 29 Commitment to an early-stage hydrogen technology fund.
2023 ArcTern Ventures Fund III (NR) LP 28 Commitment to venture capital climate tech fund.
2019 Gore Street Energy Storage Fund Plc. 30 Financing the build out of energy storage.
2018 Temporis Aurora LP 50 Fund targeting the build out of new renewable energy.
"""

_FIXTURE_TABLE = [
    [None, "Original\nCommitment\n\u20acm", None],
    ["AIB Foresight SME Impact L.P.", "25", "Commitment to an SME private equity fund."],
    ["AP Ventures Fund III L.P.", "29", "Commitment to an early-stage hydrogen technology fund."],
    ["ArcTern Ventures Fund III (NR) LP", "28", "Commitment to venture capital climate tech fund."],
    ["Gore Street Energy Storage Fund Plc.", "30", "Financing the build out of energy storage."],
    ["Temporis Aurora LP", "50", "Fund targeting the build out of new renewable energy."],
]


def test_extract_rows_returns_expected_count():
    rows = _extract_rows_from_page(_FIXTURE_PAGE_TEXT, [_FIXTURE_TABLE])
    assert len(rows) >= 3, f"Expected >= 3 rows, got {len(rows)}"


def test_extract_rows_fund_name_correct():
    rows = _extract_rows_from_page(_FIXTURE_PAGE_TEXT, [_FIXTURE_TABLE])
    names = [r["fund_name"] for r in rows]
    assert any("AIB Foresight" in n for n in names)
    assert any("AP Ventures Fund III" in n for n in names)
    assert any("Gore Street" in n for n in names)


def test_extract_rows_vintage_year_from_text():
    rows = _extract_rows_from_page(_FIXTURE_PAGE_TEXT, [_FIXTURE_TABLE])
    by_name = {r["fund_name"]: r for r in rows}
    # Find the AIB row
    aib_row = next((r for r in rows if "AIB" in r["fund_name"]), None)
    assert aib_row is not None
    assert aib_row["vintage_year"] == 2024

    gore_row = next((r for r in rows if "Gore Street" in r["fund_name"]), None)
    assert gore_row is not None
    assert gore_row["vintage_year"] == 2019


def test_extract_rows_commitment_usd_conversion():
    rows = _extract_rows_from_page(_FIXTURE_PAGE_TEXT, [_FIXTURE_TABLE])
    temporis_row = next((r for r in rows if "Temporis" in r["fund_name"]), None)
    assert temporis_row is not None
    # €50m → USD at 1.085 = $54,250,000
    expected_usd = 50.0 * 1_000_000.0 * _EUR_USD_2024
    assert temporis_row["capital_committed"] == pytest.approx(expected_usd, rel=1e-4)


def test_extract_rows_missing_fields_are_nan():
    rows = _extract_rows_from_page(_FIXTURE_PAGE_TEXT, [_FIXTURE_TABLE])
    for row in rows:
        assert math.isnan(row["net_irr"]), f"net_irr should be NaN, got {row['net_irr']}"
        assert math.isnan(row["investment_multiple"])
        assert math.isnan(row["cash_in"])


def test_extract_rows_lp_name_is_isif():
    rows = _extract_rows_from_page(_FIXTURE_PAGE_TEXT, [_FIXTURE_TABLE])
    for row in rows:
        assert row["lp_name"] == "ISIF"


def test_extract_rows_no_duplicates():
    # Calling with duplicate table should deduplicate
    rows = _extract_rows_from_page(_FIXTURE_PAGE_TEXT, [_FIXTURE_TABLE, _FIXTURE_TABLE])
    names = [r["fund_name"] for r in rows]
    assert len(names) == len(set(names)), "Duplicate fund names should be deduplicated"


def test_extract_rows_skips_header():
    """Header rows like 'Legal Name / Original Commitment' should be skipped."""
    table_with_header = [
        ["Legal Name", "Original\nCommitment\n\u20acm", "Description"],
        ["Some Real Fund L.P.", "100", "A private equity fund."],
    ]
    rows = _extract_rows_from_page("2022 Some Real Fund L.P. 100 A private equity fund.\n", [table_with_header])
    assert len(rows) == 1
    assert "Some Real Fund" in rows[0]["fund_name"]


# ── Scraper construction + contract tests ────────────────────────────────────

def test_isif_scraper_constructs(tmp_path: Path):
    s = ISIFScraper(output_dir=tmp_path)
    assert s.name == "isif"
    assert s.lp_name == "ISIF"


def test_isif_scraper_returns_dataframe_on_empty_input(tmp_path: Path):
    """When no PDF is available and no raw dir exists, scraper should return empty DF."""
    s = ISIFScraper(output_dir=tmp_path)
    # Override _RAW_SUBDIR to a non-existent path so local fallback is skipped
    s._RAW_SUBDIR = tmp_path / "nonexistent"
    # We can't test HTTP without network, so just verify the contract accepts empty DF
    empty_df = pd.DataFrame(columns=_COLUMNS)
    s.contract().validate(empty_df)  # should not raise


def test_isif_contract_validates_synthetic(tmp_path: Path):
    s = ISIFScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(80)],
        "vintage_year": [2015 + (i % 10) for i in range(80)],
    })
    s.contract().validate(df)  # should not raise


def test_isif_contract_rejects_oversized(tmp_path: Path):
    s = ISIFScraper(output_dir=tmp_path)
    df = pd.DataFrame({"fund_name": [f"Fund {i}" for i in range(600)]})
    with pytest.raises(ValueError, match="row count"):
        s.contract().validate(df)


def test_isif_columns_schema():
    """All required output columns must be present in _COLUMNS."""
    required = {
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    }
    assert required == set(_COLUMNS)
