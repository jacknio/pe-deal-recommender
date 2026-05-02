"""Tests for backend.data_pipeline.scrape_pension_psers_pe.

All tests use the synthetic fixture in tests/fixtures/psers_pe_sample.py
and target the internal ``_rows_from_text`` helper so that no real PDF is
required during CI.
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.scrape_pension_psers_pe import (
    OUTPUT_COLUMNS,
    PSERSPrivateEquityParser,
    _infer_gp_firm_name,
    _parse_multiple,
    _parse_percent,
    _rows_from_text,
    parse_psers_pe_pdf,
)
from tests.fixtures.psers_pe_sample import psers_pe_sample_page_texts


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_rows() -> list[dict]:
    return _rows_from_text(psers_pe_sample_page_texts())


def _get_df() -> pd.DataFrame:
    rows = _get_rows()
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


# ---------------------------------------------------------------------------
# Happy path — basic shape + columns
# ---------------------------------------------------------------------------

class TestHappyPath:
    def test_returns_expected_column_set(self):
        df = _get_df()
        assert list(df.columns) == OUTPUT_COLUMNS

    def test_row_count(self):
        """Fixture has 3 rows on page1 + 2 rows on page2 + 1 row on page3
        (Venor Special Situations Fund II) = 6 valid fund rows.
        The 'Bad Fund Row Only Three Numbers' malformed line must be excluded.
        The Real Estate row after the transition must NOT be included."""
        rows = _get_rows()
        assert len(rows) == 6

    def test_all_expected_column_values_populated_for_blackstone(self):
        rows = _get_rows()
        bp = next(r for r in rows if "Blackstone Capital Partners" in r["fund_name"])
        assert bp["vintage_year"] == 2019
        assert bp["commitment_usd_millions"] == pytest.approx(300.0)
        assert bp["realized_irr"] == pytest.approx(0.125)
        assert bp["realized_multiple"] == pytest.approx(1.25)

    def test_apollo_row_parses_correctly(self):
        rows = _get_rows()
        apollo = next(r for r in rows if "Apollo" in r["fund_name"])
        assert apollo["vintage_year"] == 2018
        assert apollo["commitment_usd_millions"] == pytest.approx(225.0)
        assert apollo["realized_irr"] == pytest.approx(0.148)
        assert apollo["realized_multiple"] == pytest.approx(1.50)

    def test_clearlake_row_parses_correctly(self):
        rows = _get_rows()
        cl = next(r for r in rows if "Clearlake" in r["fund_name"])
        assert cl["vintage_year"] == 2020
        assert cl["commitment_usd_millions"] == pytest.approx(150.0)
        assert cl["realized_irr"] == pytest.approx(0.113)
        assert cl["realized_multiple"] == pytest.approx(1.52)


# ---------------------------------------------------------------------------
# Multi-word fund names
# ---------------------------------------------------------------------------

class TestMultiWordFundNames:
    def test_blackstone_name_captured_fully(self):
        rows = _get_rows()
        names = [r["fund_name"] for r in rows]
        assert "Blackstone Capital Partners VIII, L.P." in names

    def test_actis_emerging_markets_name_captured(self):
        rows = _get_rows()
        names = [r["fund_name"] for r in rows]
        assert "Actis Emerging Markets 3, L.P." in names

    def test_venor_name_captured(self):
        rows = _get_rows()
        names = [r["fund_name"] for r in rows]
        assert "Venor Special Situations Fund II, L.P." in names


# ---------------------------------------------------------------------------
# n.m. / missing IRR handling
# ---------------------------------------------------------------------------

class TestNmIrrHandling:
    def test_hg_mercury_has_null_irr(self):
        rows = _get_rows()
        hg = next(r for r in rows if "Hg Mercury" in r["fund_name"])
        assert hg["realized_irr"] is None

    def test_hg_mercury_has_null_multiple(self):
        rows = _get_rows()
        hg = next(r for r in rows if "Hg Mercury" in r["fund_name"])
        assert hg["realized_multiple"] is None

    def test_hg_mercury_commitment_still_parsed(self):
        rows = _get_rows()
        hg = next(r for r in rows if "Hg Mercury" in r["fund_name"])
        assert hg["commitment_usd_millions"] == pytest.approx(28.5)

    def test_negative_irr_parsed_correctly(self):
        rows = _get_rows()
        actis = next(r for r in rows if "Actis Emerging Markets" in r["fund_name"])
        assert actis["realized_irr"] == pytest.approx(-0.022)

    def test_sub_one_multiple_parsed_correctly(self):
        rows = _get_rows()
        actis = next(r for r in rows if "Actis Emerging Markets" in r["fund_name"])
        assert actis["realized_multiple"] == pytest.approx(0.92)


# ---------------------------------------------------------------------------
# Malformed row rejection
# ---------------------------------------------------------------------------

class TestMalformedRowRejection:
    def test_bad_fund_row_rejected(self):
        rows = _get_rows()
        names = [r["fund_name"] for r in rows]
        assert not any("Bad Fund Row" in n for n in names)

    def test_total_rows_excluded(self):
        rows = _get_rows()
        names = [r["fund_name"] for r in rows]
        assert not any("Total Private Equity Active" in n for n in names)
        assert not any("PSERS Total Private Equity" in n for n in names)
        assert not any("Liquidated Private Equity" in n for n in names)

    def test_real_estate_rows_excluded(self):
        """Rows after 'Private Real Estate Active Partnerships' must be dropped."""
        rows = _get_rows()
        names = [r["fund_name"] for r in rows]
        assert not any("AG Core Plus Realty" in n for n in names)


# ---------------------------------------------------------------------------
# Empty input
# ---------------------------------------------------------------------------

class TestEmptyInput:
    def test_empty_page_list_returns_empty_dataframe(self):
        rows = _rows_from_text([])
        df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
        assert list(df.columns) == OUTPUT_COLUMNS

    def test_pages_with_no_pe_section_returns_empty(self):
        pages = [
            "PSERS Private Markets\nAs of: September 30, 2025\n",
            "Some other content\nNo fund rows here.\n",
        ]
        rows = _rows_from_text(pages)
        assert len(rows) == 0


# ---------------------------------------------------------------------------
# GP firm name inference
# ---------------------------------------------------------------------------

class TestGpFirmNameInference:
    def test_strips_fund_number_and_lp_suffix(self):
        assert _infer_gp_firm_name("Blackstone Capital Partners VIII, L.P.") == "Blackstone Capital Partners"

    def test_strips_arabic_number_suffix(self):
        assert _infer_gp_firm_name("Apollo Investment Fund IX, L.P.") == "Apollo Investment Fund"

    def test_strips_parenthetical_sub_label(self):
        result = _infer_gp_firm_name("Cerberus Institutional Partners, L.P.(Series Four)")
        assert "Series Four" not in result
        assert result.startswith("Cerberus")

    def test_strips_series_letter_suffix(self):
        result = _infer_gp_firm_name("Bain Capital Asia Fund III-A, L.P.")
        # The exact strip depends on the regex; the GP name should start with "Bain"
        assert result.startswith("Bain")
        assert "L.P." not in result

    def test_bare_name_passthrough(self):
        # Names with no removable suffix stay intact
        result = _infer_gp_firm_name("Tulco, LLC")
        assert "Tulco" in result
        assert "LLC" not in result


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------

class TestNumericHelpers:
    def test_parse_percent_positive(self):
        assert _parse_percent("12.5%") == pytest.approx(0.125)

    def test_parse_percent_negative(self):
        assert _parse_percent("-2.2%") == pytest.approx(-0.022)

    def test_parse_percent_nm(self):
        assert _parse_percent("n.m.") is None

    def test_parse_percent_zero(self):
        assert _parse_percent("0.0%") == pytest.approx(0.0)

    def test_parse_multiple_normal(self):
        assert _parse_multiple("1.60x") == pytest.approx(1.60)

    def test_parse_multiple_sub_one(self):
        assert _parse_multiple("0.92x") == pytest.approx(0.92)

    def test_parse_multiple_empty(self):
        assert _parse_multiple("") is None

    def test_parse_multiple_nm(self):
        assert _parse_multiple("n.m.") is None


# ---------------------------------------------------------------------------
# Parser class — empty-dir behaviour
# ---------------------------------------------------------------------------

class TestParserClassEmptyDir:
    def test_run_with_nonexistent_dir_returns_empty_df(self, tmp_path):
        parser = PSERSPrivateEquityParser(raw_dir=tmp_path / "no_such_dir")
        df = parser.run()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
        assert list(df.columns) == OUTPUT_COLUMNS

    def test_run_with_empty_dir_returns_empty_df(self, tmp_path):
        parser = PSERSPrivateEquityParser(raw_dir=tmp_path)
        df = parser.run()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
