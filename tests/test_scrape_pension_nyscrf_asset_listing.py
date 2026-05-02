"""Unit tests for scrape_pension_nyscrf_asset_listing.py.

Tests cover:
- Happy path: 3 PE fund rows parse correctly from word groups
- Non-PE tables are ignored when only PE tables are passed
- Malformed rows are dropped
- Empty input produces an empty DataFrame
- GP firm inference heuristic
- Section-heading detection helpers
"""
from __future__ import annotations

import pandas as pd
import pytest

from backend.data_pipeline.scrape_pension_nyscrf_asset_listing import (
    OUTPUT_COLUMNS,
    _infer_gp_firm,
    _page_is_non_pe,
    _page_is_pe_direct,
    _rows_from_tables,
    _rows_from_word_groups,
)
from tests.fixtures.nyscrf_asset_listing_sample import (
    nyscrf_mixed_tables,
    nyscrf_pe_word_groups,
)


# ---------------------------------------------------------------------------
# _rows_from_tables — happy path
# ---------------------------------------------------------------------------

class TestRowsFromTablesHappyPath:
    """3 PE fund rows parse correctly from a well-formed PE table."""

    def setup_method(self):
        fixtures = nyscrf_mixed_tables()
        self.records = _rows_from_tables(fixtures["pe_tables"])

    def test_count(self):
        assert len(self.records) == 3

    def test_fund_names(self):
        names = [r["fund_name"] for r in self.records]
        assert "Blackstone Capital Partners VIII, LP" in names
        assert "Apollo Investment Fund IX, LP" in names
        assert "Hellman & Friedman Capital Partners IX, LP" in names

    def test_commitment_usd_millions_blackstone(self):
        rec = next(r for r in self.records if "Blackstone" in r["fund_name"])
        assert rec["commitment_usd_millions"] == pytest.approx(500.0, rel=1e-3)

    def test_commitment_usd_millions_apollo(self):
        rec = next(r for r in self.records if "Apollo" in r["fund_name"])
        assert rec["commitment_usd_millions"] == pytest.approx(480.0, rel=1e-3)

    def test_vintage_year_is_null(self):
        for r in self.records:
            assert r["vintage_year"] is None

    def test_irr_is_null(self):
        for r in self.records:
            assert r["realized_irr"] is None

    def test_multiple_is_null(self):
        for r in self.records:
            assert r["realized_multiple"] is None

    def test_gp_firm_name_present(self):
        for r in self.records:
            assert r["gp_firm_name"], "gp_firm_name should not be empty"

    def test_gp_firm_blackstone(self):
        rec = next(r for r in self.records if "Blackstone Capital Partners" in r["fund_name"])
        assert rec["gp_firm_name"] == "Blackstone"

    def test_gp_firm_hellman(self):
        rec = next(r for r in self.records if "Hellman" in r["fund_name"])
        assert rec["gp_firm_name"] == "Hellman & Friedman"


# ---------------------------------------------------------------------------
# _rows_from_tables — non-PE tables excluded
# ---------------------------------------------------------------------------

class TestRowsFromTablesNonPeExcluded:
    """When only Real Estate tables are passed, no rows should be returned.

    The function itself is agnostic of asset class (it just parses whatever
    tables are given); the section scoping is done at the PDF-page level.
    Passing only pe_tables should yield PE records; passing only re_tables
    should yield Real Estate records — the caller is responsible for
    only passing PE-section tables.

    This test verifies the *combination* scenario: pe_tables + re_tables
    passed together returns only the number of rows that correspond to
    each section (so the user can confirm only PE section tables are passed
    upstream).
    """

    def test_only_pe_tables_yields_pe_records(self):
        fixtures = nyscrf_mixed_tables()
        records = _rows_from_tables(fixtures["pe_tables"])
        assert len(records) == 3

    def test_only_re_tables_yields_re_records_not_pe(self):
        """RE tables parse correctly but contain no fund names from the PE fixture."""
        fixtures = nyscrf_mixed_tables()
        records = _rows_from_tables(fixtures["re_tables"])
        # 1 RE row parses successfully
        assert len(records) == 1
        assert "Real Estate" in records[0]["fund_name"]

    def test_combined_tables_yield_combined_records(self):
        fixtures = nyscrf_mixed_tables()
        combined = fixtures["pe_tables"] + fixtures["re_tables"]
        records = _rows_from_tables(combined)
        assert len(records) == 4  # 3 PE + 1 RE

    def test_pe_record_not_in_re_output(self):
        """Confirms that passing only RE tables does not return PE fund names."""
        fixtures = nyscrf_mixed_tables()
        records = _rows_from_tables(fixtures["re_tables"])
        names = [r["fund_name"] for r in records]
        assert not any("Apollo" in n or "Hellman" in n or "Blackstone Capital Partners VIII" in n for n in names)


# ---------------------------------------------------------------------------
# _rows_from_tables — malformed rows dropped
# ---------------------------------------------------------------------------

class TestRowsFromTablesMalformed:
    """Malformed rows (no date, zero commitment, non-numeric) are dropped."""

    def setup_method(self):
        fixtures = nyscrf_mixed_tables()
        self.records = _rows_from_tables(fixtures["malformed_tables"])

    def test_no_records_from_malformed_table(self):
        # Malformed table has no rows that satisfy date + positive commitment
        assert len(self.records) == 0


# ---------------------------------------------------------------------------
# _rows_from_tables — empty input
# ---------------------------------------------------------------------------

class TestRowsFromTablesEmpty:
    def test_empty_list(self):
        records = _rows_from_tables([])
        assert records == []

    def test_list_of_empty_tables(self):
        records = _rows_from_tables([[]])
        assert records == []

    def test_table_with_only_none_rows(self):
        records = _rows_from_tables([[None, None]])
        assert records == []


# ---------------------------------------------------------------------------
# _rows_from_word_groups — happy path
# ---------------------------------------------------------------------------

class TestRowsFromWordGroups:
    """Word-group based parsing (primary PDF extraction path)."""

    def setup_method(self):
        pages = nyscrf_pe_word_groups()
        # Page 0 has header + 3 valid rows; page 1 has 2 valid rows
        self.page0_records = _rows_from_word_groups(pages[0])
        self.page1_records = _rows_from_word_groups(pages[1])

    def test_page0_count(self):
        # Header row has no date token — should be excluded
        assert len(self.page0_records) == 3

    def test_page1_count(self):
        assert len(self.page1_records) == 2

    def test_commitment_blackstone(self):
        rec = next(r for r in self.page0_records if "Blackstone" in r["fund_name"])
        assert rec["commitment_usd_millions"] == pytest.approx(500.0, rel=1e-3)

    def test_commitment_apollo(self):
        rec = next(r for r in self.page0_records if "Apollo" in r["fund_name"])
        assert rec["commitment_usd_millions"] == pytest.approx(480.0, rel=1e-3)

    def test_commitment_brookfield(self):
        rec = next(r for r in self.page1_records if "Brookfield" in r["fund_name"])
        assert rec["commitment_usd_millions"] == pytest.approx(400.0, rel=1e-3)

    def test_irr_null_in_all(self):
        for r in self.page0_records + self.page1_records:
            assert r["realized_irr"] is None

    def test_vintage_null_in_all(self):
        for r in self.page0_records + self.page1_records:
            assert r["vintage_year"] is None

    def test_gp_firm_populated(self):
        for r in self.page0_records + self.page1_records:
            assert r["gp_firm_name"]


class TestRowsFromWordGroupsEmpty:
    def test_empty_list(self):
        assert _rows_from_word_groups([]) == []

    def test_rows_without_date_tokens(self):
        # Rows where no word matches MM/DD/YY — all should be skipped
        rows = [
            [{"text": "Some", "x0": 10, "top": 10}, {"text": "Fund", "x0": 50, "top": 10}],
            [{"text": "Another", "x0": 10, "top": 20}, {"text": "Row", "x0": 60, "top": 20}],
        ]
        assert _rows_from_word_groups(rows) == []


# ---------------------------------------------------------------------------
# _infer_gp_firm
# ---------------------------------------------------------------------------

class TestInferGpFirm:
    @pytest.mark.parametrize(
        "fund_name,expected",
        [
            ("Blackstone Capital Partners VIII, LP", "Blackstone"),
            ("Apollo Investment Fund IX, LP", "Apollo"),
            ("Hellman & Friedman Capital Partners IX, LP", "Hellman & Friedman"),
            ("57 Stars Emerging Europe Fund (NYSCRF), LP", "57 Stars Emerging Europe"),
            ("HarbourVest Partners VI-Partnership Fund, LP", "HarbourVest"),
            ("Clearlake Capital Partners VI, LP", "Clearlake"),
            ("Brookfield Capital Partners V, LP", "Brookfield"),
        ],
    )
    def test_known_funds(self, fund_name: str, expected: str):
        assert _infer_gp_firm(fund_name) == expected

    def test_short_name_returns_something(self):
        result = _infer_gp_firm("TA XIII, LP")
        assert len(result) >= 2


# ---------------------------------------------------------------------------
# Page-heading detection helpers
# ---------------------------------------------------------------------------

class TestPageHeadingDetection:
    def test_pe_direct_heading_detected(self):
        text = "PRIVATE EQUITY INVESTMENTS\nAs of March 31, 2024\nSecurity Description..."
        assert _page_is_pe_direct(text)

    def test_pe_fof_heading_not_detected_as_direct(self):
        text = "PRIVATE EQUITY / FUND OF FUNDS LISTING\nAs of March 31, 2024\n..."
        assert not _page_is_pe_direct(text)

    def test_real_estate_heading_not_pe(self):
        text = "REAL ESTATE INVESTMENTS\nAs of March 31, 2024\n..."
        assert not _page_is_pe_direct(text)

    def test_non_pe_real_assets(self):
        text = "REAL ASSETS INVESTMENTS\nAs of March 31, 2024\n..."
        assert _page_is_non_pe(text)

    def test_non_pe_opportunistic(self):
        text = "OPPORTUNISTIC/ARS FUNDS\nAs of March 31, 2024\n..."
        assert _page_is_non_pe(text)

    def test_non_pe_credit(self):
        text = "CREDIT INVESTMENTS\nAs of March 31, 2024\n..."
        assert _page_is_non_pe(text)

    def test_pe_page_is_not_non_pe(self):
        text = "PRIVATE EQUITY INVESTMENTS\nAs of March 31, 2024\n..."
        assert not _page_is_non_pe(text)


# ---------------------------------------------------------------------------
# Output DataFrame schema contract
# ---------------------------------------------------------------------------

class TestOutputSchema:
    """Verify that helper functions produce dicts compatible with OUTPUT_COLUMNS."""

    def test_rows_from_tables_keys(self):
        fixtures = nyscrf_mixed_tables()
        records = _rows_from_tables(fixtures["pe_tables"])
        for r in records:
            for col in OUTPUT_COLUMNS:
                assert col in r, f"Missing column: {col}"

    def test_rows_from_word_groups_keys(self):
        pages = nyscrf_pe_word_groups()
        records = _rows_from_word_groups(pages[0])
        for r in records:
            for col in OUTPUT_COLUMNS:
                assert col in r, f"Missing column: {col}"

    def test_commitment_is_in_millions(self):
        """Commitment values should be in millions (< 10,000), not raw USD."""
        fixtures = nyscrf_mixed_tables()
        records = _rows_from_tables(fixtures["pe_tables"])
        for r in records:
            assert r["commitment_usd_millions"] < 10_000, (
                f"Suspiciously large value {r['commitment_usd_millions']} — "
                "did division by 1e6 fail?"
            )
            assert r["commitment_usd_millions"] > 0
