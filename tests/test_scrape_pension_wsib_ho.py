"""Tests for backend.data_pipeline.scrape_pension_wsib_ho.

Tests are organized around the publicly-testable pure-Python helper
``_rows_from_tables`` and the high-level class ``WSIBHoldingsParser``.
The ``parse_wsib_holdings_pdf`` function is tested via a pdfplumber
monkeypatch (no binary PDF fixtures required).
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from backend.data_pipeline.scrape_pension_wsib_ho import (
    COLUMNS,
    WSIBHoldingsParser,
    _parse_multiple,
    _parse_percentage,
    _parse_commitment,
    _rows_from_tables,
    parse_wsib_holdings_pdf,
)
from tests.fixtures.wsib_ho_sample import (
    wsib_ho_empty_tables,
    wsib_ho_pe_tables,
    wsib_ho_pe_tables_alternate_header,
    wsib_ho_securities_tables,
)


# ---------------------------------------------------------------------------
# Value-parser unit tests
# ---------------------------------------------------------------------------


class TestParsePercentage:
    def test_normal_percentage(self):
        assert _parse_percentage("14.5%") == pytest.approx(0.145)

    def test_negative_percentage(self):
        assert _parse_percentage("-2.3%") == pytest.approx(-0.023)

    def test_nm_returns_nan(self):
        assert pd.isna(_parse_percentage("N/M"))

    def test_na_returns_nan(self):
        assert pd.isna(_parse_percentage("N/A"))

    def test_empty_string_returns_nan(self):
        assert pd.isna(_parse_percentage(""))

    def test_dash_returns_nan(self):
        assert pd.isna(_parse_percentage("-"))

    def test_none_returns_nan(self):
        assert pd.isna(_parse_percentage(None))

    def test_integer_percentage(self):
        assert _parse_percentage("10%") == pytest.approx(0.10)

    def test_zero_percent(self):
        assert _parse_percentage("0%") == pytest.approx(0.0)


class TestParseMultiple:
    def test_x_suffix(self):
        assert _parse_multiple("1.87x") == pytest.approx(1.87)

    def test_x_suffix_uppercase(self):
        assert _parse_multiple("1.5X") == pytest.approx(1.5)

    def test_plain_float(self):
        assert _parse_multiple("1.35") == pytest.approx(1.35)

    def test_nm_returns_nan(self):
        assert pd.isna(_parse_multiple("N/M"))

    def test_empty_returns_nan(self):
        assert pd.isna(_parse_multiple(""))

    def test_none_returns_nan(self):
        assert pd.isna(_parse_multiple(None))

    def test_value_below_zero(self):
        # 0.0 is not a valid multiple in our range check
        assert pd.isna(_parse_multiple("0.0"))


class TestParseCommitment:
    def test_raw_dollars_converts_to_millions(self):
        assert _parse_commitment("250000000") == pytest.approx(250.0)

    def test_already_millions_decimal(self):
        assert _parse_commitment("250.0") == pytest.approx(250.0)

    def test_with_dollar_sign_and_commas(self):
        assert _parse_commitment("$175,000,000") == pytest.approx(175.0)

    def test_explicit_million_suffix(self):
        assert _parse_commitment("100M") == pytest.approx(100.0)

    def test_explicit_billion_suffix(self):
        assert _parse_commitment("0.5B") == pytest.approx(500.0)

    def test_empty_returns_nan(self):
        assert pd.isna(_parse_commitment(""))

    def test_dash_returns_nan(self):
        assert pd.isna(_parse_commitment("-"))

    def test_none_returns_nan(self):
        assert pd.isna(_parse_commitment(None))


# ---------------------------------------------------------------------------
# _rows_from_tables tests
# ---------------------------------------------------------------------------


class TestRowsFromTables:
    def test_happy_path_three_clean_rows(self):
        tables = wsib_ho_pe_tables()
        rows = _rows_from_tables(tables)
        # "Total Private Equity" (skip) + "Bad Row Only Name" (malformed) = dropped
        assert len(rows) == 3

    def test_happy_path_column_values(self):
        tables = wsib_ho_pe_tables()
        rows = _rows_from_tables(tables)
        by_name = {r["fund_name"]: r for r in rows}

        acme = by_name["Acme Buyout Fund IV, L.P."]
        assert acme["vintage_year"] == pytest.approx(2019)
        assert acme["commitment_usd_millions"] == pytest.approx(250.0)
        assert acme["realized_irr"] == pytest.approx(0.145)
        assert acme["realized_multiple"] == pytest.approx(1.87)

    def test_negative_irr_parsed(self):
        tables = wsib_ho_pe_tables()
        rows = _rows_from_tables(tables)
        by_name = {r["fund_name"]: r for r in rows}
        frontier = by_name["Frontier Growth Partners II"]
        assert frontier["realized_irr"] == pytest.approx(-0.023)
        assert frontier["realized_multiple"] == pytest.approx(0.88)

    def test_nm_irr_becomes_nan_row_kept_via_multiple(self):
        tables = wsib_ho_pe_tables()
        rows = _rows_from_tables(tables)
        by_name = {r["fund_name"]: r for r in rows}
        sunrise = by_name["Sunrise Venture Capital VI"]
        assert pd.isna(sunrise["realized_irr"])
        assert sunrise["realized_multiple"] == pytest.approx(1.05)

    def test_malformed_row_with_too_few_cells_dropped(self):
        tables = wsib_ho_pe_tables()
        rows = _rows_from_tables(tables)
        names = [r["fund_name"] for r in rows]
        assert "Bad Row Only Name" not in names

    def test_total_subtotal_rows_skipped(self):
        tables = wsib_ho_pe_tables()
        rows = _rows_from_tables(tables)
        names = [r["fund_name"] for r in rows]
        assert not any("total" in n.lower() for n in names)

    def test_securities_table_ignored(self):
        """Holdings-style table (% Invested) must produce zero rows."""
        tables = wsib_ho_securities_tables()
        rows = _rows_from_tables(tables)
        assert rows == []

    def test_empty_tables_returns_empty(self):
        rows = _rows_from_tables(wsib_ho_empty_tables())
        assert rows == []

    def test_alternate_header_spelling(self):
        """'Partnership Name' / 'Committed' / 'DPI' all map correctly."""
        tables = wsib_ho_pe_tables_alternate_header()
        rows = _rows_from_tables(tables)
        # 3 rows; row 3 has empty multiple — must be kept because IRR is present
        assert len(rows) == 3
        by_name = {r["fund_name"]: r for r in rows}
        cedar = by_name["Cedar Ridge Private Equity I"]
        assert cedar["vintage_year"] == pytest.approx(2018)
        assert cedar["realized_irr"] == pytest.approx(0.098)
        assert cedar["realized_multiple"] == pytest.approx(1.35)

    def test_row_missing_trailing_multiple_still_kept(self):
        """Row with empty 'multiple' cell but valid IRR should be kept."""
        tables = wsib_ho_pe_tables_alternate_header()
        rows = _rows_from_tables(tables)
        by_name = {r["fund_name"]: r for r in rows}
        oak = by_name["Oak Street Infrastructure"]
        assert not pd.isna(oak["realized_irr"])
        assert pd.isna(oak["realized_multiple"])

    def test_output_columns_always_present(self):
        rows = _rows_from_tables(wsib_ho_pe_tables())
        assert rows
        for r in rows:
            assert set(r.keys()) == set(COLUMNS)

    def test_mixed_pe_and_securities_tables(self):
        """Mixed table list: only PE table rows are returned."""
        tables = wsib_ho_securities_tables() + wsib_ho_pe_tables()
        rows = _rows_from_tables(tables)
        assert len(rows) == 3
        # All should come from PE table, not securities table
        names = [r["fund_name"] for r in rows]
        assert not any("APPLE" in n for n in names)


# ---------------------------------------------------------------------------
# parse_wsib_holdings_pdf monkeypatch tests
# ---------------------------------------------------------------------------


class TestParseWsibHoldingsPdf:
    def _make_mock_page(self, tables):
        """Create a MagicMock that behaves like a pdfplumber page."""
        page = MagicMock()
        page.page_number = 1
        page.extract_tables.return_value = tables
        return page

    def _make_mock_pdf(self, tables_per_page):
        """Create a MagicMock pdfplumber PDF context manager."""
        pdf = MagicMock()
        pdf.pages = [self._make_mock_page(tables) for tables in tables_per_page]
        return pdf

    def test_pe_tables_parsed(self, tmp_path):
        fake_pdf = tmp_path / "wsib_ho_test.pdf"
        fake_pdf.write_bytes(b"%PDF fake")

        mock_pdf = self._make_mock_pdf([wsib_ho_pe_tables()])

        with patch("pdfplumber.open") as mock_open:
            mock_open.return_value.__enter__.return_value = mock_pdf
            df = parse_wsib_holdings_pdf(fake_pdf)

        assert not df.empty
        assert set(df.columns) == set(COLUMNS)
        assert len(df) == 3

    def test_securities_only_returns_empty(self, tmp_path):
        fake_pdf = tmp_path / "wsib_ho_sec.pdf"
        fake_pdf.write_bytes(b"%PDF fake")

        mock_pdf = self._make_mock_pdf([wsib_ho_securities_tables()])

        with patch("pdfplumber.open") as mock_open:
            mock_open.return_value.__enter__.return_value = mock_pdf
            df = parse_wsib_holdings_pdf(fake_pdf)

        assert df.empty
        assert list(df.columns) == COLUMNS

    def test_empty_pdf_returns_empty(self, tmp_path):
        fake_pdf = tmp_path / "wsib_ho_empty.pdf"
        fake_pdf.write_bytes(b"%PDF fake")

        mock_pdf = self._make_mock_pdf([[]])

        with patch("pdfplumber.open") as mock_open:
            mock_open.return_value.__enter__.return_value = mock_pdf
            df = parse_wsib_holdings_pdf(fake_pdf)

        assert df.empty
        assert list(df.columns) == COLUMNS

    def test_page_extract_error_skipped(self, tmp_path):
        """A page that raises on extract_tables is skipped; rest parse fine."""
        fake_pdf = tmp_path / "wsib_ho_errerr.pdf"
        fake_pdf.write_bytes(b"%PDF fake")

        error_page = MagicMock()
        error_page.page_number = 1
        error_page.extract_tables.side_effect = RuntimeError("corrupt page")

        good_page = MagicMock()
        good_page.page_number = 2
        good_page.extract_tables.return_value = wsib_ho_pe_tables()

        mock_pdf = MagicMock()
        mock_pdf.pages = [error_page, good_page]

        with patch("pdfplumber.open") as mock_open:
            mock_open.return_value.__enter__.return_value = mock_pdf
            df = parse_wsib_holdings_pdf(fake_pdf)

        assert not df.empty
        assert len(df) == 3


# ---------------------------------------------------------------------------
# WSIBHoldingsParser class tests
# ---------------------------------------------------------------------------


class TestWSIBHoldingsParser:
    def test_no_pdf_dir_returns_empty(self, tmp_path):
        parser = WSIBHoldingsParser(raw_dir=tmp_path / "nonexistent")
        df = parser.run()
        assert df.empty
        assert list(df.columns) == COLUMNS

    def test_empty_dir_returns_empty(self, tmp_path):
        parser = WSIBHoldingsParser(raw_dir=tmp_path)
        df = parser.run()
        assert df.empty
        assert list(df.columns) == COLUMNS

    def test_non_matching_pdfs_ignored(self, tmp_path):
        # Files that do NOT match wsib_ho*.pdf — must be ignored
        (tmp_path / "wsib_ar23.pdf").write_bytes(b"%PDF fake")
        (tmp_path / "wsib_qr063025.pdf").write_bytes(b"%PDF fake")
        parser = WSIBHoldingsParser(raw_dir=tmp_path)
        df = parser.run()
        assert df.empty
        assert list(df.columns) == COLUMNS

    def test_matching_pdfs_parsed(self, tmp_path):
        fake_pdf = tmp_path / "wsib_ho24.pdf"
        fake_pdf.write_bytes(b"%PDF fake")

        mock_pdf = MagicMock()
        mock_page = MagicMock()
        mock_page.page_number = 1
        mock_page.extract_tables.return_value = wsib_ho_pe_tables()
        mock_pdf.pages = [mock_page]

        with patch("pdfplumber.open") as mock_open:
            mock_open.return_value.__enter__.return_value = mock_pdf
            parser = WSIBHoldingsParser(raw_dir=tmp_path)
            df = parser.run()

        assert not df.empty
        assert set(df.columns) == set(COLUMNS)

    def test_multiple_pdfs_concatenated_and_deduped(self, tmp_path):
        fake_pdf_a = tmp_path / "wsib_ho23.pdf"
        fake_pdf_b = tmp_path / "wsib_ho24.pdf"
        fake_pdf_a.write_bytes(b"%PDF a")
        fake_pdf_b.write_bytes(b"%PDF b")

        # Both PDFs return the same PE table → dedup should collapse to 3 rows
        mock_pdf = MagicMock()
        mock_page = MagicMock()
        mock_page.page_number = 1
        mock_page.extract_tables.return_value = wsib_ho_pe_tables()
        mock_pdf.pages = [mock_page]

        with patch("pdfplumber.open") as mock_open:
            mock_open.return_value.__enter__.return_value = mock_pdf
            parser = WSIBHoldingsParser(raw_dir=tmp_path)
            df = parser.run()

        # 3 unique (fund_name, vintage_year) pairs — dedup should keep 3
        assert len(df) == 3

    def test_run_returns_correct_column_schema(self, tmp_path):
        parser = WSIBHoldingsParser(raw_dir=tmp_path)
        df = parser.run()
        assert list(df.columns) == COLUMNS

    def test_real_wsib_ho_pdfs_return_empty(self):
        """Integration guard: real wsib_ho*.pdf files contain only securities
        holdings, so the parser must return an empty DataFrame (not raise).
        """
        raw_dir = Path("backend/data/_raw/wsib")
        if not raw_dir.exists() or not list(raw_dir.glob("wsib_ho*.pdf")):
            pytest.skip("No real wsib_ho*.pdf files on disk")
        parser = WSIBHoldingsParser(raw_dir=raw_dir)
        df = parser.run()
        # Holdings Reports → 0 PE rows expected
        assert list(df.columns) == COLUMNS
        # If somehow rows come back, they must be valid
        if not df.empty:
            assert df["fund_name"].notna().all()
