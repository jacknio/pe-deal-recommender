"""Smoke + parser-unit tests for the pension scrapers.

Network-free. Validates:
  * stubs return empty DataFrames + contract accepts empty
  * WSIB / Florida SBA / NYSCRF parsers extract rows from synthetic inputs
  * currency / IRR / multiple parsers handle edge cases
"""
from __future__ import annotations

from pathlib import Path

import math
import pandas as pd
import pytest

from backend.data_pipeline.scrape_pension_nyscrf import (
    NYSCRFScraper,
    _clean_fund_name,
    _extract_pe_rows_from_text,
    _parse_money as _nyscrf_money,
    _last_n_months,
)
from backend.data_pipeline.scrape_pension_oregon import OregonPERFScraper
from backend.data_pipeline.scrape_pension_psers import PSERSScraper
from backend.data_pipeline.scrape_pension_wsib import (
    WSIBScraper,
    _parse_currency,
    _parse_irr,
    _parse_multiple,
    _parse_pe_table,
    _parse_wsib_ir_text,
)
from backend.data_pipeline.scrape_pension_florida_sba import FloridaSBAScraper


# ── Stubs ────────────────────────────────────────────────────────────────────

def test_oregon_parser_extracts_known_row():
    """Fixture a small chunk of Oregon's known PE table layout."""
    # Build a minimal fixture PDF-like table — list of rows, each a list of cells
    fixture = [
        ["Fund Name", "Vintage", "Committed ($M)", "Called ($M)",
         "Distributions ($M)", "NAV ($M)", "Net IRR", "TVPI"],
        ["TPG Partners VIII", "2022", "150.0", "90.0", "10.0", "110.0", "12.3%", "1.33x"],
        ["Blackstone Capital Partners VIII", "2020", "200.0", "180.0", "60.0", "190.0", "15.6%", "1.39x"],
    ]
    from backend.data_pipeline.scrape_pension_oregon import _extract_rows_from_table
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "TPG Partners VIII"
    assert rows[0]["vintage_year"] == 2022
    assert rows[0]["capital_committed"] == 150_000_000.0
    assert rows[0]["net_irr"] == pytest.approx(0.123)
    assert rows[0]["investment_multiple"] == pytest.approx(1.33)
    assert rows[0]["lp_name"] == "Oregon PERF"


def test_psers_parser_extracts_known_row():
    fixture = [
        ["Partnership", "Vintage Year", "Commitment",
         "Contributions", "Distributions", "NAV", "IRR", "TVPI"],
        ["Apollo Fund IX", "2021", "$250,000,000", "$200,000,000",
         "$80,000,000", "$240,000,000", "16.2%", "1.28x"],
    ]
    from backend.data_pipeline.scrape_pension_psers import _extract_rows_from_table
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "Apollo Fund IX"
    assert rows[0]["vintage_year"] == 2021
    assert rows[0]["capital_committed"] == 250_000_000.0
    assert rows[0]["net_irr"] == pytest.approx(0.162)
    assert rows[0]["investment_multiple"] == pytest.approx(1.28)
    assert rows[0]["lp_name"] == "PSERS"


# ── NYSCRF parsers ───────────────────────────────────────────────────────────

def test_nyscrf_money_parser():
    assert _nyscrf_money("$100 million") == 100_000_000.0
    assert _nyscrf_money("$1.5 billion") == 1_500_000_000.0
    assert _nyscrf_money("$100,000,000") == 100_000_000.0
    assert math.isnan(_nyscrf_money(""))
    assert math.isnan(_nyscrf_money(None))


def test_nyscrf_last_n_months_basic():
    from datetime import date
    months = _last_n_months(3, today=date(2025, 3, 15))
    assert months == [("march", 2025), ("february", 2025), ("january", 2025)]


def test_nyscrf_last_n_months_year_boundary():
    from datetime import date
    months = _last_n_months(4, today=date(2025, 2, 1))
    assert months == [
        ("february", 2025), ("january", 2025),
        ("december", 2024), ("november", 2024),
    ]


def test_nyscrf_text_extractor_finds_pe_rows():
    text = """
    Monthly Transaction Report

    Private Equity

    Apollo Fund IX $200 million
    Blackstone Capital Partners VII $500 million
    Carlyle Partners VIII $150,000,000
    Total commitments $850 million

    Other Section Content
    Non-fund line $50 million should not appear
    """
    rows = _extract_pe_rows_from_text(text, year=2025)
    names = [r["fund_name"] for r in rows]
    # At least the three explicit funds above should surface
    assert any("Apollo" in n for n in names)
    assert any("Blackstone" in n for n in names)
    assert any("Carlyle" in n for n in names)
    # Totals should be filtered
    assert not any(n.lower().startswith("total") for n in names)


def test_nyscrf_scraper_constructs(tmp_path: Path):
    s = NYSCRFScraper(output_dir=tmp_path)
    assert s.name == "nyscrf"
    assert s.lp_name == "NYSCRF"
    assert "{month}" in s.url_template


# ── WSIB parsers ─────────────────────────────────────────────────────────────

def test_wsib_currency_parser():
    assert _parse_currency("$100,000,000") == 100_000_000.0
    assert _parse_currency("100.5") == 100.5
    assert math.isnan(_parse_currency(""))
    assert math.isnan(_parse_currency("N/M"))


def test_wsib_irr_parser():
    assert _parse_irr("12.3%") == pytest.approx(0.123)
    assert math.isnan(_parse_irr("N/M"))
    assert math.isnan(_parse_irr(""))


def test_wsib_multiple_parser():
    assert _parse_multiple("1.5x") == 1.5
    assert _parse_multiple("2.0") == 2.0
    assert math.isnan(_parse_multiple("N/M"))


def test_wsib_pe_table_parser_extracts_rows():
    table = [
        ["Fund Name", "Vintage", "Commitment", "Paid-In", "Distributed", "Market Value", "IRR", "Multiple"],
        ["Apollo Fund IX", "2019", "$200,000,000", "$180,000,000", "$50,000,000", "$250,000,000", "12.3%", "1.6x"],
        ["Carlyle Partners VIII", "2020", "$150,000,000", "$90,000,000", "$10,000,000", "$120,000,000", "8.5%", "1.4x"],
        ["Total", "", "$350,000,000", "", "", "", "", ""],
    ]
    rows = _parse_pe_table(table, lp_name="WSIB")
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "Apollo Fund IX"
    assert rows[0]["vintage_year"] == 2019
    assert rows[0]["capital_committed"] == 200_000_000.0
    assert rows[0]["net_irr"] == pytest.approx(0.123)
    assert rows[0]["investment_multiple"] == pytest.approx(1.6)
    assert rows[0]["lp_name"] == "WSIB"


def test_wsib_pe_table_parser_skips_bad_rows():
    # Missing fund_name column → nothing extracted
    table = [
        ["A", "B", "C"],
        ["x", "y", "z"],
    ]
    rows = _parse_pe_table(table, lp_name="WSIB")
    assert rows == []


def test_wsib_ir_text_parser_extracts_rows():
    text = (
        "Corporate Finance/Buyout - Large\n"
        "Advent International GPE VII-B, L.P. 8/27/2012 400,000,000 384,020,122 "
        "16,000,020 32,117,988 663,657,497 695,775,485 1.8x 311,755,363 13.14%\n"
        "Apax Europe V-A, L.P. 4/19/2001 111,912,000 144,302,068 - - "
        "303,563,931 303,563,931 2.1x 159,261,863 36.19%\n"
    )
    rows = _parse_wsib_ir_text(text, lp_name="WSIB")
    assert len(rows) == 2
    advent = rows[0]
    assert advent["fund_name"].startswith("Advent International GPE VII-B")
    assert advent["vintage_year"] == 2012
    assert advent["capital_committed"] == 400_000_000.0
    assert abs(advent["net_irr"] - 0.1314) < 1e-6
    assert abs(advent["investment_multiple"] - 1.8) < 1e-6
    assert rows[1]["vintage_year"] == 2001


def test_wsib_ir_text_parser_handles_na_and_totals():
    text = (
        "Advent International GPE XI-E SCSp N/A 500,000,000 - - - - - N/A - N/A\n"
        "Total Corporate Finance 1,000,000,000 500,000,000 - - 1,000,000,000 "
        "1,000,000,000 1.0x 0 0.0%\n"
    )
    rows = _parse_wsib_ir_text(text, lp_name="WSIB")
    # Totals line skipped; the XI-E row has N/A in date/IRR/mult but still has a
    # committed value and is kept (vintage=0, numerics NaN).
    assert len(rows) == 1
    assert rows[0]["fund_name"].startswith("Advent International GPE XI-E")
    assert rows[0]["vintage_year"] == 0
    assert rows[0]["capital_committed"] == 500_000_000.0


def test_wsib_scraper_constructs(tmp_path: Path):
    s = WSIBScraper(output_dir=tmp_path)
    assert s.name == "wsib"
    assert s.lp_name == "WSIB"


def test_wsib_contract_validates_synthetic(tmp_path: Path):
    s = WSIBScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(100)],
        "vintage_year": [2010 + (i % 15) for i in range(100)],
    })
    s.contract().validate(df)


# ── Florida SBA ──────────────────────────────────────────────────────────────

def test_florida_sba_scraper_constructs(tmp_path: Path):
    s = FloridaSBAScraper(output_dir=tmp_path)
    assert s.name == "florida_sba"
    assert s.lp_name == "Florida SBA"
    # url_alt should be the primary (quarterly alt-asset report is richer)
    assert s.url_primary.lower().endswith(".pdf")


def test_florida_sba_contract_validates_synthetic(tmp_path: Path):
    s = FloridaSBAScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(100)],
        "vintage_year": [2010] * 100,
    })
    s.contract().validate(df)


# ── NYSCRF fund-name cleanup ─────────────────────────────────────────────────

def test_clean_fund_name_strips_en_dash_manager_attribution():
    # en-dash (U+2013) + manager name after it should be removed
    result = _clean_fund_name("NB Co-Investment Fund III, L.P. \u2013 Neuberger Berman Group LLC")
    assert result == "NB Co-Investment Fund III, L.P"


def test_clean_fund_name_strips_em_dash_manager_attribution():
    # em-dash (U+2014) variant
    result = _clean_fund_name("Apollo Strategic Value Fund \u2014 Apollo Global Management")
    assert result == "Apollo Strategic Value Fund"


def test_clean_fund_name_strips_nyscrf_prefix_when_fund_suffix_present():
    result = _clean_fund_name("NYSCRF KKR North America Fund XIV")
    assert result == "KKR North America Fund XIV"


def test_clean_fund_name_keeps_nyscrf_prefix_when_no_fund_suffix():
    # No real fund keyword — keep prefix to avoid erasing signal
    result = _clean_fund_name("NYSCRF Direct Equity Co-Invest")
    assert "NYSCRF" in result


def test_clean_fund_name_trims_trailing_punctuation():
    result = _clean_fund_name("Vista Equity Partners Fund VIII, L.P.,")
    assert result == "Vista Equity Partners Fund VIII, L.P"


def test_clean_fund_name_returns_non_string_unchanged():
    # pandas can pass NaN etc. — must round-trip unchanged
    result = _clean_fund_name(float("nan"))
    assert result != result  # NaN != NaN


def test_clean_fund_name_strips_trailing_lone_en_dash():
    # Names ending in " – " with no manager text (trailing noise)
    result = _clean_fund_name("GCM Grosvenor \u2013")
    assert result == "GCM Grosvenor"


def test_clean_fund_name_strips_ascii_hyphen_manager_attribution():
    # " - " before a capital letter is also treated as attribution separator
    result = _clean_fund_name("Sage Equity Investors, L.P. - Leonard Green & Partners")
    assert result == "Sage Equity Investors, L.P"


def test_clean_fund_name_double_dash_tail_cleaned():
    # Some names have two en-dashes: "Fund – Manager –"
    result = _clean_fund_name("GrowthCurve Capital Partners II, L.P. \u2013 GrowthCurve Capital LLC \u2013")
    assert result == "GrowthCurve Capital Partners II, L.P"
