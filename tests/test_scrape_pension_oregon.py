"""Oregon PERF PE scraper tests — fixture-based, no network access.

Covers the D20 text-based parser path. The 2025+ OPERF_Private_Equity_Portfolio
PDF renders each row as whitespace-separated text (no real column grid),
so pdfplumber's extract_tables yields a degenerate result and we fall
through to `parse_oregon_text`.
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.scrape_pension_oregon import (
    OregonPERFScraper,
    _clean_money,
    parse_oregon_text,
)


_FIXTURE_TEXT = """\
Oregon Public Employees Retirement Fund
Private Equity Portfolio
As of September 30, 2025
($ in millions)
Vintage Capital Total Capital Total Capital Fair Market Total Value
Partnership IRR1
Year Commitment Contributed Distributed Value Multiple 1

2000 2000 Riverside Capital Appreciation Fund $50.0 $45.7 $80.4 $0.0 1.76x 19.1%
2012 A&M Capital Partners $100.0 $75.4 $135.3 $28.1 2.17x 24.8%
2021 A&M Capital Partners III $200.0 $63.4 $3.8 $83.2 1.37x n.m.
2018 A&M Capital Partners Europe I $151.5 $124.8 $6.7 $206.7 1.71x 16.1%
* 2007 Apax Europe VII $199.5 $220.7 $274.1 $0.0 1.24x 4.2%
2001 BDCM Opportunity Fund $50.0 $115.2 $167.8 ($3.0) 1.43x 19.8%
2025 Advent International GPE XI SCSp $250.0 $0.0 $0.0 $0.0 n.m.

Total Portfolio $100,000.0 $90,000.0 $50,000.0 $40,000.0 1.50x 14.0%
"""


def test_parses_expected_row_count() -> None:
    rows = parse_oregon_text(_FIXTURE_TEXT)
    # All 7 data rows should parse; header lines and the Total row are skipped.
    assert len(rows) == 7


def test_strips_duplicated_leading_vintage() -> None:
    """'2000 Riverside Capital Appreciation Fund' after vintage '2000'
    should become 'Riverside Capital Appreciation Fund'."""
    rows = parse_oregon_text(_FIXTURE_TEXT)
    names = [r["fund_name"] for r in rows]
    assert "Riverside Capital Appreciation Fund" in names


def test_parses_multiple_and_irr() -> None:
    rows = parse_oregon_text(_FIXTURE_TEXT)
    by_name = {r["fund_name"]: r for r in rows}
    r = by_name["A&M Capital Partners"]
    assert r["vintage_year"] == 2012
    assert r["capital_committed"] == pytest.approx(100_000_000.0)
    assert r["net_irr"] == pytest.approx(0.248)
    assert r["investment_multiple"] == pytest.approx(2.17)


def test_handles_nm_irr() -> None:
    """A row with n.m. for IRR should still parse (IRR → NaN)."""
    rows = parse_oregon_text(_FIXTURE_TEXT)
    by_name = {r["fund_name"]: r for r in rows}
    r = by_name["A&M Capital Partners III"]
    assert math.isnan(r["net_irr"])
    assert r["investment_multiple"] == pytest.approx(1.37)


def test_handles_leading_star_marker() -> None:
    """Rows prefixed with '*' (a footnote marker in the PDF) should parse."""
    rows = parse_oregon_text(_FIXTURE_TEXT)
    names = [r["fund_name"] for r in rows]
    assert "Apax Europe VII" in names


def test_handles_parenthesized_negative_money() -> None:
    """'($3.0)' in the NAV column means negative $3.0M."""
    rows = parse_oregon_text(_FIXTURE_TEXT)
    by_name = {r["fund_name"]: r for r in rows}
    r = by_name["BDCM Opportunity Fund"]
    # NAV contributed negative value to cash_out_plus_rv
    assert r["cash_out"] == pytest.approx(167_800_000.0)
    # cash_out + nav = 167.8M + (-3.0M) = 164.8M
    assert r["cash_out_plus_remaining_value"] == pytest.approx(164_800_000.0)


def test_handles_row_with_no_multiple_and_no_irr() -> None:
    """Very-recent vintages report n.m. for both multiple and IRR."""
    rows = parse_oregon_text(_FIXTURE_TEXT)
    by_name = {r["fund_name"]: r for r in rows}
    r = by_name["Advent International GPE XI SCSp"]
    assert r["vintage_year"] == 2025
    assert math.isnan(r["investment_multiple"])
    assert math.isnan(r["net_irr"])


def test_skips_totals_row() -> None:
    rows = parse_oregon_text(_FIXTURE_TEXT)
    assert not any("Total" in r["fund_name"] for r in rows)


def test_clean_money_basic() -> None:
    assert _clean_money("$50.0") == pytest.approx(50_000_000.0)
    assert _clean_money("($3.0)") == pytest.approx(-3_000_000.0)
    assert _clean_money("1,234.5") == pytest.approx(1_234_500_000.0)
    assert math.isnan(_clean_money("N/M"))


def test_scraper_constructs(tmp_path: Path) -> None:
    s = OregonPERFScraper(output_dir=tmp_path)
    assert s.name == "oregon_perf"
    assert s.lp_name == "Oregon PERF"


def test_contract_accepts_realistic_size(tmp_path: Path) -> None:
    """2025 report has ~450 rows; contract must accept that."""
    s = OregonPERFScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(450)],
        "vintage_year": [1980 + (i % 45) for i in range(450)],
    })
    s.contract().validate(df)
