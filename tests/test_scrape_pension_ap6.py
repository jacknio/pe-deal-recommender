"""Fixture-based tests for the AP6 scraper.

Network-free — all tests operate on synthetic text that mimics the AP6
Innehavslista (Holdings List) PDF format.

AP6 is thin-tier: fund names and inferred vintages are extracted; commitment
amounts and performance metrics are not publicly disclosed.
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.scrape_pension_ap6 import (
    AP6Scraper,
    _extract_rows_from_pdf_text,
    _infer_vintage_from_name,
    _COLUMNS,
)


# ── vintage inference tests ───────────────────────────────────────────────────

def test_infer_vintage_from_year_in_name():
    assert _infer_vintage_from_name("Accent Equity 2012 L.P.") == 2012


def test_infer_vintage_from_roman_numeral():
    # Roman VIII → 2016 in the coarse map
    result = _infer_vintage_from_name("EQT VIII (No.1) SCSp")
    assert result > 2000  # should resolve to some year, not 0


def test_infer_vintage_roman_x():
    result = _infer_vintage_from_name("AlpInvest Co-Investment Fund X")
    assert result > 2000


def test_infer_vintage_no_hint():
    # No year embedded, no roman numeral → returns 0
    result = _infer_vintage_from_name("Some Random Fund")
    assert result == 0


# ── text extraction tests ─────────────────────────────────────────────────────

_FIXTURE_TEXT = """\
Sjätte AP-fonden/AP6
Equities and holdings in unlisted funds and companies 2025-12-31

Total holdings
Funds Capital share %
Accent Equity 2012 L.P. 10,0%
AlpInvest Co-Investment Fund (Lux Feeder) VII, SCSp 23,6%
AlpInvest Secondaries Fund (Lux Feeder) VI, SCSp 32,8%
American Securities Partners VIII, L.P. 1,0%
Andreessen Horowitz Fund VII, L.P. 0,4%
Andreessen Horowitz Fund VIII, L.P. 0,5%
EQT VIII (No.1) SCSp 1,8%
EQT X (NO.1) EUR SCSP 0,9%
General Atlantic Partners AIV-1 B, L.P. Pending information on capital share
FSN Capital IV L.P. 7,1%
FSN Capital V L.P. 4,4%
Spark Capital VI, L.P. 2,2%
Scope Growth III L.P. 16,7% In liquidation

Co-investments Capital share %
EQT Future Co-Investment (C) SCSp 15,4%
EQT IX Co-Investment (C) SCSp 3,6%
Hg Vivaldi Co-Invest L.P. 17,5%
"""


def test_extract_rows_returns_funds():
    rows = _extract_rows_from_pdf_text(_FIXTURE_TEXT)
    names = [r["fund_name"] for r in rows]
    assert any("Accent Equity 2012" in n for n in names)
    assert any("AlpInvest" in n for n in names)
    assert any("EQT VIII" in n for n in names)
    assert any("FSN Capital IV" in n for n in names)


def test_extract_rows_no_duplicates():
    rows = _extract_rows_from_pdf_text(_FIXTURE_TEXT)
    names = [r["fund_name"] for r in rows]
    assert len(names) == len(set(names))


def test_extract_rows_lp_name():
    rows = _extract_rows_from_pdf_text(_FIXTURE_TEXT)
    for row in rows:
        assert row["lp_name"] == "AP6"


def test_extract_rows_commitment_is_nan():
    """AP6 does not disclose commitment amounts — capital_committed must be NaN."""
    rows = _extract_rows_from_pdf_text(_FIXTURE_TEXT)
    for row in rows:
        assert math.isnan(row["capital_committed"])
        assert math.isnan(row["net_irr"])
        assert math.isnan(row["investment_multiple"])


def test_extract_rows_accent_equity_vintage():
    rows = _extract_rows_from_pdf_text(_FIXTURE_TEXT)
    accent = next((r for r in rows if "Accent Equity 2012" in r["fund_name"]), None)
    assert accent is not None
    assert accent["vintage_year"] == 2012


def test_extract_rows_skips_header_lines():
    rows = _extract_rows_from_pdf_text(_FIXTURE_TEXT)
    names = [r["fund_name"] for r in rows]
    # Header / metadata lines should not appear as fund names
    assert not any("Sjätte" in n for n in names)
    assert not any("Total holdings" in n for n in names)
    assert not any("Capital share" in n for n in names)


def test_extract_rows_co_investments_included():
    """Co-investments are also PE funds and should be extracted."""
    rows = _extract_rows_from_pdf_text(_FIXTURE_TEXT)
    names = [r["fund_name"] for r in rows]
    assert any("EQT Future Co-Investment" in n for n in names)
    assert any("Hg Vivaldi Co-Invest" in n for n in names)


def test_extract_rows_strips_percentage():
    """Fund names should not contain trailing percentage annotations."""
    rows = _extract_rows_from_pdf_text(_FIXTURE_TEXT)
    for row in rows:
        assert "%" not in row["fund_name"], f"Name contains %: {row['fund_name']}"


def test_extract_rows_strips_in_liquidation():
    """'In liquidation' should be stripped from fund name."""
    rows = _extract_rows_from_pdf_text(_FIXTURE_TEXT)
    for row in rows:
        assert "In liquidation" not in row["fund_name"]


def test_extract_rows_strips_pending():
    """'Pending information on capital share' should be stripped."""
    rows = _extract_rows_from_pdf_text(_FIXTURE_TEXT)
    for row in rows:
        assert "Pending" not in row["fund_name"]


# ── Scraper construction + contract tests ────────────────────────────────────

def test_ap6_scraper_constructs(tmp_path: Path):
    s = AP6Scraper(output_dir=tmp_path)
    assert s.name == "ap6"
    assert s.lp_name == "AP6"


def test_ap6_contract_validates_synthetic(tmp_path: Path):
    s = AP6Scraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i} L.P." for i in range(100)],
        "vintage_year": [2010 + (i % 15) for i in range(100)],
    })
    s.contract().validate(df)  # should not raise


def test_ap6_contract_rejects_oversized(tmp_path: Path):
    s = AP6Scraper(output_dir=tmp_path)
    df = pd.DataFrame({"fund_name": [f"Fund {i}" for i in range(400)]})
    with pytest.raises(ValueError, match="row count"):
        s.contract().validate(df)


def test_ap6_contract_accepts_empty(tmp_path: Path):
    s = AP6Scraper(output_dir=tmp_path)
    empty_df = pd.DataFrame(columns=_COLUMNS)
    s.contract().validate(empty_df)  # min_rows=0 → should not raise


def test_ap6_columns_schema():
    required = {
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    }
    assert required == set(_COLUMNS)
