"""CalSTRS AB 2833 scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.scrape_pension_calstrs import (
    CalSTRSScraper,
    _parse_currency,
    _parse_data_line,
    _parse_irr,
    _parse_multiple,
    parse_calstrs_text,
)


# A realistic sample of AB 2833 lines, lifted (with light paraphrasing) from
# the FY2024 / Sep-2025 release. Mix of 11-numeric and 12-numeric rows,
# Part A and Part B, so we exercise both row shapes.
_FIXTURE_TEXT = """\
Attachment 1
Investment Committee — Item 6
Report Pursuant to Assembly Bill 2833
Fiscal Year Ending June 30, 2024

Part A: Investments and commitments made on or after January 1, 2017
ID Fund Name Vintage Commitment Contributions Distributions Cash+RV MgmtFees OtherFees Carried OtherGP Multiple NetIRR GrossIRR RealizedGL

1 AlpInvest Co-Investment Fund VII, L.P. 2017 150,000,000 141,247,136 74,283,843 267,998,689 871,753 424,192 0 0 1.7 14.4% 29,492,773
2 Apax IX USD, L.P. 2017 300,000,000 325,152,555 381,685,188 614,355,304 2,119,336 870,915 0 0 1.9 18.9% 216,839,731
61 GGV Capital VII L.P. 2019 48,000,000 45,840,000 2,464,334 55,305,473 722,416 20,440 0 0 1.2 4.9% 9.9% 8,112,358
62 GGV Capital VIII Plus L.P. 2021 18,000,000 9,990,000 0 10,529,719 0 9,229 0 0 1.1 2.4% 3.4% 1,532,989

Part B: Investments and commitments made prior to January 1, 2017
1 New Enterprise Associates VIII, L.P. 1998 50,000,000 50,000,000 81,810,107 82,897,511 0 5,920 0 0 1.7 30.6% 25,338,606
117 Clayton, Dubilier & Rice Fund IX, L.P. 2014 200,000,000 201,316,124 359,647,930 486,111,783 0 349,541 7,143,674 476,761 2.4 19.6% 178,284,387
"""


def test_parses_11numeric_row() -> None:
    """Part A row without gross IRR (11 numerics)."""
    line = "1 AlpInvest Co-Investment Fund VII, L.P. 2017 150,000,000 141,247,136 74,283,843 267,998,689 871,753 424,192 0 0 1.7 14.4% 29,492,773"
    parsed = _parse_data_line(line)
    assert parsed is not None
    assert parsed["fund_name"] == "AlpInvest Co-Investment Fund VII, L.P."
    assert parsed["vintage_year"] == 2017
    assert parsed["capital_committed"] == pytest.approx(150_000_000.0)
    assert parsed["net_irr"] == pytest.approx(0.144)
    assert parsed["investment_multiple"] == pytest.approx(1.7)
    assert parsed["lp_name"] == "CalSTRS"


def test_parses_12numeric_row_with_gross_irr() -> None:
    """Part A row with gross IRR column — take the *net* IRR, not gross."""
    line = "61 GGV Capital VII L.P. 2019 48,000,000 45,840,000 2,464,334 55,305,473 722,416 20,440 0 0 1.2 4.9% 9.9% 8,112,358"
    parsed = _parse_data_line(line)
    assert parsed is not None
    assert parsed["vintage_year"] == 2019
    assert parsed["net_irr"] == pytest.approx(0.049)  # 4.9% (net) — not 9.9% gross
    assert parsed["investment_multiple"] == pytest.approx(1.2)


def test_parse_full_fixture() -> None:
    """parse_calstrs_text walks the fixture and extracts all 6 data rows."""
    rows = parse_calstrs_text(_FIXTURE_TEXT)
    assert len(rows) == 6
    names = [r["fund_name"] for r in rows]
    assert "Clayton, Dubilier & Rice Fund IX, L.P." in names
    # Vintage range sanity
    vintages = [r["vintage_year"] for r in rows]
    assert min(vintages) == 1998
    assert max(vintages) == 2021


def test_fund_name_with_embedded_year_still_parses() -> None:
    """'Hony Capital Fund 2008, L.P.' has a year in its name but the
    *trailing* year is the vintage. Make sure we anchor on the trailing
    year, not the embedded one."""
    line = "54 Hony Capital Fund 2008, L.P. 2008 50,000,000 47,176,362 27,826,282 32,259,227 12,865 100 0 0 0.7 -5.2% -1,964,210"
    parsed = _parse_data_line(line)
    assert parsed is not None
    # Fund name preserved verbatim (including the 2008 suffix).
    assert parsed["fund_name"] == "Hony Capital Fund 2008, L.P."
    assert parsed["vintage_year"] == 2008
    assert parsed["net_irr"] == pytest.approx(-0.052)


def test_skips_header_and_totals_lines() -> None:
    """Section headers, blanks, and totals rows must be skipped."""
    for bad in [
        "",
        "Attachment 1",
        "ID Fund Name Vintage Commitment",
        "Total Private Equity 2017 10,000,000,000",
        "Page 4",
    ]:
        assert _parse_data_line(bad) is None


def test_parse_currency() -> None:
    assert _parse_currency("$150,000,000") == pytest.approx(150_000_000.0)
    assert _parse_currency("") != _parse_currency("")  # NaN != NaN
    assert math.isnan(_parse_currency("N/M"))


def test_parse_irr() -> None:
    assert _parse_irr("14.4%") == pytest.approx(0.144)
    assert _parse_irr("-5.2%") == pytest.approx(-0.052)
    assert math.isnan(_parse_irr("n.m."))


def test_parse_multiple() -> None:
    assert _parse_multiple("1.7") == pytest.approx(1.7)
    assert _parse_multiple("2.4x") == pytest.approx(2.4)
    assert math.isnan(_parse_multiple("n/m"))


def test_scraper_constructs(tmp_path: Path) -> None:
    s = CalSTRSScraper(output_dir=tmp_path)
    assert s.name == "calstrs"
    assert s.lp_name == "CalSTRS"


def test_contract_accepts_realistic_size(tmp_path: Path) -> None:
    """AB 2833 publishes ~400 rows; contract must not fail at that size."""
    s = CalSTRSScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(400)],
        "vintage_year": [2000 + (i % 25) for i in range(400)],
    })
    s.contract().validate(df)
