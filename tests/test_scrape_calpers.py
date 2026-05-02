"""CalPERS scraper tests — focus on HTML parsing correctness + contract behavior.
No network access; fixture HTML strings only.
"""
from __future__ import annotations

from pathlib import Path

import math
import pandas as pd
import pytest

from backend.data_pipeline.scrape_calpers import (
    CalPERSScraper,
    parse_calpers_html,
    _parse_currency,
    _parse_irr,
    _parse_multiple,
)


# ── Fixture HTML ──────────────────────────────────────────────────────────────

FIXTURE_HTML = """
<html><body>
<table class="performance-table">
  <thead>
    <tr>
      <th>Fund</th><th>Vintage Year</th><th>Capital Committed</th>
      <th>Cash In</th><th>Cash Out</th>
      <th>Cash Out &amp; Remaining Value</th>
      <th>Net IRR</th><th>Investment Multiple</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><input /></td><td><input /></td><td></td><td></td>
      <td></td><td></td><td></td><td></td>
    </tr>
    <tr>
      <td>2024 Golden Bay, L.P.</td><td>2025</td><td>$100,000,000</td>
      <td>$24,096,354</td><td>$0</td><td>$25,746,982</td>
      <td>N/M</td><td>N/M</td>
    </tr>
    <tr>
      <td>57 Stars Global Opportunities Fund 2 (CalPERS), LLC</td><td>2009</td>
      <td>$500,000,000</td><td>$530,332,243</td>
      <td>$537,037,595</td><td>$757,666,632</td>
      <td>5.7%</td><td>1.4x</td>
    </tr>
    <tr>
      <td>AACP AP Investors, L.P.</td><td>2007</td>
      <td>$14,108,080</td><td>$15,007,205</td>
      <td>$16,976,917</td><td>$16,976,917</td>
      <td>2.0%</td><td>1.1x</td>
    </tr>
  </tbody>
</table>
</body></html>
"""


# ── Parse tests ───────────────────────────────────────────────────────────────

def test_parse_currency_handles_dollars_and_commas():
    assert _parse_currency("$100,000,000") == 100_000_000.0
    assert _parse_currency("$24,096,354") == 24_096_354.0
    assert _parse_currency("$0") == 0.0


def test_parse_currency_returns_nan_on_empty_or_bad_input():
    assert math.isnan(_parse_currency(""))
    assert math.isnan(_parse_currency("N/M"))
    assert math.isnan(_parse_currency(None))


def test_parse_irr_handles_percent_and_nm():
    assert _parse_irr("5.7%") == pytest.approx(0.057)
    assert _parse_irr("2.0%") == pytest.approx(0.02)
    assert math.isnan(_parse_irr("N/M"))
    assert math.isnan(_parse_irr(""))


def test_parse_multiple_handles_x_suffix_and_nm():
    assert _parse_multiple("1.4x") == pytest.approx(1.4)
    assert _parse_multiple("1.1x") == pytest.approx(1.1)
    assert math.isnan(_parse_multiple("N/M"))


def test_parse_calpers_html_extracts_data_rows():
    df = parse_calpers_html(FIXTURE_HTML)
    # 3 data rows in fixture, 1 skipped search-input row
    assert len(df) == 3
    assert set(df.columns) >= {
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    }
    assert (df["lp_name"] == "CalPERS").all()


def test_parse_calpers_html_types():
    df = parse_calpers_html(FIXTURE_HTML)
    # Vintage year is int
    assert df["vintage_year"].dtype.kind in ("i", "u")
    # Currencies are floats
    assert df["capital_committed"].dtype.kind == "f"
    # IRR + multiple are floats (possibly NaN)
    assert df["net_irr"].dtype.kind == "f"
    assert df["investment_multiple"].dtype.kind == "f"


def test_parse_calpers_html_handles_nm_as_nan():
    df = parse_calpers_html(FIXTURE_HTML)
    first_row = df.iloc[0]  # 2024 Golden Bay, L.P. has N/M IRR + multiple
    assert math.isnan(first_row["net_irr"])
    assert math.isnan(first_row["investment_multiple"])


def test_parse_calpers_html_rejects_no_table():
    with pytest.raises(ValueError, match="no <table>"):
        parse_calpers_html("<html><body><p>No data</p></body></html>")


# ── Scraper construction + contract tests ────────────────────────────────────

def test_calpers_scraper_constructs(tmp_path: Path):
    s = CalPERSScraper(output_dir=tmp_path)
    assert s.name == "calpers"
    assert s.lp_name == "CalPERS"
    assert s.url.startswith("https://www.calpers.ca.gov/")


def test_calpers_contract_validates_synthetic(tmp_path: Path):
    s = CalPERSScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(500)],
        "vintage_year": [2000 + (i % 25) for i in range(500)],
    })
    s.contract().validate(df)  # should not raise


def test_calpers_contract_rejects_out_of_bounds(tmp_path: Path):
    s = CalPERSScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(50)],   # below min 200
        "vintage_year": [2020] * 50,
    })
    with pytest.raises(ValueError, match="row count"):
        s.contract().validate(df)
