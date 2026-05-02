"""Tests for Future Fund (Australia) stub scraper.

Validates that the stub returns an empty DataFrame and that the contract
accepts it — so the build pipeline never hard-fails on this LP.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_future_fund_au import FutureFundAUScraper


def test_future_fund_au_constructs(tmp_path: Path):
    s = FutureFundAUScraper(output_dir=tmp_path)
    assert s.name == "future_fund_au"
    assert s.lp_name == "Future Fund"


def test_future_fund_au_returns_empty(tmp_path: Path):
    s = FutureFundAUScraper(output_dir=tmp_path)
    df = s.scrape()
    assert df.empty


def test_future_fund_au_contract_accepts_empty(tmp_path: Path):
    s = FutureFundAUScraper(output_dir=tmp_path)
    df = s.scrape()
    s.contract().validate(df)  # must not raise


def test_future_fund_au_schema_columns(tmp_path: Path):
    s = FutureFundAUScraper(output_dir=tmp_path)
    df = s.scrape()
    expected = [
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    ]
    assert list(df.columns) == expected
