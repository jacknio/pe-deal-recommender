"""Tests for the Oregon PERF quarterly performance report parser (aggregate-only stub).

Oregon PERF's public quarterly PDFs are single-page "Summary of Performance"
sheets showing only asset-class total returns and market values — no per-fund
PE data exists in these documents.  The parser therefore always returns an empty
DataFrame with the correct schema.

Validates:
  - OregonPERFParser constructs correctly (name / lp_name)
  - scrape() returns an empty DataFrame (not None, not raising)
  - Returned DataFrame has exactly the required columns in the right order
  - run() also returns an empty DataFrame (base-class flow: scrape → validate → persist)
  - Contract accepts the empty DataFrame without raising
  - parse_oregon_perf_pdf() helper returns empty DataFrame for any path
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.scrape_pension_oregon_perf import (
    OregonPERFParser,
    parse_oregon_perf_pdf,
    _COLUMNS,
    _LP_NAME,
)

_EXPECTED_COLUMNS = [
    "fund_name",
    "gp_firm_name",
    "vintage_year",
    "commitment_usd_millions",
    "realized_irr",
    "realized_multiple",
]


# ── Construction ──────────────────────────────────────────────────────────────

def test_parser_constructs(tmp_path: Path):
    p = OregonPERFParser(output_dir=tmp_path)
    assert p.name == "oregon_perf"
    assert p.lp_name == _LP_NAME
    assert p.lp_name == "Oregon PERF"


# ── scrape() contract ────────────────────────────────────────────────────────

def test_scrape_returns_dataframe(tmp_path: Path):
    p = OregonPERFParser(output_dir=tmp_path)
    df = p.scrape()
    assert isinstance(df, pd.DataFrame)


def test_scrape_returns_empty(tmp_path: Path):
    p = OregonPERFParser(output_dir=tmp_path)
    df = p.scrape()
    assert len(df) == 0


def test_scrape_columns_exact(tmp_path: Path):
    """Columns must match the spec exactly — order matters for downstream CSV consumers."""
    p = OregonPERFParser(output_dir=tmp_path)
    df = p.scrape()
    assert list(df.columns) == _EXPECTED_COLUMNS


def test_columns_constant_matches_expected():
    """_COLUMNS module constant must equal the spec list."""
    assert _COLUMNS == _EXPECTED_COLUMNS


# ── Contract validation ──────────────────────────────────────────────────────

def test_contract_accepts_empty_dataframe(tmp_path: Path):
    p = OregonPERFParser(output_dir=tmp_path)
    df = p.scrape()
    p.contract().validate(df)  # must not raise


def test_contract_source_name(tmp_path: Path):
    p = OregonPERFParser(output_dir=tmp_path)
    c = p.contract()
    assert "OregonPERF" in c.source_name or "oregon" in c.source_name.lower()


def test_contract_min_rows_is_zero(tmp_path: Path):
    p = OregonPERFParser(output_dir=tmp_path)
    assert p.contract().expected_min_rows == 0


# ── run() end-to-end (base class flow) ───────────────────────────────────────

def test_run_returns_empty_dataframe(tmp_path: Path):
    """run() = scrape + validate + persist — must complete without raising."""
    p = OregonPERFParser(output_dir=tmp_path)
    df = p.run()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    assert list(df.columns) == _EXPECTED_COLUMNS


def test_run_writes_parquet(tmp_path: Path):
    """run() must persist a parquet artifact even when the DataFrame is empty."""
    p = OregonPERFParser(output_dir=tmp_path)
    p.run()
    parquet_file = tmp_path / "oregon_perf_raw.parquet"
    assert parquet_file.exists()


def test_run_writes_contract_json(tmp_path: Path):
    p = OregonPERFParser(output_dir=tmp_path)
    p.run()
    contract_file = tmp_path / "oregon_perf_contract.json"
    assert contract_file.exists()


# ── parse_oregon_perf_pdf() helper ───────────────────────────────────────────

def test_parse_pdf_helper_returns_empty_for_nonexistent_path(tmp_path: Path):
    """Helper must return empty DataFrame even for a path that does not exist."""
    fake_path = tmp_path / "nonexistent.pdf"
    df = parse_oregon_perf_pdf(fake_path)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    assert list(df.columns) == _EXPECTED_COLUMNS


def test_parse_pdf_helper_returns_empty_for_real_pdfs():
    """If real Oregon PERF PDFs are present, they must also yield empty (aggregate-only)."""
    raw_dir = Path("backend/data/_raw/oregon")
    if not raw_dir.is_dir():
        pytest.skip("Oregon raw PDF directory not present in this environment")
    pdfs = sorted(raw_dir.glob("*.pdf"))
    if not pdfs:
        pytest.skip("No Oregon PERF PDFs found in backend/data/_raw/oregon/")
    for pdf_path in pdfs:
        df = parse_oregon_perf_pdf(pdf_path)
        assert isinstance(df, pd.DataFrame), f"Expected DataFrame for {pdf_path.name}"
        assert len(df) == 0, (
            f"Expected 0 rows from aggregate-only PDF {pdf_path.name}, "
            f"got {len(df)}"
        )
        assert list(df.columns) == _EXPECTED_COLUMNS
