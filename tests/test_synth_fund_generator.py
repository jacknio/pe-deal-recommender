"""Unit tests for backend.data_pipeline.synth.fund_generator."""
from __future__ import annotations

import pytest

from backend.data_pipeline.synth import fund_generator


def test_generate_funds_returns_requested_count_approx():
    """Count may be a little under the target if GP-size sampling stops early."""
    funds = fund_generator.generate_funds(n_funds=1000, seed=42, today_year=2026)
    assert 800 <= len(funds) <= 1000


def test_fund_id_dense_zero_indexed():
    """LGBM encoder requires dense 0..N-1 fund_ids."""
    funds = fund_generator.generate_funds(n_funds=1000, seed=42)
    ids = sorted(funds["fund_id"].tolist())
    assert ids == list(range(len(ids)))


def test_all_target_sizes_positive():
    funds = fund_generator.generate_funds(n_funds=1000, seed=42)
    assert (funds["target_size_usd_millions"] > 0).all()


def test_gp_firm_id_dense():
    funds = fund_generator.generate_funds(n_funds=1000, seed=42)
    gp_ids = sorted(set(funds["gp_firm_id"]))
    assert gp_ids == list(range(len(gp_ids)))


def test_strategy_mix_roughly_matches_target():
    """Sample a large pool and verify Buyout/Growth/Venture within 5 pts of target."""
    funds = fund_generator.generate_funds(n_funds=3000, seed=42)
    mix = funds["strategy"].value_counts(normalize=True)
    assert 0.45 <= mix.get("Buyout", 0) <= 0.55
    assert 0.13 <= mix.get("Growth", 0) <= 0.23
    assert 0.08 <= mix.get("Venture", 0) <= 0.17


def test_sec_semantic_columns_are_nan():
    """pfid, gav_usd, adv_* must be NaN — SEC-only semantic."""
    import pandas as pd
    funds = fund_generator.generate_funds(n_funds=500, seed=42)
    for col in ["pfid", "gav_usd", "is_master", "master_pfid", "adv_state", "adv_country"]:
        assert funds[col].isna().all(), f"{col} should be NaN for synthetic funds"


def test_vintage_year_in_sane_range():
    funds = fund_generator.generate_funds(n_funds=1000, seed=42, today_year=2026)
    assert funds["vintage_year"].min() >= 1990
    assert funds["vintage_year"].max() <= 2027


def test_vintage_half_binary():
    funds = fund_generator.generate_funds(n_funds=500, seed=42)
    assert set(funds["vintage_half"].unique()).issubset({"H1", "H2"})


def test_sequence_positive():
    funds = fund_generator.generate_funds(n_funds=500, seed=42)
    assert (funds["fund_sequence_number"] >= 1).all()


def test_gp_track_record_percentile_in_unit_interval():
    funds = fund_generator.generate_funds(n_funds=500, seed=42)
    assert (funds["gp_track_record_irr_percentile"] >= 0.0).all()
    assert (funds["gp_track_record_irr_percentile"] <= 1.0).all()


def test_deterministic_given_seed():
    import pandas as pd
    a = fund_generator.generate_funds(n_funds=300, seed=42)
    b = fund_generator.generate_funds(n_funds=300, seed=42)
    pd.testing.assert_frame_equal(a, b)
