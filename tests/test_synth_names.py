"""Unit tests for backend.data_pipeline.synth.names."""
from __future__ import annotations

import pytest

from backend.data_pipeline.synth import names


def test_lp_root_pool_has_at_least_100_roots():
    roots = names.lp_root_pool(100, seed=42)
    assert len(roots) == 100
    assert len(set(roots)) == 100, "LP roots must be unique"


def test_lp_root_pool_oversize_raises():
    with pytest.raises(ValueError):
        names.lp_root_pool(1000, seed=42)


def test_lp_name_for_produces_nonempty_string():
    name = names.lp_name_for("Pension", "Zephyr")
    assert isinstance(name, str)
    assert name.startswith("Zephyr")
    assert len(name) > len("Zephyr")


def test_gp_root_pool_produces_unique_pairs():
    pairs = names.gp_root_pool(500, seed=42)
    assert len(pairs) == 500
    assert len(set(pairs)) == 500, "GP (root, suffix_idx) pairs must be unique"


def test_gp_name_for_deterministic():
    assert names.gp_name_for("Ashwood", 0) == names.gp_name_for("Ashwood", 0)


def test_fund_name_composes_gp_and_roman():
    fn = names.fund_name("Ashwood Capital", "Partners", 3)
    assert "Ashwood Capital" in fn
    assert "III" in fn


def test_fund_name_handles_sequence_above_pool():
    # Pool currently has up to XV; beyond should clip.
    fn = names.fund_name("Ashwood", "", 50)
    assert fn  # should not crash


def test_assert_no_collision_raises_on_hit():
    with pytest.raises(ValueError):
        names.assert_no_collision(
            ["Blackstone"], banned={"Blackstone"}, label="test",
        )


def test_assert_no_collision_passes_when_disjoint():
    names.assert_no_collision(
        ["Zephyr", "Nimbus"], banned={"Blackstone"}, label="test",
    )


def test_series_token_for_deterministic():
    assert names.series_token_for("Buyout", 42) == names.series_token_for("Buyout", 42)
