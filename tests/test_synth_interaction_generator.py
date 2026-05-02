"""Unit tests for backend.data_pipeline.synth.interaction_generator."""
from __future__ import annotations

import random

import pandas as pd
import pytest

from backend.data_pipeline.synth import (
    archetypes, fund_generator, interaction_generator, names,
)


def _build_tiny_profile(seed: int = 42, n_funds: int = 500):
    rng = random.Random(seed)
    roots = names.lp_root_pool(archetypes.expected_lp_count(), seed)
    root_iter = iter(roots)
    rows = []
    inv_id = 0
    for arch_key, arch in archetypes.ARCHETYPES.items():
        for _ in range(arch.count):
            row = archetypes.sample_lp_row(arch_key, arch, rng)
            row["name"] = names.lp_name_for(arch.name, next(root_iter))
            row["investor_id"] = inv_id
            row["ips_text"] = ""
            rows.append(row)
            inv_id += 1
    inv = pd.DataFrame(rows)
    funds = fund_generator.generate_funds(n_funds=n_funds, seed=seed)
    return inv, funds


def test_no_orphan_fund_ids():
    inv, funds = _build_tiny_profile()
    ints = interaction_generator.generate_interactions(inv, funds, seed=42)
    assert ints["fund_id"].isin(set(funds["fund_id"])).all()


def test_no_orphan_investor_ids():
    inv, funds = _build_tiny_profile()
    ints = interaction_generator.generate_interactions(inv, funds, seed=42)
    assert ints["investor_id"].isin(set(inv["investor_id"])).all()


def test_all_commitments_positive():
    inv, funds = _build_tiny_profile()
    ints = interaction_generator.generate_interactions(inv, funds, seed=42)
    assert (ints["commitment_usd_millions"] > 0).all()


def test_concentration_cap_respected():
    """No commit should exceed (cap_pct * target_size) for its archetype."""
    inv, funds = _build_tiny_profile()
    ints = interaction_generator.generate_interactions(inv, funds, seed=42)
    # Small tolerance (1%) because rounding may push commits slightly over.
    merged = ints.merge(inv[["investor_id", "archetype_key"]], on="investor_id")
    merged = merged.merge(
        funds[["fund_id", "target_size_usd_millions"]], on="fund_id",
    )
    for arch_key, cap in interaction_generator._CONCENTRATION_CAP.items():
        sub = merged[merged["archetype_key"] == arch_key]
        if sub.empty:
            continue
        ratio = sub["commitment_usd_millions"] / sub["target_size_usd_millions"]
        assert ratio.max() <= cap + 0.01, f"{arch_key} exceeds concentration cap"


def test_disclosure_lag_in_range():
    inv, funds = _build_tiny_profile()
    ints = interaction_generator.generate_interactions(inv, funds, seed=42)
    assert (ints["disclosure_lag_months"] >= 1).all()
    assert (ints["disclosure_lag_months"] <= 60).all()


def test_current_status_in_vocabulary():
    inv, funds = _build_tiny_profile()
    ints = interaction_generator.generate_interactions(inv, funds, seed=42)
    assert set(ints["current_status"].unique()).issubset(
        {"Active", "Exited", "Written Off"}
    )


def test_zero_weight_archetype_raises():
    """An archetype with all-zero strategy preferences triggers the ValueError
    we added in B.3 (instead of silently falling back to uniform sampling)."""
    inv, funds = _build_tiny_profile()
    # Restrict funds to a single strategy that NO archetype weights
    funds_venture_only = funds[funds["strategy"] == "Venture"].copy()
    if funds_venture_only.empty:
        pytest.skip("no Venture funds in this seed")
    # Corporate archetype has Venture=0 in its weights
    inv_corp = inv[inv["archetype_key"] == "Corporate"].head(1).copy()
    with pytest.raises(ValueError, match="zero weight"):
        interaction_generator.generate_interactions(
            inv_corp, funds_venture_only, seed=42,
        )


def test_deterministic_given_seed():
    inv, funds = _build_tiny_profile(seed=42, n_funds=300)
    a = interaction_generator.generate_interactions(inv, funds, seed=42)
    b = interaction_generator.generate_interactions(inv, funds, seed=42)
    pd.testing.assert_frame_equal(a, b)
