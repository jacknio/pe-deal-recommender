"""Unit tests for backend.data_pipeline.synth.archetypes."""
from __future__ import annotations

import random

import pytest

from backend.data_pipeline.synth import archetypes


def test_archetype_counts_sum_to_100():
    assert archetypes.expected_lp_count() == 100


def test_all_strategy_weights_sum_to_one():
    for key, arch in archetypes.ARCHETYPES.items():
        total = sum(arch.strategy_weights.values())
        assert abs(total - 1.0) < 1e-6, f"{key}: strategy_weights sum={total}"


def test_all_geo_weights_sum_to_one():
    for key, arch in archetypes.ARCHETYPES.items():
        total = sum(arch.geo_weights.values())
        assert abs(total - 1.0) < 1e-6, f"{key}: geo_weights sum={total}"


def test_region_weights_sum_to_one():
    for key, arch in archetypes.ARCHETYPES.items():
        total = sum(arch.region_weights.values())
        assert abs(total - 1.0) < 1e-6, f"{key}: region_weights sum={total}"


def test_sample_lp_row_returns_all_required_columns():
    rng = random.Random(42)
    arch = archetypes.ARCHETYPES["Pension_Mega"]
    row = archetypes.sample_lp_row("Pension_Mega", arch, rng)
    required = {
        "aum_usd_millions", "typical_bite_min", "typical_bite_max",
        "country", "region", "risk_profile", "type",
        "data_quality", "archetype_key", "lp_skill",
    }
    assert required.issubset(row.keys())


def test_sample_lp_row_bite_max_geq_min():
    rng = random.Random(42)
    for key, arch in archetypes.ARCHETYPES.items():
        for _ in range(5):
            row = archetypes.sample_lp_row(key, arch, rng)
            assert row["typical_bite_max"] >= row["typical_bite_min"]


def test_sample_lp_row_aum_in_range():
    rng = random.Random(42)
    for key, arch in archetypes.ARCHETYPES.items():
        for _ in range(20):
            row = archetypes.sample_lp_row(key, arch, rng)
            lo, hi = arch.aum_range
            assert lo <= row["aum_usd_millions"] <= hi, (
                f"{key}: aum {row['aum_usd_millions']} outside [{lo}, {hi}]"
            )


def test_sample_archetype_weighted_zero_weights_raises():
    rng = random.Random(42)
    with pytest.raises(ValueError):
        archetypes.sample_archetype_weighted(rng, {"a": 0, "b": 0})
