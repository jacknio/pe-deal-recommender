"""Unit tests for backend.data_pipeline.synth.outcome_model."""
from __future__ import annotations

import random

import pytest

from backend.data_pipeline.synth import outcome_model as om


def test_strategy_mix_sums_to_one():
    assert abs(sum(om.STRATEGY_MIX.values()) - 1.0) < 1e-6


def test_status_distribution_old_vintage_mostly_exited():
    rng = random.Random(42)
    counts = {"Active": 0, "Exited": 0, "Written Off": 0}
    for _ in range(1000):
        counts[om.sample_status(vintage_year=2000, today_year=2026, rng=rng)] += 1
    # Age = 26 years -> status dist from STATUS_BY_AGE final branch
    assert counts["Exited"] > counts["Active"]


def test_status_recent_vintage_all_active():
    rng = random.Random(42)
    for _ in range(100):
        s = om.sample_status(vintage_year=2024, today_year=2026, rng=rng)
        assert s == "Active"


def test_hold_years_in_range():
    rng = random.Random(42)
    for status in ("Active", "Exited", "Written Off"):
        for _ in range(200):
            h = om.sample_hold_years(status, rng)
            assert 3.0 <= h <= 13.0


def test_irr_always_in_clamp_range():
    rng = random.Random(42)
    for _ in range(1000):
        out = om.sample_interaction_outcome(
            strategy="Buyout", vintage_year=2015, vintage_half="H1",
            gp_pctile=0.75, lp_skill=0.01, today_year=2026, rng=rng,
        )
        if out["realized_irr"] is not None:
            assert -0.5 <= out["realized_irr"] <= 3.0


def test_multiple_always_in_clamp_range():
    rng = random.Random(42)
    for _ in range(1000):
        out = om.sample_interaction_outcome(
            strategy="Buyout", vintage_year=2015, vintage_half="H1",
            gp_pctile=0.75, lp_skill=0.01, today_year=2026, rng=rng,
        )
        if out["realized_multiple"] is not None:
            assert 0.0 <= out["realized_multiple"] <= 15.0


def test_j_curve_active_young_skews_negative_mean_irr():
    """Active funds with age < 4 should produce mostly-negative IRR (j-curve)."""
    rng = random.Random(42)
    irrs: list[float] = []
    for _ in range(500):
        out = om.sample_interaction_outcome(
            strategy="Buyout", vintage_year=2024, vintage_half="H1",
            gp_pctile=0.5, lp_skill=0.0, today_year=2026, rng=rng,
        )
        if out["status"] == "Active" and out["realized_irr"] is not None:
            irrs.append(out["realized_irr"])
    # Given the -0.05 mean override, the sample mean should be negative.
    assert len(irrs) > 10
    assert sum(irrs) / len(irrs) < 0.0


def test_deterministic_given_seed():
    rng1 = random.Random(42)
    rng2 = random.Random(42)
    out1 = [
        om.sample_interaction_outcome(
            "Buyout", 2015, "H1", 0.5, 0.0, 2026, rng1
        ) for _ in range(20)
    ]
    out2 = [
        om.sample_interaction_outcome(
            "Buyout", 2015, "H1", 0.5, 0.0, 2026, rng2
        ) for _ in range(20)
    ]
    assert out1 == out2


def test_phi_from_percentile_extremes():
    assert om.phi_from_percentile(0.0) == pytest.approx(-0.1)
    assert om.phi_from_percentile(0.5) == pytest.approx(0.0)
    assert om.phi_from_percentile(1.0) == pytest.approx(0.1)


def test_sample_strategy_mix_rebalanced():
    """Rebalanced synthetic mix: Buyout ~50%, not 91%."""
    rng = random.Random(42)
    draws = [om.sample_strategy(rng) for _ in range(5000)]
    buyout_frac = draws.count("Buyout") / len(draws)
    assert 0.45 <= buyout_frac <= 0.55
