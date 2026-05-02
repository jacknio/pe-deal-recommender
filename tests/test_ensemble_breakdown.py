"""Tier-A perf refactor contract tests (D14).

Covers three invariants introduced by the perf refactor:

1. `score_pairs_breakdown(...)[0]` matches `score_pairs(...)` within
   `rtol=1e-6` — the breakdown path must not diverge numerically from
   the single-pass blended scorer.
2. `explain_pairs` key union is stable across zero-weight reconfigurations.
   If LGBM has `{gp_quality: 0.1}` under weight=0.5, its keys must still
   appear (as zeros) under weight=0.0 for the frontend contract to hold.
3. Concurrent `score_pairs_breakdown` calls from multiple threads return
   byte-identical results — scorers are shared post-load across requests.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from backend.scorers.ensemble import EnsembleScorer


class _FakeScorer:
    """Deterministic scorer for testing — no randomness, no GPU, no disk."""

    def __init__(
        self, family: str, values: list[float],
        explain_keys: list[str] | None = None,
    ):
        self.scorer_family = family
        self.version = "fake"
        self.profile = "toy"
        self._values = np.array(values, dtype=np.float64)
        self._explain_keys = explain_keys or []

    def score_pairs(self, lp_id, fund_ids):
        return self._values[: len(fund_ids)]

    def explain_pairs(self, lp_id, fund_ids):
        if not self._explain_keys:
            return None
        # Split the score evenly across the member's declared keys.
        per_key = 1.0 / max(len(self._explain_keys), 1)
        out = []
        for i in range(len(fund_ids)):
            out.append({
                k: float(self._values[i]) * per_key
                for k in self._explain_keys
            })
        return out

    def explain_group_keys(self):
        return list(self._explain_keys)


def _build_ensemble(weights: list[float]) -> EnsembleScorer:
    """Three fake members with distinct explain key sets + score patterns."""
    lgbm = _FakeScorer(
        "lgbm", [0.10, 0.55, 0.90, 0.25, 0.70],
        explain_keys=["gp_quality", "size_fit"],
    )
    tt = _FakeScorer(
        "tt_text", [0.20, 0.60, 0.80, 0.30, 0.65],
        explain_keys=["sector_match", "vintage_match", "other"],
    )
    heuristic = _FakeScorer(
        "heuristic_v1", [0.15, 0.50, 0.85, 0.35, 0.75],
        explain_keys=["geography_match", "lp_history_similarity"],
    )
    return EnsembleScorer(
        members=[(lgbm, weights[0]), (tt, weights[1]), (heuristic, weights[2])],
        profile="toy",
        version="test",
    )


# -------------------- (1) breakdown parity --------------------

@pytest.mark.parametrize("weights", [
    [0.0, 1.0, 0.0],   # D12 production config
    [0.7, 0.3, 0.0],   # D12 baseline (pre-blend-search)
    [0.33, 0.33, 0.34],  # uniform
    [0.0, 0.5, 0.5],   # partial zero-weight
])
def test_breakdown_parity_with_score_pairs(weights):
    """score_pairs_breakdown(...)[0] must equal score_pairs(...) within epsilon."""
    ens = _build_ensemble(weights)
    fund_ids = [10, 11, 12, 13, 14]
    blended_single = ens.score_pairs(lp_id=0, fund_ids=fund_ids)
    blended_breakdown, per_member = ens.score_pairs_breakdown(lp_id=0, fund_ids=fund_ids)
    np.testing.assert_allclose(blended_single, blended_breakdown, rtol=1e-6, atol=1e-9)

    # Breakdown members sum (weight * scores) must equal blended.
    recon = np.zeros(len(fund_ids), dtype=np.float64)
    for m in per_member:
        recon += float(m["weight"]) * np.asarray(m["scores"], dtype=np.float64)
    np.testing.assert_allclose(recon, blended_breakdown, rtol=1e-6, atol=1e-9)


def test_breakdown_shape_stable_across_weights():
    """Zero-weight members still appear as rows in the breakdown so the UI
    contract (one row per member) survives weight reconfigurations."""
    ens_full = _build_ensemble([0.33, 0.33, 0.34])
    ens_pure_tt = _build_ensemble([0.0, 1.0, 0.0])
    _, breakdown_full = ens_full.score_pairs_breakdown(0, [10, 11, 12])
    _, breakdown_pure = ens_pure_tt.score_pairs_breakdown(0, [10, 11, 12])
    assert [m["family"] for m in breakdown_full] == \
           [m["family"] for m in breakdown_pure]
    # Zero-weight members in pure_tt get weight=0 and zero-filled scores.
    for m in breakdown_pure:
        if m["family"] != "tt_text":
            assert m["weight"] == 0.0
            assert np.allclose(m["scores"], 0.0)


# -------------------- (2) explain key union invariance --------------------

def test_explain_key_union_stable_under_zero_weight():
    """The explain output key set must be invariant to zero-weight rotations.
    Frontend /api/explain-groups relies on a stable set of keys regardless
    of which members are currently active."""
    ens_all_active = _build_ensemble([0.33, 0.33, 0.34])
    ens_pure_tt = _build_ensemble([0.0, 1.0, 0.0])

    fund_ids = [10, 11, 12]
    exp_all = ens_all_active.explain_pairs(0, fund_ids)
    exp_pure = ens_pure_tt.explain_pairs(0, fund_ids)
    assert exp_all is not None
    assert exp_pure is not None

    keys_all = set(exp_all[0].keys())
    keys_pure = set(exp_pure[0].keys())
    assert keys_all == keys_pure, (
        f"explain key union drifted under zero-weight rotation: "
        f"all_active={keys_all} pure_tt={keys_pure}"
    )


def test_explain_zero_weight_members_contribute_zero():
    """Zero-weight members contribute 0.0 to each key (they're skipped for
    cost but their keys still appear with zero values)."""
    ens = _build_ensemble([0.0, 1.0, 0.0])
    exp = ens.explain_pairs(0, [10])
    assert exp is not None
    row = exp[0]
    # Keys from LGBM (gp_quality, size_fit) and heuristic (geography_match,
    # lp_history_similarity) must all appear, all at 0.0 (since those
    # members have weight=0 and their explain_group_keys() returned them).
    assert "gp_quality" in row and row["gp_quality"] == 0.0
    assert "size_fit" in row and row["size_fit"] == 0.0
    assert "geography_match" in row and row["geography_match"] == 0.0
    # TT's contributions should be > 0 (it's the only active member).
    assert row["sector_match"] > 0
    assert row["vintage_match"] > 0


# -------------------- (3) concurrency stress --------------------

def test_breakdown_deterministic_under_concurrency():
    """Shared EnsembleScorer across threads must produce identical output.
    The Tier-B precompute cache assumes scorers are effectively immutable
    post-load; this test locks that assumption down."""
    ens = _build_ensemble([0.0, 1.0, 0.0])
    fund_ids = [10, 11, 12, 13, 14]

    # Capture baseline serially.
    baseline_blended, baseline_members = ens.score_pairs_breakdown(0, fund_ids)

    n_threads = 8
    n_calls_per_thread = 50
    results_blended: list[np.ndarray] = []
    results_members: list[list[dict]] = []
    lock = threading.Lock()

    def _worker():
        for _ in range(n_calls_per_thread):
            blended, members = ens.score_pairs_breakdown(0, fund_ids)
            with lock:
                results_blended.append(blended)
                results_members.append(members)

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        futures = [pool.submit(_worker) for _ in range(n_threads)]
        for f in futures:
            f.result()

    assert len(results_blended) == n_threads * n_calls_per_thread
    for b in results_blended:
        np.testing.assert_array_equal(b, baseline_blended)
    for m_list in results_members:
        for m_ref, m_run in zip(baseline_members, m_list):
            assert m_ref["family"] == m_run["family"]
            assert m_ref["weight"] == m_run["weight"]
            np.testing.assert_array_equal(m_ref["scores"], m_run["scores"])


# -------------------- edge cases --------------------

def test_breakdown_empty_fund_ids():
    ens = _build_ensemble([0.0, 1.0, 0.0])
    blended, members = ens.score_pairs_breakdown(0, [])
    assert blended.shape == (0,)
    # Members still listed so downstream code can iterate safely.
    assert len(members) == 3
    assert all(m["weight"] == 0.0 for m in members)
    assert all(m["scores"].shape == (0,) for m in members)


def test_breakdown_all_zero_weights():
    """When every member has weight=0, blended is all zeros and every
    breakdown row has weight=0 + zero-filled scores."""
    ens = _build_ensemble([0.0, 0.0, 0.0])
    blended, members = ens.score_pairs_breakdown(0, [10, 11, 12])
    assert np.allclose(blended, 0.0)
    assert all(m["weight"] == 0.0 for m in members)
    assert all(np.allclose(m["scores"], 0.0) for m in members)


def test_ensemble_std_skips_zero_weight():
    """ensemble_std must reflect only scorers that contribute to the blend."""
    ens = _build_ensemble([0.0, 1.0, 0.0])
    std = ens.ensemble_std(0, [10, 11, 12])
    # Only 1 active member → std is zero (matches len(active_members) < 2 guard).
    assert np.allclose(std, 0.0)

    ens2 = _build_ensemble([0.0, 0.5, 0.5])
    std2 = ens2.ensemble_std(0, [10, 11, 12])
    # 2 active members with different values → non-zero std.
    assert (std2 > 0).all()
