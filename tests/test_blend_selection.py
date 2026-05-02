"""Blend-weight lock-in test (D16).

Asserts the ensemble-weight constants in `backend.scorers.ensemble` match
the weights selected via the 105-config sweep + paired-bootstrap analysis
recorded in `backend/models/public/blend_search_v2.json`. If a future
blend-search run picks a different config, this test fails loudly so
the deviation log + the code stay in lockstep.

Also asserts a no-catastrophic-regression invariant on the active blend:
`ensemble_blend_active.ndcg_at_10 >= tt_text_mean_ensemble.ndcg_at_10 - 0.02`
on the warm holdout. Catches the case where a mis-selected blend would
drag the already-best config (pure TT) down by mixing in weak learners.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


_BLEND_SEARCH_V2 = Path("backend/models/public/blend_search_v2.json")
_ABLATION = Path("backend/models/public/ablation.json")


def _load_selected_weights() -> tuple[str, dict[str, float]]:
    if not _BLEND_SEARCH_V2.exists():
        pytest.skip(
            "blend_search_v2.json not present — run "
            "`python -m backend.blend_search --profile public --sweep-grid full` first"
        )
    data = json.loads(_BLEND_SEARCH_V2.read_text())
    winner = data.get("winner")
    if not winner:
        pytest.skip("blend_search_v2.json has no winner (empty sweep?)")
    return winner["name"], winner["weights"]


def test_ensemble_constants_match_selected_blend():
    """_LGBM_WEIGHT / _TT_TEXT_WEIGHT / _HEURISTIC_WEIGHT in ensemble.py
    must match the winner of the last full blend sweep."""
    from backend.scorers.ensemble import (
        _HEURISTIC_WEIGHT, _LGBM_WEIGHT, _TT_TEXT_WEIGHT,
    )
    winner_name, weights = _load_selected_weights()

    # Normalize both sides so an unnormalized (0.7, 0.3, 0.0) winner
    # still matches normalized constants 0.7/0.3/0.0 after sum=1.
    w_total = weights["lgbm"] + weights["tt"] + weights["heuristic"]
    assert w_total > 0, f"winner {winner_name} has zero total weight"
    expected_lgbm = weights["lgbm"] / w_total
    expected_tt = weights["tt"] / w_total
    expected_heur = weights["heuristic"] / w_total

    const_total = _LGBM_WEIGHT + _TT_TEXT_WEIGHT + _HEURISTIC_WEIGHT
    assert const_total > 0, "all three ensemble weight constants are zero"
    actual_lgbm = _LGBM_WEIGHT / const_total
    actual_tt = _TT_TEXT_WEIGHT / const_total
    actual_heur = _HEURISTIC_WEIGHT / const_total

    tol = 1e-3
    assert abs(actual_lgbm - expected_lgbm) < tol, (
        f"_LGBM_WEIGHT normalized = {actual_lgbm:.4f}, blend winner "
        f"{winner_name!r} expects {expected_lgbm:.4f}"
    )
    assert abs(actual_tt - expected_tt) < tol, (
        f"_TT_TEXT_WEIGHT normalized = {actual_tt:.4f}, blend winner "
        f"{winner_name!r} expects {expected_tt:.4f}"
    )
    assert abs(actual_heur - expected_heur) < tol, (
        f"_HEURISTIC_WEIGHT normalized = {actual_heur:.4f}, blend winner "
        f"{winner_name!r} expects {expected_heur:.4f}"
    )


def test_blend_does_not_regress_from_pure_tt():
    """Active blend's warm NDCG@10 must be within 0.02 of pure-TT. If a
    selected blend drags the already-best config down by mixing in weak
    learners, fail loudly so the D16 selection can be revisited."""
    if not _ABLATION.exists():
        pytest.skip("ablation.json not present — run `python -m backend.ablation`")
    ab = json.loads(_ABLATION.read_text())
    rows = {r["name"]: r for r in ab.get("experiments", [])}
    tt = rows.get("tt_text_mean_ensemble")
    blend = rows.get("ensemble_blend_active")
    if tt is None or blend is None:
        pytest.skip(
            "ablation.json missing tt_text_mean_ensemble or ensemble_blend_active"
        )
    tt_ndcg = float(tt["ndcg_at_10"])
    blend_ndcg = float(blend["ndcg_at_10"])
    assert blend_ndcg >= tt_ndcg - 0.02, (
        f"ensemble_blend_active.ndcg_at_10={blend_ndcg:.4f} regresses more "
        f"than 0.02 from tt_text_mean_ensemble.ndcg_at_10={tt_ndcg:.4f} — "
        "the selected blend is actively worse than pure-TT. Rerun the sweep."
    )
