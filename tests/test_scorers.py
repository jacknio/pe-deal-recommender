"""Scorer protocol contract tests.

Every concrete Scorer implementation is checked against these.
Adding a new scorer? Append it to ALL_SCORERS_FACTORY below.
"""
from __future__ import annotations

import numpy as np
import pytest

from backend.scorers.base import Scorer, EnsembleMember


import pandas as pd
from backend.scorers.heuristic import HeuristicScorer


def _heuristic_factory():
    investors = pd.DataFrame({
        "investorId": [0],
        "type": [2],
        "region": [3],
        "risk": [0],
        "min_investment": [1.3],
        "max_investment": [40.1],
    })
    funds = pd.DataFrame({
        "dealId": [0, 1, 2, 3, 4],
        "sector": [0, 1, 2, 3, 4],
        "stage": [0, 1, 2, 3, 4],
        "region": [3, 1, 2, 3, 0],
        "deal_size": [10.0, 20.0, 30.0, 40.0, 50.0],
        "growth_rate": [0.1, 0.2, 0.3, 0.4, 0.5],
        "profitability": [0.05, 0.10, 0.15, 0.20, 0.25],
        "team_experience": [3.0, 5.0, 7.0, 9.0, 11.0],
    })
    return HeuristicScorer(investors=investors, funds=funds, profile="synthetic")


ALL_SCORERS_FACTORY = [_heuristic_factory]


def test_scorer_protocol_exists():
    assert hasattr(Scorer, "score_pairs")
    assert hasattr(Scorer, "explain_pairs")


def test_ensemble_member_dataclass():
    m = EnsembleMember(scorer_family="gbm", version="v1", weight=0.7)
    assert m.scorer_family == "gbm"
    assert m.weight == 0.7


@pytest.mark.parametrize("factory", ALL_SCORERS_FACTORY)
def test_scorer_score_pairs_shape(factory):
    """Every scorer returns shape-(N,) calibrated probabilities in [0, 1]."""
    s: Scorer = factory()
    out = s.score_pairs(lp_id=0, fund_ids=[0, 1, 2, 3, 4])
    assert isinstance(out, np.ndarray)
    assert out.shape == (5,)
    assert (out >= 0.0).all() and (out <= 1.0).all()


@pytest.mark.parametrize("factory", ALL_SCORERS_FACTORY)
def test_scorer_explain_pairs_shape(factory):
    """If explain_pairs is implemented, it returns one dict per fund with the 7 standard groups."""
    s: Scorer = factory()
    out = s.explain_pairs(lp_id=0, fund_ids=[0, 1, 2])
    if out is None:
        pytest.skip(f"{type(s).__name__} does not implement explain_pairs")
    assert len(out) == 3
    expected_keys = {"sector_match", "vintage_match", "size_fit", "gp_quality",
                     "lp_history_similarity", "geography_match", "other"}
    for d in out:
        assert expected_keys <= set(d.keys())
        for v in d.values():
            assert isinstance(v, (int, float))


def test_tt_mean_ensemble_score_pairs_with_uncertainty():
    import numpy as np
    from backend.scorers.ensemble import TwoTowerMeanEnsemble

    class _FakeTT:
        scorer_family = "tt_text"
        version = "fake"
        profile = "toy"
        def __init__(self, values):
            self._values = np.array(values, dtype=np.float64)
        def score_pairs(self, lp_id, fund_ids):
            return self._values[:len(fund_ids)]
        def explain_pairs(self, lp_id, fund_ids):
            return None

    m1 = _FakeTT([0.1, 0.5, 0.9])
    m2 = _FakeTT([0.2, 0.4, 0.8])
    m3 = _FakeTT([0.3, 0.6, 0.7])
    ens = TwoTowerMeanEnsemble(members=[m1, m2, m3], profile="toy", version="test")
    mean, std = ens.score_pairs_with_uncertainty(lp_id=0, fund_ids=[10, 11, 12])
    assert mean.shape == (3,)
    assert std.shape == (3,)
    np.testing.assert_allclose(mean, ens.score_pairs(0, [10, 11, 12]), atol=1e-6)
    assert (std >= 0).all()

    single = TwoTowerMeanEnsemble(members=[m1], profile="toy", version="test")
    s_mean, s_std = single.score_pairs_with_uncertainty(0, [10, 11, 12])
    assert (s_std == 0).all()


def test_ensemble_score_pairs_with_confidence_returns_info():
    from pathlib import Path
    from backend.profile_manager import ProfileManager
    from backend.scorers.ensemble import EnsembleScorer
    pm = ProfileManager(
        data_root=Path("backend/data"),
        models_root=Path("backend/models"),
    )
    _, rec = pm.current()
    if not isinstance(rec.scorer, EnsembleScorer):
        import pytest; pytest.skip("active profile has no ensemble scorer")
    lp_id = int(rec.investors["investor_id"].iloc[0])
    fund_ids = rec.funds["fund_id"].astype(int).tolist()[:3]
    scores, info = rec.scorer.score_pairs_with_confidence(lp_id, fund_ids)
    assert len(scores) == 3
    assert len(info) == 3
    for entry in info:
        assert "confidence" in entry
        assert "confidence_class" in entry
        assert "ensemble_std" in entry
        assert entry["confidence_class"] in ("high", "medium", "exploratory", "unknown")
