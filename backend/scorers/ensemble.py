"""EnsembleScorer — calibrated linear blend of multiple Scorers.

Every member is expected to emit *calibrated* [0, 1] probabilities from
`score_pairs` (isotonic calibration inside each scorer). The ensemble is a
weighted mean of those probabilities; weights are normalized at score time
so callers don't have to manage them.

The common case on this repo is `{lgbm: 0.7, tt_text: 0.3}` per the
design spec §6.3. `EnsembleScorer.from_profile()` inspects
`backend/models/<profile>/` and builds an ensemble from whichever members
are actually present, so a profile that only has LGBM trained still gets
a working (degenerate) ensemble.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.scorers.base import Scorer


# Default ensemble weights — reweighted on 2026-04-23 (D20) after adding
# CalSTRS (AB 2833, 393 new PE commitments, 12→13 LPs) and retraining the
# 80-instance TT-text ensemble (10 seeds × 8 folds × 40 epochs) on the
# widened pool (10 warm evaluatable LPs, 3116 funds). Fresh blend_search
# --sweep-grid full picked lgbm77_tt23_h00 — raw (1.0, 0.3, 0.0),
# normalized (0.7692, 0.2308, 0.0) — warm NDCG@10 0.1905, cold 0.1327,
# hard 0.1687. LGBM regained dominance versus D18's TT-heavy blend
# because the D18 TT members were trained against the 12-LP / 2847-fund
# pool; retraining TT on the 13-LP / 3116-fund pool shifted the marginal
# value back to LGBM, whose lambdarank feature store trains near-instantly.
# Top-5 cluster-bootstrap pairwise CIs all cross zero (deltas 0.000-0.006)
# — point-estimate winner chosen per D16 protocol.
# Heuristic stays in the member list for fallback + explanation breakdown
# at weight 0 (consistent with D12 / D18 approach).
#
# Blend-version history:
#   D12 / D16 (10 LPs, broken LGBM):       (0,    1,    0)    pure_tt 0.141
#   D17 (10 LPs, fixed LGBM):              (0.5,  0.3,  0)    blend 0.194
#   D18 (12 LPs, +PSERS +Aware Super):     (0.1,  0.7,  0.1)  blend 0.128
#   D20 (13 LPs, +CalSTRS AB 2833):        (1.0,  0.3,  0)    blend 0.191
#   D23 (14 LPs, post-clean 2637 funds,
#        80-instance TT retrain):          (0.1, 0.85, 0.05)  blend 0.2025
#        warm ndcg@10 0.2025, cold 0.1034, 25.83× lift vs random.
#        Winner of fast-grid blend-search (tt85_lgbm10_h05) on the
#        post-clean public pool: TT regained dominance over LGBM after
#        the retrain because the cleaned signal + tighter fund_id
#        distribution made the bge-large embeddings more discriminative
#        than the tabular features alone.
_LGBM_WEIGHT = 0.10
_TT_TEXT_WEIGHT = 0.85
_HEURISTIC_WEIGHT = 0.05

# Bump this when you change any of the three weights above. Surfaced to
# the UI via recommender_v1.py's model_versions payload so a screenshot
# of a recommendation page stays traceable to a specific ablation config.
_BLEND_VERSION = "v1.5"


def _load_confidence_thresholds(profile: str) -> tuple[float, float, float]:
    """Return (std_reference, high_below_percentile, medium_below_percentile).

    Reads configs/confidence_thresholds.yaml for percentile thresholds, and
    backend/models/<profile>/ensemble_uncertainty_ref.json for the std_reference
    value. Returns sensible defaults if either file is missing.
    """
    import json
    from pathlib import Path
    try:
        import yaml
    except Exception:
        yaml = None
    cfg_path = Path("configs/confidence_thresholds.yaml")
    high_p, med_p, ref_p = 40.0, 75.0, 95.0
    if yaml is not None and cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        t = cfg.get("confidence_thresholds", {})
        high_p = float(t.get("high_below_percentile", 40))
        med_p = float(t.get("medium_below_percentile", 75))
        ref_p = float(t.get("std_reference_percentile", 95))

    ref_path = Path(f"backend/models/{profile}/ensemble_uncertainty_ref.json")
    if ref_path.exists():
        try:
            data = json.loads(ref_path.read_text())
            return float(data.get("std_reference", 0.1)), high_p, med_p
        except Exception:
            pass
    return 0.1, high_p, med_p  # sensible default for first-run


class EnsembleScorer:
    scorer_family: str = "ensemble"

    def __init__(
        self, members: list[tuple[Scorer, float]],
        profile: str, version: str = "v1.0",
    ):
        if not members:
            raise ValueError("EnsembleScorer requires at least one member")
        self.members = members
        self.profile = profile
        self.version = version

    @classmethod
    def from_profile(
        cls, profile: str, investors: pd.DataFrame, funds: pd.DataFrame,
        models_root: Path = Path("backend/models"),
        interactions: pd.DataFrame | None = None,
    ) -> "EnsembleScorer | None":
        """Build the ensemble for a profile from whichever scorer artifacts
        exist on disk. Members with a zero default weight (see D12) are
        *still* added so explain_pairs / model_versions surface them, but
        only if at least one non-zero-weight member exists. Returns None
        when no non-zero-weight member is available (caller should fall
        back to HeuristicV1Scorer on its own).
        """
        scorer_candidates: list[tuple[Scorer, float]] = []

        # LightGBM (single instance per profile today).
        lgbm_path = models_root / profile / "lgbm.txt"
        if lgbm_path.exists():
            from backend.scorers.lgbm import LgbmScorer
            lgbm = LgbmScorer.from_profile(profile, investors, funds, models_root=models_root)
            scorer_candidates.append((lgbm, _LGBM_WEIGHT))

        # TwoTower-text (ensemble of seed×fold instances under tt_text/).
        tt_text_scorer = _load_tt_text_ensemble(profile, investors, funds, models_root)
        if tt_text_scorer is not None:
            scorer_candidates.append((tt_text_scorer, _TT_TEXT_WEIGHT))

        # Heuristic v1 (always available — rule-based, no model file).
        from backend.scorers.heuristic_v1 import HeuristicV1Scorer
        heuristic = HeuristicV1Scorer(
            investors=investors, funds=funds, profile=profile,
            interactions=interactions,
        )
        scorer_candidates.append((heuristic, _HEURISTIC_WEIGHT))

        if not any(w > 0 for _, w in scorer_candidates):
            # Default weights assign zero to every member actually loaded — the
            # ensemble can't produce a meaningful score. Signal the caller to
            # fall back (e.g. to a pure heuristic recommender) by returning None.
            return None

        return cls(
            members=scorer_candidates, profile=profile,
            version=_BLEND_VERSION,
        )

    def score_pairs(self, lp_id: int, fund_ids: list[int]) -> np.ndarray:
        if not fund_ids:
            return np.zeros(0, dtype=np.float32)
        raw_weights = np.array([w for _, w in self.members], dtype=np.float64)
        total = raw_weights.sum()
        if total <= 0:
            return np.zeros(len(fund_ids), dtype=np.float32)
        weights = raw_weights / total
        # Zero-weight members are retained in .members for explain/versioning
        # per D12 but their forward passes would be multiplied by zero —
        # skip them to save compute without changing the math.
        acc = np.zeros(len(fund_ids), dtype=np.float64)
        for (s, _), w in zip(self.members, weights):
            if w <= 0:
                continue
            acc += w * np.asarray(s.score_pairs(lp_id, fund_ids), dtype=np.float64)
        return acc.astype(np.float32)

    def score_pairs_breakdown(
        self, lp_id: int, fund_ids: list[int],
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Return (blended_scores, per_member_list) in a single scoring pass.

        per_member_list = [{"family": str, "weight": normalized_float,
                            "scores": np.ndarray (len=len(fund_ids))}, ...]
        Zero-weight members are included with weight=0.0 and zero-filled
        scores so the breakdown shape is stable across weight reconfigs
        (the UI reliably emits one row per member, matching .members order).

        This is a perf refactor of the pattern in `recommender_v1.py`, which
        previously called `score_pairs` once to get the blended total and
        then re-invoked each member's `score_pairs` to build the breakdown —
        a duplicate forward-pass cost. Callers use hasattr() to stay
        compatible with scorers that don't implement this (HeuristicV1Scorer,
        single-member fallbacks).
        """
        n = len(fund_ids)
        zeros = np.zeros(n, dtype=np.float64)

        def _empty_member(s: Scorer) -> dict[str, Any]:
            return {"family": s.scorer_family, "weight": 0.0, "scores": zeros.copy()}

        if n == 0:
            return np.zeros(0, dtype=np.float32), [_empty_member(s) for s, _ in self.members]

        raw_weights = np.array([w for _, w in self.members], dtype=np.float64)
        total = raw_weights.sum()
        if total <= 0:
            return np.zeros(n, dtype=np.float32), [_empty_member(s) for s, _ in self.members]

        weights = raw_weights / total
        per_member: list[dict[str, Any]] = []
        acc = np.zeros(n, dtype=np.float64)
        for (s, _), w in zip(self.members, weights):
            if w <= 0:
                per_member.append(_empty_member(s))
                continue
            raw_scores = np.asarray(s.score_pairs(lp_id, fund_ids), dtype=np.float64)
            acc += w * raw_scores
            per_member.append({
                "family": s.scorer_family,
                "weight": float(w),
                "scores": raw_scores,
            })
        return acc.astype(np.float32), per_member

    def explain_pairs(self, lp_id: int, fund_ids: list[int]) -> list[dict[str, float]] | None:
        """Weighted-average per-group explanations across members.

        Zero-weight members are skipped for cost (no ablation forward passes)
        but their group keys are still represented in the output via the
        key-union step — the frontend `/api/explain-groups` contract depends
        on stable keys across weight reconfigurations.
        """
        if not fund_ids:
            return []
        raw_weights = np.array([w for _, w in self.members], dtype=np.float64)
        total_w = float(raw_weights.sum()) or 1.0
        # Collect key union up-front across ALL members (including zero-
        # weight) so the output dict shape is stable. Zero-weight members
        # contribute keys via an optional `explain_group_keys()` helper if
        # defined; otherwise their keys are absorbed when they overlap with
        # a non-zero member (the normal case — families share the standard
        # 7-group taxonomy in `configs/explain_groups.yaml`).
        keys: set[str] = set()
        per_member: list[tuple[list[dict[str, float]], float] | None] = []
        for (s, w) in self.members:
            if float(w) <= 0:
                if hasattr(s, "explain_group_keys"):
                    keys.update(s.explain_group_keys())
                per_member.append(None)
                continue
            e = s.explain_pairs(lp_id, fund_ids)
            if e is None:
                per_member.append(None)
                continue
            for row in e:
                keys.update(row.keys())
            per_member.append((e, float(w)))
        if not any(entry is not None for entry in per_member):
            return None
        out: list[dict[str, float]] = []
        for i in range(len(fund_ids)):
            agg = {k: 0.0 for k in keys}
            for entry in per_member:
                if entry is None:
                    continue
                explanations, w = entry
                if i < len(explanations):
                    for k, v in explanations[i].items():
                        agg[k] += float(v) * (w / total_w)
            out.append(agg)
        return out

    def ensemble_std(self, lp_id: int, fund_ids: list[int]) -> np.ndarray:
        """Per-fund std across members — surfaces as a confidence signal.

        Skips zero-weight members so the std reflects only the scorers that
        actually contribute to the blended output (D12).
        """
        if not fund_ids:
            return np.zeros(0, dtype=np.float32)
        active_members = [s for s, w in self.members if float(w) > 0]
        if len(active_members) < 2:
            return np.zeros(len(fund_ids), dtype=np.float32)
        scores = np.stack([
            np.asarray(s.score_pairs(lp_id, fund_ids), dtype=np.float64)
            for s in active_members
        ])
        return scores.std(axis=0).astype(np.float32)

    def score_pairs_with_confidence(
        self, lp_id: int, fund_ids: list[int],
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Return (blended_scores, per_fund_confidence_info).

        per_fund_confidence_info = [{"confidence": float | None,
                                     "confidence_class": "high|medium|exploratory|unknown",
                                     "ensemble_std": float}, ...]
        Uses a TT-text member's score_pairs_with_uncertainty when available.
        Returns 'unknown' confidence when no TT member exists.

        NOTE: This is a public API retained for external callers and tests
        (`tests/test_scorers.py::test_ensemble_score_pairs_with_confidence_returns_info`).
        The production `/api/recommend` hot path uses `_tt_std_for_pairs` +
        `_classify_confidence_topk` in `backend/recommender_v1.py` instead,
        which hardcodes 40/75 percentile buckets on the top-K slice. The
        two paths are intentionally distinct: this one is config-driven
        via `configs/confidence_thresholds.yaml`, the production one is
        UX-driven (always differentiates on small top-K sets).
        """
        scores = self.score_pairs(lp_id, fund_ids)
        info: list[dict[str, Any]] = []

        tt_member = None
        for s, _ in self.members:
            if hasattr(s, "score_pairs_with_uncertainty"):
                tt_member = s
                break

        if tt_member is None or not fund_ids:
            for _ in fund_ids:
                info.append({
                    "confidence": None,
                    "confidence_class": "unknown",
                    "ensemble_std": 0.0,
                })
            return scores, info

        _, tt_std = tt_member.score_pairs_with_uncertainty(lp_id, fund_ids)
        std_ref, high_p, med_p = _load_confidence_thresholds(self.profile)
        std_array = np.asarray(tt_std, dtype=np.float64)

        # Batch-relative bucketing: with very small training sets, the TT
        # ensemble's std is almost always above the absolute std_reference
        # from training, which would force every prediction into the
        # "exploratory" bucket and make the badge useless. Bucket relative
        # to the observed std distribution in THIS batch: lowest-40% -> high,
        # 40-75% -> medium, 75-100% -> exploratory. Fall back to absolute
        # thresholds only when the batch has fewer than 3 items (not enough
        # to form a distribution).
        use_batch_percentiles = len(fund_ids) >= 3 and std_array.std() > 1e-9
        if use_batch_percentiles:
            p_high = float(np.percentile(std_array, high_p))
            p_med = float(np.percentile(std_array, med_p))
        else:
            p_high = std_ref * (high_p / 95.0) if std_ref > 0 else 0.0
            p_med = std_ref * (med_p / 95.0) if std_ref > 0 else 0.0

        for i in range(len(fund_ids)):
            s = float(tt_std[i])
            if std_ref > 0:
                raw = 1.0 - min(max(s / std_ref, 0.0), 1.0)
            else:
                raw = 1.0
            if s <= p_high:
                cls = "high"
            elif s <= p_med:
                cls = "medium"
            else:
                cls = "exploratory"
            info.append({
                "confidence": round(float(raw), 3),
                "confidence_class": cls,
                "ensemble_std": round(float(s), 4),
            })
        return scores, info


class TwoTowerMeanEnsemble:
    """Averages multiple TwoTowerTextScorer instances (seed × fold) into
    one virtual Scorer whose score is the mean of the members'. Mirrors
    the design's 30-instance target without burdening EnsembleScorer with
    knowledge of the TT internals.
    """

    scorer_family: str = "tt_text"

    def __init__(self, members: list[Any], profile: str, version: str):
        if not members:
            raise ValueError("TwoTowerMeanEnsemble requires at least one member")
        self.members = members
        self.profile = profile
        self.version = version

    def score_pairs(self, lp_id: int, fund_ids: list[int]) -> np.ndarray:
        if not fund_ids:
            return np.zeros(0, dtype=np.float32)
        stacked = np.stack([
            np.asarray(m.score_pairs(lp_id, fund_ids), dtype=np.float64)
            for m in self.members
        ])
        return stacked.mean(axis=0).astype(np.float32)

    def score_pairs_with_uncertainty(
        self, lp_id: int, fund_ids: list[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, std) across members. Shape: (len(fund_ids),) each."""
        if not fund_ids:
            empty = np.zeros(0, dtype=np.float32)
            return empty, empty
        stacked = np.stack([
            np.asarray(m.score_pairs(lp_id, fund_ids), dtype=np.float64)
            for m in self.members
        ])
        mean = stacked.mean(axis=0).astype(np.float32)
        std = (stacked.std(axis=0).astype(np.float32) if len(self.members) > 1
               else np.zeros(len(fund_ids), dtype=np.float32))
        return mean, std

    def explain_pairs(self, lp_id: int, fund_ids: list[int]) -> list[dict[str, float]] | None:
        # Delegate to a representative member — ablation is deterministic per
        # member and averaging explanations across dozens of members is noisy
        # + expensive. First member is as good as any.
        #
        # VISIBILITY NOTE: Tier B caching (D14) amplifies this — the cached
        # explanation comes from ONE of 30 members. If a more robust attribution
        # is needed, resample across K members here (costs K× the ablation
        # budget — ~9 forward passes × K × fund_count). Tracked as follow-up;
        # not fixed now because Tier A already cuts ablation count 200× by
        # restricting to top-K, making per-request explain cheap enough that
        # member sampling is viable later without Tier B cache churn.
        return self.members[0].explain_pairs(lp_id, fund_ids)


def _load_tt_text_ensemble(
    profile: str, investors: pd.DataFrame, funds: pd.DataFrame,
    models_root: Path,
) -> Any:
    """Return a TwoTowerMeanEnsemble over every tt_text/seed*_fold*/ that
    has an artifact.pt + isotonic.pkl + card.json. Returns None if the
    directory is missing or empty."""
    tt_root = models_root / profile / "tt_text"
    if not tt_root.exists():
        return None
    from backend.scorers.two_tower_text import (
        TwoTowerTextScorer, describe_fund, describe_lp, encode_texts,
        text_embedding_dim,
    )
    # Build shared struct + text lookups for the scorer members.
    # Import the helpers from the trainer to avoid re-implementing them.
    from backend.train.train_tt import _build_struct_lookups, _build_text_lookups

    lp_struct, fund_struct = _build_struct_lookups(investors, funds)
    cache_path = tt_root / "text_emb.pkl"
    lp_text, fund_text = _build_text_lookups(profile, investors, funds, cache_path)
    lookups = {
        "lp_struct": lp_struct, "fund_struct": fund_struct,
        "lp_text": lp_text, "fund_text": fund_text,
        "struct_dim": next(iter(lp_struct.values())).shape[0] if lp_struct else 0,
    }

    members: list[Any] = []
    # Honor the `current` pointer when present — lets us rotate ensembles
    # without loading stale members.
    current_file = tt_root / "current"
    if current_file.exists():
        names = [line.strip() for line in current_file.read_text().splitlines() if line.strip()]
        candidate_dirs = [tt_root / n for n in names]
    else:
        candidate_dirs = sorted(
            d for d in tt_root.iterdir() if d.is_dir() and d.name.startswith("seed")
        )
    for d in candidate_dirs:
        if not (d / "artifact.pt").exists():
            continue
        try:
            members.append(TwoTowerTextScorer.load(d, lookups))
        except Exception as exc:
            print(f"[ensemble] failed to load {d}: {exc}", flush=True)
    if not members:
        return None
    version = f"tt_mean_ensemble_n{len(members)}"
    return TwoTowerMeanEnsemble(members=members, profile=profile, version=version)
