"""Profile Contract v1 recommender — serves the `/api/recommend` shape the
web UI expects, backed by an LgbmScorer when a trained model exists and by
a simple Profile-v1 heuristic otherwise.

This is a peer of backend.inference.Recommender (legacy schema). The two
diverge on column names (`investorId`/`dealId` vs `investor_id`/`fund_id`,
`deal_size` vs `target_size_usd_millions`, etc.), so keeping them separate
is clearer than patching the legacy one.
"""
from __future__ import annotations

import hashlib
import json as _json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.profile_manager import ProfileInfo


_log = logging.getLogger(__name__)

# Pair budget cap. Above this many (LP, fund) pairs, eager precompute is
# skipped and `/api/recommend` falls back to the Tier A uncached path.
# Sized for the current 12-LP x 2847-fund public profile (34K pairs)
# with headroom (see D14, D19).
_SCORE_CACHE_BUDGET_PAIRS = 100_000

# Maximum top-K per LP for which explanations are precomputed.
# LP-mode requests with k <= this value get fully cached responses;
# larger k falls through to Tier A for the tail items.
_PRECOMPUTE_TOP_K = 100


def _nullable_float(v: Any) -> float | None:
    try:
        if v is None or pd.isna(v):
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _reasons_for_lp(
    fund_row: pd.Series, lp_row: pd.Series, lp_history: pd.DataFrame,
) -> list[str]:
    """Observational statements only. No predictive language ('will',
    'likely', 'should', 'predict', 'expect to'). Up to 5 reasons,
    ordered most-informative-first."""
    lp_name = str(lp_row.get("name") or f"LP #{lp_row.get('investor_id', '')}")
    reasons: list[str] = []

    fund_gp = str(fund_row.get("gp_firm_name") or "").strip()
    if fund_gp and not lp_history.empty and "gp_firm_name" in lp_history.columns:
        past_gps = set(str(g).strip() for g in lp_history["gp_firm_name"].dropna())
        if fund_gp in past_gps:
            reasons.append(f"{lp_name} has previously committed to {fund_gp}")

    bmin = _nullable_float(lp_row.get("typical_bite_min"))
    bmax = _nullable_float(lp_row.get("typical_bite_max"))
    size = _nullable_float(fund_row.get("target_size_usd_millions"))
    if bmin is not None and bmax is not None and size is not None and size > 0:
        if bmin <= size <= bmax:
            reasons.append(
                f"{lp_name}'s bite range ${bmin:,.0f}-${bmax:,.0f}M contains "
                f"this fund's target ${size:,.0f}M"
            )
        elif size > bmax * 3:
            reasons.append(
                f"Fund target ${size:,.0f}M is 3x greater than "
                f"{lp_name}'s max bite of ${bmax:,.0f}M"
            )

    fund_vintage = fund_row.get("vintage_year")
    if (
        fund_vintage is not None and not pd.isna(fund_vintage)
        and not lp_history.empty and "vintage_year" in lp_history.columns
    ):
        try:
            fv = int(fund_vintage)
            close = lp_history[lp_history["vintage_year"].between(fv - 2, fv + 2)]
            if not close.empty:
                reasons.append(
                    f"{lp_name} has {len(close)} prior commitments in "
                    f"{fv}+/-2 vintage window"
                )
        except (TypeError, ValueError):
            pass

    lp_region = str(lp_row.get("region") or "").strip()
    fund_geo = str(fund_row.get("geography") or "").strip()
    if lp_region and fund_geo:
        if (
            fund_geo.lower() == lp_region.lower()
            or ("us" in fund_geo.lower() and "america" in lp_region.lower())
        ):
            reasons.append(
                f"{lp_name}'s region {lp_region} aligns with fund geography {fund_geo}"
            )

    data_quality = str(lp_row.get("data_quality") or "").strip()
    n_prior = int(len(lp_history)) if lp_history is not None else 0
    if data_quality:
        reasons.append(
            f"{lp_name}'s mandate: {data_quality}-tier disclosure; "
            f"{n_prior} prior commitments recorded"
        )

    return reasons[:5]


def _classify_confidence_topk(
    stds: list[float] | np.ndarray,
) -> list[dict[str, Any]]:
    """Bucket a list of ensemble stds into high/medium/exploratory using
    percentile-based bucketing within the batch. Lowest-40% -> high,
    40-75% -> medium, top-25% -> exploratory. Used on the TOP-K selected
    recommendations so the badges always differentiate, even when the
    underlying training set makes absolute stds uniformly high.
    """
    arr = np.asarray(stds, dtype=np.float64)
    n = arr.size
    info: list[dict[str, Any]] = []
    if n == 0:
        return info
    # With <3 items or a degenerate distribution, fall back to "medium" for
    # all — not enough signal to rank.
    if n < 3 or float(arr.std()) < 1e-9:
        for s in arr:
            info.append({
                "confidence": round(float(1.0 - min(max(s, 0.0), 1.0)), 3),
                "confidence_class": "medium",
                "ensemble_std": round(float(s), 4),
            })
        return info
    p_high = float(np.percentile(arr, 40))
    p_med = float(np.percentile(arr, 75))
    arr_max = float(arr.max()) if float(arr.max()) > 0 else 1.0
    for s in arr:
        s_f = float(s)
        raw = 1.0 - min(max(s_f / arr_max, 0.0), 1.0)
        if s_f <= p_high:
            cls = "high"
        elif s_f <= p_med:
            cls = "medium"
        else:
            cls = "exploratory"
        info.append({
            "confidence": round(float(raw), 3),
            "confidence_class": cls,
            "ensemble_std": round(s_f, 4),
        })
    return info


def _tt_std_for_pairs(scorer, lp_id: int, fund_ids: list[int]) -> list[float] | None:
    """Return per-fund TT-ensemble std for (lp_id, fund_ids), or None
    if the scorer has no TT ensemble member."""
    if not hasattr(scorer, "members"):
        return None
    for m, _ in scorer.members:
        if hasattr(m, "score_pairs_with_uncertainty"):
            _, std = m.score_pairs_with_uncertainty(lp_id, fund_ids)
            return [float(x) for x in std]
    return None


def _weight_hash_from_scorer(scorer: Any) -> str:
    """Derive a stable 12-char hash of the active scorer's weight config.

    Used as a cache sub-key so a future A/B experiment that swaps weights
    doesn't silently reuse stale cached scores. For a non-ensemble scorer,
    the family alone is the signature.
    """
    if hasattr(scorer, "members") and isinstance(scorer.members, list):
        weight_sig = [(str(s.scorer_family), float(w)) for s, w in scorer.members]
    else:
        weight_sig = [(str(getattr(scorer, "scorer_family", "unknown")), 1.0)]
    payload = _json.dumps(weight_sig, sort_keys=True).encode()
    return hashlib.sha1(payload).hexdigest()[:12]


@dataclass
class ScoreCacheEntry:
    """Precomputed per-LP scoring artefacts, keyed by (lp_id, weight_hash).

    Fields are aligned to the fund-pool row order at profile-load time; the
    fund_id_to_idx map lets `recommend()` translate user-supplied exclude
    fund_ids into positional mask indices without rebuilding the DataFrame.
    """
    fund_ids: np.ndarray              # int64, shape (n_funds,)
    fund_id_to_idx: dict[int, int]
    blended: np.ndarray               # float32, shape (n_funds,)
    per_member: list[dict[str, Any]] | None  # score_pairs_breakdown output
    tt_std: np.ndarray | None         # float32 shape (n_funds,) or None


@dataclass
class FullPrecomputeCache:
    """Complete precomputed response payloads for all (LP, fund) pairs.

    Built once at profile load (D19). Every ``/api/recommend`` and
    ``/api/recommend-lps-for-fund`` call reads from this -- no per-request
    scoring, explanation, reason generation, or response assembly.

    LP-mode responses are precomputed for top-``_PRECOMPUTE_TOP_K`` funds per
    LP (ranked by blended score). GP-mode responses cover all 12 LPs per fund
    (since n_lps << top-K cap). Confidence is **not** fully bucketed here
    because the client-requested ``k`` varies; raw ``ensemble_std`` values are
    stored so ``_classify_confidence_topk`` can rebucket at query time (~0.1ms).
    """
    lp_ids: list[int]
    fund_ids: list[int]

    # Pre-assembled LP-mode response lists, ranked by score descending.
    # lp_mode_responses[lp_id] = [dict, ...] length <= _PRECOMPUTE_TOP_K
    lp_mode_responses: dict[int, list[dict[str, Any]]]

    # Pre-assembled GP-mode response lists, ranked by score descending.
    # gp_mode_responses[fund_id] = [dict, ...] length <= n_lps
    gp_mode_responses: dict[int, list[dict[str, Any]]]

    # Per-LP count of total funds scored (for the `retrieved` return value).
    lp_total_scored: dict[int, int]

    populated_at: str
    build_time_seconds: float
    weight_config_hash: str


@dataclass
class ContractV1Recommender:
    profile: str
    investors: pd.DataFrame
    funds: pd.DataFrame
    scorer: Any              # Scorer protocol
    model_versions: dict[str, str]
    interactions: pd.DataFrame | None = None
    # Tier B score-cache (legacy, still used as fallback when full precompute
    # is disabled). Outer key = lp_id; inner key = weight_config_hash.
    _score_cache: dict[int, dict[str, ScoreCacheEntry]] = field(default_factory=dict)
    _weight_config_hash: str = ""
    _cache_populated_at: str | None = None
    _cache_disabled_reason: str | None = None
    # D19: Full precompute cache — precomputed response payloads for LP + GP mode.
    _full_cache: FullPrecomputeCache | None = None

    @classmethod
    def load(cls, info: ProfileInfo, models_root: Path) -> "ContractV1Recommender":
        investors = pd.read_csv(info.data_dir / "investors.csv")
        funds = pd.read_csv(info.data_dir / "funds.csv")
        interactions_path = info.data_dir / "interactions.csv"
        interactions = (
            pd.read_csv(interactions_path) if interactions_path.exists() else None
        )

        # Prefer the full ensemble when any trained scorer exists — it wraps
        # whichever members are available and falls back to a single-member
        # degenerate ensemble (e.g. just LGBM) when TT-text hasn't trained yet.
        from backend.scorers.ensemble import EnsembleScorer
        ensemble = EnsembleScorer.from_profile(
            info.name, investors, funds, models_root=models_root,
            interactions=interactions,
        )
        if ensemble is not None:
            versions = {
                "primary": f"ensemble_blend_active-{ensemble.version}",
                "profile": info.name,
                "members": [s.scorer_family for s, w in ensemble.members if w > 0],
                "members_with_weights": [
                    {"family": s.scorer_family, "weight": round(float(w), 3)}
                    for s, w in ensemble.members
                ],
            }
            scorer = ensemble
        else:
            from backend.scorers.heuristic_v1 import HeuristicV1Scorer
            scorer = HeuristicV1Scorer(
                investors=investors, funds=funds, profile=info.name,
                interactions=interactions,
            )
            versions = {"primary": f"heuristic-{scorer.version}", "profile": info.name}
        instance = cls(
            profile=info.name,
            investors=investors,
            funds=funds,
            scorer=scorer,
            model_versions=versions,
            interactions=interactions,
        )
        instance._build_full_cache()
        return instance

    def _load_interactions(self) -> pd.DataFrame | None:
        return self.interactions

    def _build_score_cache(self) -> None:
        """Populate `self._score_cache` eagerly for every known LP.

        Runs at profile-load time (outside `ProfileManager._lock` since
        `_build_contract_v1_recommender` is invoked before the lock is
        taken) so `/api/recommend` becomes a dict lookup + argsort + top-K.
        Each LP is wrapped in try/except — one LP's failure logs a warning
        and leaves that LP out of the cache; it falls through to the
        uncached path at request time. The cache is a no-op when disabled
        via `PE_DISABLE_SCORE_CACHE=1` or when the budget cap would be
        exceeded.
        """
        if os.environ.get("PE_DISABLE_SCORE_CACHE") == "1":
            self._cache_disabled_reason = "env PE_DISABLE_SCORE_CACHE=1"
            _log.info("score cache disabled via env")
            return

        lp_ids = self.investors["investor_id"].astype(int).tolist()
        fund_ids = self.funds["fund_id"].astype(int).tolist()
        pair_budget = len(lp_ids) * len(fund_ids)
        if pair_budget > _SCORE_CACHE_BUDGET_PAIRS:
            self._cache_disabled_reason = (
                f"pair budget {pair_budget} > cap {_SCORE_CACHE_BUDGET_PAIRS} "
                "(scale past eager precompute — use lazy path)"
            )
            _log.info(
                "score cache skipped for profile=%s: %s",
                self.profile, self._cache_disabled_reason,
            )
            return

        self._weight_config_hash = _weight_hash_from_scorer(self.scorer)
        fund_ids_arr = np.array(fund_ids, dtype=np.int64)
        fund_id_to_idx = {int(fid): i for i, fid in enumerate(fund_ids)}

        n_ok = 0
        n_failed = 0
        for lp_id in lp_ids:
            try:
                entry = self._build_cache_entry_for_lp(
                    int(lp_id), fund_ids, fund_ids_arr, fund_id_to_idx,
                )
            except Exception as exc:
                _log.warning(
                    "score cache entry failed for profile=%s lp_id=%s: %s",
                    self.profile, lp_id, exc,
                )
                n_failed += 1
                continue
            self._score_cache.setdefault(int(lp_id), {})[self._weight_config_hash] = entry
            n_ok += 1

        self._cache_populated_at = pd.Timestamp.now(tz="UTC").isoformat()
        _log.info(
            "score cache built for profile=%s: n_lps_ok=%d n_lps_failed=%d "
            "n_funds=%d weight_hash=%s",
            self.profile, n_ok, n_failed, len(fund_ids), self._weight_config_hash,
        )

    def _build_cache_entry_for_lp(
        self, lp_id: int, fund_ids: list[int],
        fund_ids_arr: np.ndarray, fund_id_to_idx: dict[int, int],
    ) -> ScoreCacheEntry:
        """Compute blended + per-member + tt_std for one LP over the full fund pool."""
        per_member: list[dict[str, Any]] | None
        if hasattr(self.scorer, "score_pairs_breakdown"):
            blended, per_member = self.scorer.score_pairs_breakdown(lp_id, fund_ids)
        else:
            blended = self.scorer.score_pairs(lp_id, fund_ids)
            per_member = None

        tt_std_list = _tt_std_for_pairs(self.scorer, lp_id, fund_ids)
        tt_std_arr = (
            np.asarray(tt_std_list, dtype=np.float32)
            if tt_std_list is not None else None
        )
        return ScoreCacheEntry(
            fund_ids=fund_ids_arr,
            fund_id_to_idx=fund_id_to_idx,
            blended=np.asarray(blended, dtype=np.float32),
            per_member=per_member,
            tt_std=tt_std_arr,
        )

    def _build_full_cache(self) -> None:
        """Build the D19 full precompute cache.

        Precomputes all response payloads at startup for both LP and GP mode.
        Falls back to building the legacy Tier B score-only cache when the
        full precompute is disabled via ``PE_DISABLE_SCORE_CACHE=1`` or when
        the pair budget exceeds ``_SCORE_CACHE_BUDGET_PAIRS``.
        """
        if os.environ.get("PE_DISABLE_SCORE_CACHE") == "1":
            self._cache_disabled_reason = "env PE_DISABLE_SCORE_CACHE=1"
            _log.info("full precompute cache disabled via env")
            return

        lp_ids = self.investors["investor_id"].astype(int).tolist()
        fund_ids = self.funds["fund_id"].astype(int).tolist()
        pair_budget = len(lp_ids) * len(fund_ids)
        if pair_budget > _SCORE_CACHE_BUDGET_PAIRS:
            self._cache_disabled_reason = (
                f"pair budget {pair_budget} > cap {_SCORE_CACHE_BUDGET_PAIRS} "
                "(scale past eager precompute -- use lazy path)"
            )
            _log.info(
                "full precompute skipped for profile=%s: %s",
                self.profile, self._cache_disabled_reason,
            )
            # Fall back to Tier B score-only cache.
            self._build_score_cache()
            return

        t0 = time.perf_counter()
        self._weight_config_hash = _weight_hash_from_scorer(self.scorer)

        # ---- Step 1: Score matrix + breakdown + tt_std for all LPs ------
        _log.info(
            "full precompute: scoring %d LPs x %d funds (%d pairs) ...",
            len(lp_ids), len(fund_ids), pair_budget,
        )
        # Per-LP score data: {lp_id: ScoreCacheEntry}
        score_data: dict[int, ScoreCacheEntry] = {}
        fund_ids_arr = np.array(fund_ids, dtype=np.int64)
        fund_id_to_idx = {int(fid): i for i, fid in enumerate(fund_ids)}
        for lp_id in lp_ids:
            try:
                entry = self._build_cache_entry_for_lp(
                    int(lp_id), fund_ids, fund_ids_arr, fund_id_to_idx,
                )
                score_data[int(lp_id)] = entry
            except Exception as exc:
                _log.warning(
                    "full precompute: scoring failed for lp=%s: %s",
                    lp_id, exc,
                )

        t_score = time.perf_counter()
        _log.info(
            "full precompute: scoring done in %.1fs for %d LPs",
            t_score - t0, len(score_data),
        )

        # ---- Step 2: Compute explanations for ALL 34K pairs once --------
        # These are reused for both LP and GP mode.
        # explanations[(lp_id, fund_id)] = {group: float, ...}
        all_explanations: dict[tuple[int, int], dict[str, float]] = {}
        for lp_id in lp_ids:
            if lp_id not in score_data:
                continue
            entry = score_data[lp_id]
            order = np.argsort(-entry.blended)
            # LP mode: explain top-_PRECOMPUTE_TOP_K
            top_k_count = min(_PRECOMPUTE_TOP_K, len(fund_ids))
            top_fund_ids = [int(fund_ids[int(i)]) for i in order[:top_k_count]]
            try:
                exps = self.scorer.explain_pairs(int(lp_id), top_fund_ids)
            except Exception as exc:
                _log.warning(
                    "full precompute: explain_pairs failed for lp=%s: %s",
                    lp_id, exc,
                )
                exps = None
            if exps:
                for rank, fid in enumerate(top_fund_ids):
                    if rank < len(exps):
                        all_explanations[(int(lp_id), fid)] = exps[rank]

        t_explain = time.perf_counter()
        _log.info(
            "full precompute: explanations done in %.1fs (%d pairs)",
            t_explain - t_score, len(all_explanations),
        )

        # ---- Step 3: Build LP-mode response payloads --------------------
        lp_mode_responses: dict[int, list[dict[str, Any]]] = {}
        lp_total_scored: dict[int, int] = {}
        interactions = self._load_interactions()
        for lp_id in lp_ids:
            if lp_id not in score_data:
                continue
            entry = score_data[lp_id]
            lp_row = self.investors[
                self.investors["investor_id"] == int(lp_id)
            ].iloc[0]
            lp_total_scored[lp_id] = len(fund_ids)

            # Prepare LP context for reasons (same as in recommend())
            lp_context = self._build_lp_context(lp_row, int(lp_id), interactions)

            order = np.argsort(-entry.blended)
            top_k_count = min(_PRECOMPUTE_TOP_K, len(fund_ids))
            top_indices = order[:top_k_count]

            results: list[dict[str, Any]] = []
            for rank_pos, idx in enumerate(top_indices):
                idx_int = int(idx)
                fid = int(fund_ids[idx_int])
                fund_row = self.funds[self.funds["fund_id"] == fid].iloc[0]
                exp_row = all_explanations.get(
                    (int(lp_id), fid),
                    self._default_explanation(float(entry.blended[idx_int])),
                )
                breakdown = self._build_breakdown(entry.per_member, idx_int)
                tt_std_val = (
                    float(entry.tt_std[idx_int])
                    if entry.tt_std is not None else 0.0
                )
                reasons = lp_context["reasons_fn"](fund_row)
                results.append(self._assemble_lp_mode_entry(
                    fund_row, float(entry.blended[idx_int]),
                    exp_row, breakdown, reasons, tt_std_val,
                ))
            lp_mode_responses[int(lp_id)] = results

        t_lp = time.perf_counter()
        _log.info(
            "full precompute: LP-mode payloads done in %.1fs (%d LPs)",
            t_lp - t_explain, len(lp_mode_responses),
        )

        # ---- Step 4: Build GP-mode response payloads --------------------
        gp_mode_responses: dict[int, list[dict[str, Any]]] = {}

        # Precompute per-LP contexts for GP mode (reused across funds).
        lp_contexts: dict[int, dict[str, Any]] = {}
        for lp_id in lp_ids:
            lp_row = self.investors[
                self.investors["investor_id"] == int(lp_id)
            ].iloc[0]
            lp_contexts[int(lp_id)] = {
                "lp_row": lp_row,
                "lp_history": self._build_lp_history(int(lp_id), interactions),
            }

        for fund_idx, fid in enumerate(fund_ids):
            fund_row = self.funds[self.funds["fund_id"] == int(fid)].iloc[0]
            scored_lps: list[tuple[int, float, int]] = []  # (lp_id, score, lp_list_idx)
            for lp_list_idx, lp_id in enumerate(lp_ids):
                if lp_id not in score_data:
                    continue
                entry = score_data[lp_id]
                score = float(entry.blended[fund_idx])
                scored_lps.append((int(lp_id), score, lp_list_idx))
            scored_lps.sort(key=lambda x: -x[1])

            results = []
            for lp_id, score, _ in scored_lps:
                entry = score_data[lp_id]
                ctx = lp_contexts[lp_id]
                exp_row = all_explanations.get(
                    (lp_id, int(fid)),
                    self._default_explanation(score),
                )
                # Build per-member breakdown for this specific (lp, fund) pair.
                breakdown = self._build_breakdown(entry.per_member, fund_idx)
                tt_std_val = (
                    float(entry.tt_std[fund_idx])
                    if entry.tt_std is not None else 0.0
                )
                reasons = _reasons_for_lp(
                    fund_row, ctx["lp_row"], ctx["lp_history"],
                )
                results.append(self._assemble_gp_mode_entry(
                    ctx["lp_row"], score, exp_row,
                    breakdown, reasons, tt_std_val,
                ))
            gp_mode_responses[int(fid)] = results

        t_gp = time.perf_counter()
        _log.info(
            "full precompute: GP-mode payloads done in %.1fs (%d funds)",
            t_gp - t_lp, len(gp_mode_responses),
        )

        build_time = time.perf_counter() - t0
        self._full_cache = FullPrecomputeCache(
            lp_ids=lp_ids,
            fund_ids=fund_ids,
            lp_mode_responses=lp_mode_responses,
            gp_mode_responses=gp_mode_responses,
            lp_total_scored=lp_total_scored,
            populated_at=pd.Timestamp.now(tz="UTC").isoformat(),
            build_time_seconds=round(build_time, 2),
            weight_config_hash=self._weight_config_hash,
        )
        self._cache_populated_at = self._full_cache.populated_at
        _log.info(
            "full precompute cache built for profile=%s: "
            "%d LP responses, %d GP responses, %.1fs total",
            self.profile,
            len(lp_mode_responses),
            len(gp_mode_responses),
            build_time,
        )

    # ---- Helper methods for response assembly (used by _build_full_cache) ----

    def _build_lp_context(
        self, lp_row: pd.Series, lp_id: int,
        interactions: pd.DataFrame | None,
    ) -> dict[str, Any]:
        """Build the LP context dict used for reason generation in LP mode."""
        lp_region = str(lp_row.get("region") or "").strip()
        lp_bite_min = lp_row.get("typical_bite_min")
        lp_bite_max = lp_row.get("typical_bite_max")
        lp_name = str(lp_row.get("name") or f"LP #{lp_id}")
        lp_past_gps: set[str] = set()
        lp_past_vintages: list[int] = []
        if interactions is not None and "investor_id" in interactions.columns:
            lp_ix = interactions[interactions["investor_id"] == int(lp_id)]
            if not lp_ix.empty:
                gp_lookup = self.funds.set_index("fund_id")["gp_firm_name"].to_dict()
                vintage_lookup = self.funds.set_index("fund_id")["vintage_year"].to_dict()
                for fid in lp_ix["fund_id"].tolist():
                    gp = gp_lookup.get(int(fid))
                    if gp:
                        lp_past_gps.add(str(gp))
                    vy = vintage_lookup.get(int(fid))
                    if vy is not None and not pd.isna(vy):
                        lp_past_vintages.append(int(vy))

        def _reasons_for(row: pd.Series) -> list[str]:
            reasons: list[str] = []
            gp = str(row.get("gp_firm_name") or "").strip()
            if gp and gp in lp_past_gps:
                reasons.append(f"{lp_name} has previously committed to {gp}")
            size = row.get("target_size_usd_millions")
            if size is not None and not pd.isna(size) and float(size) > 0:
                try:
                    size_f = float(size)
                    bmin = float(lp_bite_min) if lp_bite_min is not None and not pd.isna(lp_bite_min) else None
                    bmax = float(lp_bite_max) if lp_bite_max is not None and not pd.isna(lp_bite_max) else None
                    if bmin is not None and bmax is not None and bmin <= size_f <= bmax:
                        reasons.append(f"Fund target ${size_f:,.0f}M sits inside LP bite range ${bmin:,.0f}–${bmax:,.0f}M")
                    elif bmax is not None and size_f > bmax * 3:
                        reasons.append(f"Fund target ${size_f:,.0f}M is >3× LP max bite of ${bmax:,.0f}M")
                except (TypeError, ValueError):
                    pass
            fund_geo = str(row.get("geography") or "").strip()
            if fund_geo and lp_region:
                if fund_geo.lower() == lp_region.lower() or ("us" in fund_geo.lower() and "america" in lp_region.lower()):
                    reasons.append(f"Fund geography {fund_geo} aligns with LP region {lp_region}")
            vy = row.get("vintage_year")
            if vy is not None and not pd.isna(vy):
                try:
                    vy_int = int(vy)
                    if lp_past_vintages:
                        close = [v for v in lp_past_vintages if abs(v - vy_int) <= 2]
                        if close:
                            reasons.append(f"LP has {len(close)} prior commitments in {vy_int}±2 vintage window")
                    reasons.append(f"Vintage {vy_int}")
                except (TypeError, ValueError):
                    pass
            strategy = str(row.get("strategy") or "").strip()
            if strategy:
                reasons.append(f"{strategy} strategy")
            sector = str(row.get("sector") or "").strip()
            if sector and sector.lower() not in ("diversified", ""):
                reasons.append(f"Sector focus: {sector}")
            seq = row.get("fund_sequence_number")
            if seq is not None and not pd.isna(seq):
                try:
                    seq_int = int(seq)
                    if seq_int >= 4:
                        reasons.append(f"Fund #{seq_int} in GP family — established track record")
                    elif seq_int == 1:
                        reasons.append("GP's debut fund in this family")
                except (TypeError, ValueError):
                    pass
            return reasons[:5]

        return {"reasons_fn": _reasons_for}

    def _build_lp_history(
        self, lp_id: int, interactions: pd.DataFrame | None,
    ) -> pd.DataFrame:
        """Return LP interaction history merged with fund metadata (for GP mode reasons)."""
        if interactions is None or "investor_id" not in interactions.columns:
            return pd.DataFrame()
        lp_history = interactions[interactions["investor_id"] == lp_id]
        if not lp_history.empty:
            lp_history = lp_history.merge(
                self.funds[["fund_id", "gp_firm_name", "vintage_year"]],
                on="fund_id", how="left",
            )
        return lp_history

    @staticmethod
    def _default_explanation(score: float) -> dict[str, float]:
        return {
            "sector_match": 0.0, "vintage_match": 0.0, "size_fit": 0.0,
            "gp_quality": 0.0, "lp_history_similarity": 0.0,
            "geography_match": 0.0, "other": score,
        }

    @staticmethod
    def _build_breakdown(
        per_member: list[dict[str, Any]] | None, idx: int,
    ) -> list[dict[str, Any]] | None:
        if per_member is None:
            return None
        return [
            {
                "family": m["family"],
                "weight": round(float(m["weight"]), 3),
                "raw_score": round(float(m["scores"][idx]), 3),
                "weighted": round(float(m["scores"][idx]) * float(m["weight"]), 3),
            }
            for m in per_member
        ]

    @staticmethod
    def _assemble_lp_mode_entry(
        fund_row: pd.Series, score: float,
        exp_row: dict[str, float],
        breakdown: list[dict[str, Any]] | None,
        reasons: list[str],
        tt_std_val: float,
    ) -> dict[str, Any]:
        """Assemble a single LP-mode response dict."""
        vintage = fund_row.get("vintage_year")
        return {
            "kind": "fund",
            "deal_id": int(fund_row["fund_id"]),
            "name": str(fund_row.get("name", f"Fund #{int(fund_row['fund_id'])}")),
            "gp_name": str(fund_row.get("gp_firm_name", "")),
            "sector": str(fund_row.get("sector", "")),
            "stage": str(fund_row.get("strategy", "")),
            "region": str(fund_row.get("geography", "")),
            "deal_size": round(float(fund_row.get("target_size_usd_millions") or 0.0), 1),
            "fund": {
                "vintage_year": int(vintage) if pd.notna(vintage) else None,
                "vintage_half": str(fund_row.get("vintage_half") or ""),
                "target_size_usd_millions": round(float(fund_row.get("target_size_usd_millions") or 0.0), 1),
                "target_size_estimated": bool(
                    fund_row.get("target_size_estimated") if "target_size_estimated" in fund_row else False
                ),
                "strategy": str(fund_row.get("strategy") or ""),
                "sector": str(fund_row.get("sector") or ""),
                "geography": str(fund_row.get("geography") or ""),
                "strategy_source": str(fund_row.get("strategy_source") or "default"),
                "sector_source": str(fund_row.get("sector_source") or "default"),
                "geography_source": str(fund_row.get("geography_source") or "default"),
                "gp_firm_name": str(fund_row.get("gp_firm_name") or ""),
                "gp_track_record_irr_percentile": (
                    round(float(fund_row["gp_track_record_irr_percentile"]), 3)
                    if "gp_track_record_irr_percentile" in fund_row
                    and pd.notna(fund_row["gp_track_record_irr_percentile"])
                    and abs(float(fund_row["gp_track_record_irr_percentile"]) - 0.5) > 1e-6
                    else None
                ),
                "fund_sequence_number": (
                    int(fund_row["fund_sequence_number"])
                    if "fund_sequence_number" in fund_row
                    and pd.notna(fund_row["fund_sequence_number"])
                    else None
                ),
            },
            "revenue_multiple": 0.0,
            "growth_rate": 0.0,
            "market_size": 0.0,
            "team_experience": 0.0,
            "score": round(score, 3),
            "feature_contributions": {
                k_: round(float(v), 3) for k_, v in exp_row.items()
            },
            "reasons": reasons,
            "score_breakdown": breakdown,
            # Confidence is stored as raw std; rebucketed at query time.
            "confidence": None,
            "confidence_class": "unknown",
            "ensemble_std": round(tt_std_val, 4),
        }

    @staticmethod
    def _assemble_gp_mode_entry(
        lp_row: pd.Series, score: float,
        exp_row: dict[str, float],
        breakdown: list[dict[str, Any]] | None,
        reasons: list[str],
        tt_std_val: float,
    ) -> dict[str, Any]:
        """Assemble a single GP-mode response dict."""
        lp_id = int(lp_row.get("investor_id", 0))
        return {
            "kind": "lp",
            "investor_id": lp_id,
            "name": str(lp_row.get("name") or f"LP #{lp_id}"),
            "score": round(score, 3),
            "feature_contributions": {
                k_: round(float(v), 3) for k_, v in exp_row.items()
            },
            "reasons": reasons,
            "score_breakdown": breakdown,
            # Confidence is stored as raw std; rebucketed at query time.
            "confidence": None,
            "confidence_class": "unknown",
            "ensemble_std": round(tt_std_val, 4),
            "inference_direction": "gp_view_inferential",
            "investor": {
                "region": str(lp_row.get("region") or ""),
                "type": str(lp_row.get("type") or ""),
                "risk_profile": str(lp_row.get("risk_profile") or ""),
                "aum_usd_millions": _nullable_float(lp_row.get("aum_usd_millions")),
                "typical_bite_min": _nullable_float(lp_row.get("typical_bite_min")),
                "typical_bite_max": _nullable_float(lp_row.get("typical_bite_max")),
                "data_quality": str(lp_row.get("data_quality") or ""),
            },
        }

    @staticmethod
    def _rebucket_confidence(top_k: list[dict[str, Any]]) -> None:
        """Rebucket confidence classes on a top-K slice in-place.

        The full precompute cache stores raw ``ensemble_std`` but not
        confidence classes (which are relative to the top-K set and thus
        depend on the client-requested ``k`` and any excludes). This method
        re-applies ``_classify_confidence_topk`` on the sliced stds.
        """
        stds = [float(entry.get("ensemble_std", 0.0)) for entry in top_k]
        has_tt = any(s > 0.0 for s in stds)
        if not has_tt:
            for entry in top_k:
                entry["confidence"] = None
                entry["confidence_class"] = "unknown"
            return
        conf_list = _classify_confidence_topk(stds)
        for entry, conf in zip(top_k, conf_list):
            entry["confidence"] = conf["confidence"]
            entry["confidence_class"] = conf["confidence_class"]
            # ensemble_std is already correct from the cache

    def cache_status(self) -> dict[str, Any]:
        """Diagnostic snapshot for ``/api/cache-status``."""
        if self._full_cache is not None:
            fc = self._full_cache
            # Rough memory estimate: count the response dicts.
            # ~2KB per LP-mode entry, ~1.5KB per GP-mode entry.
            n_lp_entries = sum(len(v) for v in fc.lp_mode_responses.values())
            n_gp_entries = sum(len(v) for v in fc.gp_mode_responses.values())
            size_bytes_est = n_lp_entries * 2048 + n_gp_entries * 1536
            return {
                "profile": self.profile,
                "cache_type": "full_precompute",
                "populated_at": fc.populated_at,
                "disabled_reason": None,
                "n_lps": len(fc.lp_ids),
                "n_funds": len(fc.fund_ids),
                "n_lp_responses": len(fc.lp_mode_responses),
                "n_gp_responses": len(fc.gp_mode_responses),
                "weight_config_hash": fc.weight_config_hash,
                "build_time_seconds": fc.build_time_seconds,
                "size_bytes_est": int(size_bytes_est),
            }

        # Fallback: legacy Tier B cache status.
        n_lps = len(self._score_cache)
        n_funds = 0
        if self._score_cache:
            first = next(iter(self._score_cache.values()))
            if first:
                entry = next(iter(first.values()))
                n_funds = int(entry.fund_ids.shape[0])
        size_bytes = 0
        for by_hash in self._score_cache.values():
            for entry in by_hash.values():
                size_bytes += entry.blended.nbytes
                if entry.tt_std is not None:
                    size_bytes += entry.tt_std.nbytes
                if entry.per_member is not None:
                    for m in entry.per_member:
                        sc = m.get("scores")
                        if isinstance(sc, np.ndarray):
                            size_bytes += sc.nbytes
        return {
            "profile": self.profile,
            "cache_type": "score_only",
            "populated_at": self._cache_populated_at,
            "disabled_reason": self._cache_disabled_reason,
            "n_lps": n_lps,
            "n_funds": n_funds,
            "weight_config_hash": self._weight_config_hash,
            "size_bytes_est": int(size_bytes),
        }

    def recommend(
        self, investor_id: int, k: int, retrieval_k: int, exclude: set[int],
    ) -> tuple[list[dict[str, Any]], int]:
        if investor_id not in set(self.investors["investor_id"].astype(int)):
            return [], 0

        # ---- D19 Full precompute fast path ----------------------------
        if self._full_cache is not None and int(investor_id) in self._full_cache.lp_mode_responses:
            ranked = self._full_cache.lp_mode_responses[int(investor_id)]
            if exclude:
                exclude_int = {int(e) for e in exclude}
                ranked = [r for r in ranked if r["deal_id"] not in exclude_int]
            retrieval_n = max(k, retrieval_k)
            retrieved = min(retrieval_n, len(ranked))
            top_k = [dict(r) for r in ranked[:k]]  # shallow copy so rebucket doesn't mutate cache
            # Rebucket confidence on the actual top-K slice.
            self._rebucket_confidence(top_k)
            return top_k, retrieved

        # ---- Tier A uncached fallback ---------------------------------
        candidates = self.funds[~self.funds["fund_id"].isin(exclude)]
        if candidates.empty:
            return [], 0

        lp_row = self.investors[self.investors["investor_id"] == int(investor_id)].iloc[0]

        fund_ids = candidates["fund_id"].astype(int).tolist()

        # Tier B: score cache fast path (legacy, used when full precompute
        # is disabled or budget exceeded).
        per_member_scores: list[dict[str, Any]] | None = None
        cached_tt_std: np.ndarray | None = None
        entry = self._score_cache.get(int(investor_id), {}).get(
            self._weight_config_hash
        )
        if entry is not None:
            if exclude:
                exclude_arr = np.array(sorted(int(e) for e in exclude), dtype=np.int64)
                keep_mask = ~np.isin(entry.fund_ids, exclude_arr)
            else:
                keep_mask = np.ones(len(entry.fund_ids), dtype=bool)
            scores = np.asarray(entry.blended[keep_mask], dtype=np.float32)
            if entry.per_member is not None:
                per_member_scores = [
                    {
                        "family": m["family"],
                        "weight": float(m["weight"]),
                        "scores": np.asarray(m["scores"][keep_mask], dtype=np.float64),
                    }
                    for m in entry.per_member
                ]
            if entry.tt_std is not None:
                cached_tt_std = np.asarray(entry.tt_std[keep_mask], dtype=np.float32)
        elif hasattr(self.scorer, "score_pairs_breakdown"):
            scores, per_member_scores = self.scorer.score_pairs_breakdown(
                int(investor_id), fund_ids,
            )
        else:
            scores = self.scorer.score_pairs(int(investor_id), fund_ids)

        order = np.argsort(-scores)
        retrieval_n = max(k, retrieval_k)
        ranked_idx = order[:retrieval_n]
        retrieved = len(ranked_idx)
        top_idx = ranked_idx[:k]

        topk_fund_ids = [int(fund_ids[int(i)]) for i in top_idx]
        topk_explanations = self.scorer.explain_pairs(
            int(investor_id), topk_fund_ids,
        ) or [
            {"sector_match": 0.0, "vintage_match": 0.0, "size_fit": 0.0,
             "gp_quality": 0.0, "lp_history_similarity": 0.0,
             "geography_match": 0.0, "other": float(scores[int(idx)])}
            for idx in top_idx
        ]

        topk_stds: list[float] | None
        if cached_tt_std is not None:
            topk_stds = [float(cached_tt_std[int(i)]) for i in top_idx]
        else:
            topk_stds = _tt_std_for_pairs(self.scorer, int(investor_id), topk_fund_ids)
        if topk_stds is None:
            topk_conf = [
                {"confidence": None, "confidence_class": "unknown", "ensemble_std": 0.0}
                for _ in topk_fund_ids
            ]
        else:
            topk_conf = _classify_confidence_topk(topk_stds)
        idx_to_conf: dict[int, dict[str, Any]] = {
            int(idx): topk_conf[pos] if pos < len(topk_conf) else
                     {"confidence": None, "confidence_class": "unknown", "ensemble_std": 0.0}
            for pos, idx in enumerate(top_idx)
        }

        lp_region = str(lp_row.get("region") or "").strip()
        lp_bite_min = lp_row.get("typical_bite_min")
        lp_bite_max = lp_row.get("typical_bite_max")
        lp_name = str(lp_row.get("name") or f"LP #{investor_id}")
        lp_past_gps: set[str] = set()
        lp_past_vintages: list[int] = []
        interactions = self._load_interactions()
        if interactions is not None and "investor_id" in interactions.columns:
            lp_ix = interactions[interactions["investor_id"] == int(investor_id)]
            if not lp_ix.empty:
                gp_lookup = self.funds.set_index("fund_id")["gp_firm_name"].to_dict()
                vintage_lookup = self.funds.set_index("fund_id")["vintage_year"].to_dict()
                for fid in lp_ix["fund_id"].tolist():
                    gp = gp_lookup.get(int(fid))
                    if gp:
                        lp_past_gps.add(str(gp))
                    vy = vintage_lookup.get(int(fid))
                    if vy is not None and not pd.isna(vy):
                        lp_past_vintages.append(int(vy))

        def _reasons_for(row: pd.Series) -> list[str]:
            reasons: list[str] = []
            gp = str(row.get("gp_firm_name") or "").strip()
            if gp and gp in lp_past_gps:
                reasons.append(f"{lp_name} has previously committed to {gp}")
            size = row.get("target_size_usd_millions")
            if size is not None and not pd.isna(size) and float(size) > 0:
                try:
                    size_f = float(size)
                    bmin = float(lp_bite_min) if lp_bite_min is not None and not pd.isna(lp_bite_min) else None
                    bmax = float(lp_bite_max) if lp_bite_max is not None and not pd.isna(lp_bite_max) else None
                    if bmin is not None and bmax is not None and bmin <= size_f <= bmax:
                        reasons.append(f"Fund target ${size_f:,.0f}M sits inside LP bite range ${bmin:,.0f}–${bmax:,.0f}M")
                    elif bmax is not None and size_f > bmax * 3:
                        reasons.append(f"Fund target ${size_f:,.0f}M is >3× LP max bite of ${bmax:,.0f}M")
                except (TypeError, ValueError):
                    pass
            fund_geo = str(row.get("geography") or "").strip()
            if fund_geo and lp_region:
                if fund_geo.lower() == lp_region.lower() or ("us" in fund_geo.lower() and "america" in lp_region.lower()):
                    reasons.append(f"Fund geography {fund_geo} aligns with LP region {lp_region}")
            vy = row.get("vintage_year")
            if vy is not None and not pd.isna(vy):
                try:
                    vy_int = int(vy)
                    if lp_past_vintages:
                        close = [v for v in lp_past_vintages if abs(v - vy_int) <= 2]
                        if close:
                            reasons.append(f"LP has {len(close)} prior commitments in {vy_int}±2 vintage window")
                    reasons.append(f"Vintage {vy_int}")
                except (TypeError, ValueError):
                    pass
            strategy = str(row.get("strategy") or "").strip()
            if strategy:
                reasons.append(f"{strategy} strategy")
            sector = str(row.get("sector") or "").strip()
            if sector and sector.lower() not in ("diversified", ""):
                reasons.append(f"Sector focus: {sector}")
            seq = row.get("fund_sequence_number")
            if seq is not None and not pd.isna(seq):
                try:
                    seq_int = int(seq)
                    if seq_int >= 4:
                        reasons.append(f"Fund #{seq_int} in GP family — established track record")
                    elif seq_int == 1:
                        reasons.append("GP's debut fund in this family")
                except (TypeError, ValueError):
                    pass
            return reasons[:5]

        out: list[dict[str, Any]] = []
        for rank_pos, idx in enumerate(top_idx):
            row = candidates.iloc[int(idx)]
            vintage = row.get("vintage_year")
            breakdown = None
            if per_member_scores is not None:
                breakdown = [
                    {
                        "family": m["family"],
                        "weight": round(float(m["weight"]), 3),
                        "raw_score": round(float(m["scores"][int(idx)]), 3),
                        "weighted": round(float(m["scores"][int(idx)]) * float(m["weight"]), 3),
                    }
                    for m in per_member_scores
                ]
            exp_row = (
                topk_explanations[rank_pos]
                if rank_pos < len(topk_explanations) else {}
            )
            out.append({
                "kind": "fund",
                "deal_id": int(row["fund_id"]),
                "name": str(row.get("name", f"Fund #{int(row['fund_id'])}")),
                "gp_name": str(row.get("gp_firm_name", "")),
                "sector": str(row.get("sector", "")),
                "stage": str(row.get("strategy", "")),
                "region": str(row.get("geography", "")),
                "deal_size": round(float(row.get("target_size_usd_millions") or 0.0), 1),
                "fund": {
                    "vintage_year": int(vintage) if pd.notna(vintage) else None,
                    "vintage_half": str(row.get("vintage_half") or ""),
                    "target_size_usd_millions": round(float(row.get("target_size_usd_millions") or 0.0), 1),
                    "target_size_estimated": bool(
                        row.get("target_size_estimated") if "target_size_estimated" in row else False
                    ),
                    "strategy": str(row.get("strategy") or ""),
                    "sector": str(row.get("sector") or ""),
                    "geography": str(row.get("geography") or ""),
                    "strategy_source": str(row.get("strategy_source") or "default"),
                    "sector_source": str(row.get("sector_source") or "default"),
                    "geography_source": str(row.get("geography_source") or "default"),
                    "gp_firm_name": str(row.get("gp_firm_name") or ""),
                    "gp_track_record_irr_percentile": (
                        round(float(row["gp_track_record_irr_percentile"]), 3)
                        if "gp_track_record_irr_percentile" in row
                        and pd.notna(row["gp_track_record_irr_percentile"])
                        and abs(float(row["gp_track_record_irr_percentile"]) - 0.5) > 1e-6
                        else None
                    ),
                    "fund_sequence_number": (
                        int(row["fund_sequence_number"])
                        if "fund_sequence_number" in row
                        and pd.notna(row["fund_sequence_number"])
                        else None
                    ),
                },
                "revenue_multiple": 0.0,
                "growth_rate": 0.0,
                "market_size": 0.0,
                "team_experience": 0.0,
                "score": round(float(scores[idx]), 3),
                "feature_contributions": {
                    k_: round(float(v), 3) for k_, v in exp_row.items()
                },
                "reasons": _reasons_for(row),
                "score_breakdown": breakdown,
                "confidence": idx_to_conf[int(idx)]["confidence"],
                "confidence_class": idx_to_conf[int(idx)]["confidence_class"],
                "ensemble_std": idx_to_conf[int(idx)]["ensemble_std"],
            })
        return out, retrieved

    def recommend_lps_for_fund(
        self, fund_id: int, k: int, retrieval_k: int, exclude: set[int],
    ) -> tuple[list[dict[str, Any]], int]:
        if fund_id not in set(self.funds["fund_id"].astype(int)):
            return [], 0

        # ---- D19 Full precompute fast path ----------------------------
        if self._full_cache is not None and int(fund_id) in self._full_cache.gp_mode_responses:
            ranked = self._full_cache.gp_mode_responses[int(fund_id)]
            if exclude:
                exclude_int = {int(e) for e in exclude}
                ranked = [r for r in ranked if r["investor_id"] not in exclude_int]
            retrieval_n = max(k, retrieval_k)
            retrieved = min(retrieval_n, len(ranked))
            top_k = [dict(r) for r in ranked[:k]]  # shallow copy
            self._rebucket_confidence(top_k)
            return top_k, retrieved

        # ---- Tier A uncached fallback ---------------------------------
        fund_row = self.funds[self.funds["fund_id"] == int(fund_id)].iloc[0]

        candidates = self.investors[~self.investors["investor_id"].isin(exclude)]
        if candidates.empty:
            return [], 0
        lp_ids = candidates["investor_id"].astype(int).tolist()

        scores = np.array([
            float(self.scorer.score_pairs(int(lp_id), [int(fund_id)])[0])
            for lp_id in lp_ids
        ])

        per_member_scores: list[dict[str, Any]] | None = None
        if hasattr(self.scorer, "members") and isinstance(self.scorer.members, list):
            per_member_scores = []
            total_w = sum(float(w) for _, w in self.scorer.members) or 1.0
            for s, w in self.scorer.members:
                row_scores = np.array([
                    float(s.score_pairs(int(lp_id), [int(fund_id)])[0])
                    for lp_id in lp_ids
                ])
                per_member_scores.append({
                    "family": s.scorer_family,
                    "weight": round(float(w) / total_w, 3),
                    "scores": row_scores,
                })

        explanations: list[dict[str, float]] = []
        for lp_id in lp_ids:
            exp = self.scorer.explain_pairs(int(lp_id), [int(fund_id)])
            if exp:
                explanations.append(exp[0])
            else:
                idx = lp_ids.index(int(lp_id))
                explanations.append({
                    "sector_match": 0.0, "vintage_match": 0.0, "size_fit": 0.0,
                    "gp_quality": 0.0, "lp_history_similarity": 0.0,
                    "geography_match": 0.0,
                    "other": float(scores[idx]),
                })

        order = np.argsort(-scores)
        retrieval_n = max(k, retrieval_k)
        ranked_idx = order[:retrieval_n]
        retrieved = int(len(ranked_idx))
        top_idx = ranked_idx[:k]

        topk_lp_ids = [int(lp_ids[int(i)]) for i in top_idx]
        topk_stds: list[float] | None = []
        try:
            if topk_lp_ids and hasattr(self.scorer, "members"):
                for lid in topk_lp_ids:
                    one = _tt_std_for_pairs(self.scorer, lid, [int(fund_id)])
                    if one is None:
                        topk_stds = None
                        break
                    topk_stds.append(float(one[0]))
        except Exception:
            topk_stds = None
        if topk_stds is None:
            topk_conf = [
                {"confidence": None, "confidence_class": "unknown", "ensemble_std": 0.0}
                for _ in topk_lp_ids
            ]
        else:
            topk_conf = _classify_confidence_topk(topk_stds)
        idx_to_conf: dict[int, dict[str, Any]] = {
            int(idx): topk_conf[pos] if pos < len(topk_conf) else
                     {"confidence": None, "confidence_class": "unknown", "ensemble_std": 0.0}
            for pos, idx in enumerate(top_idx)
        }

        interactions = self._load_interactions()
        out: list[dict[str, Any]] = []
        for idx in top_idx:
            lp_id = lp_ids[int(idx)]
            lp_row = candidates[candidates["investor_id"] == lp_id].iloc[0]
            lp_history = pd.DataFrame()
            if interactions is not None and "investor_id" in interactions.columns:
                lp_history = interactions[interactions["investor_id"] == lp_id]
                if not lp_history.empty:
                    lp_history = lp_history.merge(
                        self.funds[["fund_id", "gp_firm_name", "vintage_year"]],
                        on="fund_id", how="left",
                    )
            reasons = _reasons_for_lp(fund_row, lp_row, lp_history)

            breakdown: list[dict[str, Any]] = []
            if per_member_scores:
                for m in per_member_scores:
                    raw = float(m["scores"][int(idx)])
                    breakdown.append({
                        "family": m["family"],
                        "weight": m["weight"],
                        "raw_score": round(raw, 3),
                        "weighted": round(raw * float(m["weight"]), 3),
                    })

            out.append({
                "kind": "lp",
                "investor_id": int(lp_id),
                "name": str(lp_row.get("name") or f"LP #{lp_id}"),
                "score": round(float(scores[int(idx)]), 3),
                "feature_contributions": {
                    k_: round(float(v), 3)
                    for k_, v in explanations[int(idx)].items()
                },
                "reasons": reasons,
                "score_breakdown": breakdown,
                "confidence": idx_to_conf[int(idx)]["confidence"],
                "confidence_class": idx_to_conf[int(idx)]["confidence_class"],
                "ensemble_std": idx_to_conf[int(idx)]["ensemble_std"],
                "inference_direction": "gp_view_inferential",
                "investor": {
                    "region": str(lp_row.get("region") or ""),
                    "type": str(lp_row.get("type") or ""),
                    "risk_profile": str(lp_row.get("risk_profile") or ""),
                    "aum_usd_millions": _nullable_float(lp_row.get("aum_usd_millions")),
                    "typical_bite_min": _nullable_float(lp_row.get("typical_bite_min")),
                    "typical_bite_max": _nullable_float(lp_row.get("typical_bite_max")),
                    "data_quality": str(lp_row.get("data_quality") or ""),
                },
            })
        return out, retrieved

    def investor_name(self, investor_id: int) -> str:
        row = self.investors[self.investors["investor_id"] == investor_id]
        if row.empty:
            return ""
        return str(row.iloc[0].get("name", f"LP #{investor_id}"))

    def fund_name(self, fund_id: int) -> str:
        row = self.funds[self.funds["fund_id"] == fund_id]
        if row.empty:
            return ""
        return str(row.iloc[0].get("name", f"Fund #{fund_id}"))
