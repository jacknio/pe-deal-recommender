"""Search over blend weights to find the best warm + cold NDCG on the
widened public-profile pool.

Pool / metrics / hard negatives match `backend/ablation.py` (D11). To
keep runtime tractable with the 424-member TT ensemble + 15-config sweep,
this script PRECOMPUTES per-scorer scores over the full pool (once per
LP per scorer) and blends in-place. The slow step is the TT ensemble
forward pass, and we pay it once.

Run:
    python -m backend.blend_search --profile public
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.ablation import (
    HOLDOUT_VINTAGE_START,
    RANDOM_SEED,
    _build_hard_subsets,
    _hit_at_k,
    _lift,
    _map_at_k,
    _mrr,
    _ndcg_at_k,
    _precision_at_k,
    _recall_at_k,
    _RandomScorer,
)
from backend.scorers.heuristic_v1 import HeuristicV1Scorer
from backend.scorers.lgbm import LgbmScorer


# (lgbm, tt, heuristic). Unnormalised — the blend normalises before averaging.
# TT-dominant configs added after D11 finding (LGBM ~10× weaker than cosine).
FAST_WEIGHT_CONFIGS: list[tuple[str, tuple[float, float, float]]] = [
    ("baseline_0.7lgbm_0.3tt",   (0.7, 0.3, 0.0)),
    ("pure_tt",                   (0.0, 1.0, 0.0)),
    ("pure_lgbm",                 (1.0, 0.0, 0.0)),
    ("pure_heuristic",            (0.0, 0.0, 1.0)),
    ("tt95_lgbm05",               (0.05, 0.95, 0.0)),
    ("tt90_lgbm10",               (0.10, 0.90, 0.0)),
    ("tt80_lgbm20",               (0.20, 0.80, 0.0)),
    ("tt70_lgbm30",               (0.30, 0.70, 0.0)),
    ("tt95_h05",                  (0.0, 0.95, 0.05)),
    ("tt90_h10",                  (0.0, 0.90, 0.10)),
    ("tt80_h20",                  (0.0, 0.80, 0.20)),
    ("tt70_h30",                  (0.0, 0.70, 0.30)),
    ("tt85_lgbm10_h05",           (0.10, 0.85, 0.05)),
    ("tt80_lgbm10_h10",           (0.10, 0.80, 0.10)),
    ("tt70_lgbm20_h10",           (0.20, 0.70, 0.10)),
]

# Backward-compat alias so existing callers stay working.
WEIGHT_CONFIGS = FAST_WEIGHT_CONFIGS


def _generate_full_grid() -> list[tuple[str, tuple[float, float, float]]]:
    """Dense grid used with --sweep-grid full (D16 regimen).

    Cartesian product over LGBM × TT × Heuristic, normalized to sum=1 after
    the fact (blend normalization preserves the relative proportions). The
    output is deduped by the normalized weight triple so configurations that
    differ only by a constant factor (e.g. (0.2, 0.8, 0.0) vs (1.0, 4.0,
    0.0)) count once. Expected: ~70 configs.
    """
    lgbm_vals = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    tt_vals = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]
    heur_vals = [0.0, 0.1, 0.2]
    seen: set[tuple[float, float, float]] = set()
    out: list[tuple[str, tuple[float, float, float]]] = []
    for lg in lgbm_vals:
        for tt in tt_vals:
            for h in heur_vals:
                s = lg + tt + h
                if s <= 0:
                    continue
                key = (round(lg / s, 4), round(tt / s, 4), round(h / s, 4))
                if key in seen:
                    continue
                seen.add(key)
                # Name encodes percentages so the JSON is readable at a glance.
                pct = (int(round(key[0] * 100)), int(round(key[1] * 100)), int(round(key[2] * 100)))
                name = f"lgbm{pct[0]:02d}_tt{pct[1]:02d}_h{pct[2]:02d}"
                out.append((name, (lg, tt, h)))
    return out


def _paired_bootstrap_ci(
    deltas: list[float], n_boot: int = 2000, seed: int = 42,
    ci: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean of `deltas`.

    Used to quantify uncertainty in (config_i metric − config_j metric) when
    both metrics are evaluated on the same LPs. `deltas` is a per-LP paired
    array — resample with replacement over LPs and recompute the mean.
    Returns (ci_low, ci_high). With small N (warm_lps≈8) these intervals
    are wide by construction and that's informative.
    """
    if not deltas:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    arr = np.asarray(deltas, dtype=np.float64)
    n = len(arr)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = float(arr[idx].mean())
    alpha = (1.0 - ci) / 2.0
    low = float(np.percentile(boots, 100 * alpha))
    high = float(np.percentile(boots, 100 * (1 - alpha)))
    return (low, high)


def _paired_cluster_bootstrap_ci(
    per_pos_A: dict[int, dict[int, float]],
    per_pos_B: dict[int, dict[int, float]],
    n_boot: int = 2000, seed: int = 42, ci: float = 0.95,
) -> tuple[float, float]:
    """Cluster-bootstrap CI on the POOL mean of per-positive NDCG@10 deltas.

    Sampling unit is the LP (N=8 warm clusters). Statistic is the pool
    mean of per-positive `contribution_A - contribution_B` values taken
    from every held-out positive across the sampled LPs.

    Why this narrows the CI vs per-LP bootstrap (D17 analysis):
    - per-LP bootstrap collapses 2-198 held-out positives per LP into one
      scalar before resampling. LP_5 with 2 positives has high scalar
      variance and LP_0 with 198 has low, but both contribute equally to
      the mean — LP_5's noise dominates.
    - Cluster bootstrap resamples LPs but keeps all their per-positive
      contributions. The pool mean is a weighted average: an LP with 198
      positives contributes 99× the data points vs one with 2. CI reflects
      the 8-cluster ceiling (no fraudulent inflation) but the within-
      cluster signal is now visible to the resampler.

    Per-positive contribution for (LP, fund) where `fund` is a held-out
    positive and `rank` is its position in the LP's top-k ranking:
        contribution = (1 / log2(rank + 2)) / IDCG_lp  if rank < k
                     = 0                                if rank >= k
    (labels are binary, so 2^rel - 1 = 1 for positives; IDCG is the
    perfect ordering's DCG over the first min(k, |positives|) positions.)

    Not valid when `per_pos_A` and `per_pos_B` have disjoint LP keys —
    returns (nan, nan) so the caller can fall back to per-LP CI.
    """
    lps = sorted(set(per_pos_A.keys()) & set(per_pos_B.keys()))
    if not lps:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    n = len(lps)
    # Pre-compute per-LP per-positive delta arrays so the bootstrap loop
    # is O(n_boot × n_clusters × mean_positives_per_cluster), not O(N_boot × N_positives × dict_lookup).
    lp_to_deltas: dict[int, np.ndarray] = {}
    for lp in lps:
        a = per_pos_A[lp]
        b = per_pos_B[lp]
        positives = set(a.keys()) | set(b.keys())
        if not positives:
            lp_to_deltas[lp] = np.zeros(0, dtype=np.float64)
            continue
        lp_to_deltas[lp] = np.array(
            [a.get(p, 0.0) - b.get(p, 0.0) for p in sorted(positives)],
            dtype=np.float64,
        )
    boots = np.empty(n_boot, dtype=np.float64)
    for b_idx in range(n_boot):
        sampled_idx = rng.integers(0, n, size=n)
        pool_sum = 0.0
        pool_count = 0
        for idx in sampled_idx:
            deltas = lp_to_deltas[lps[idx]]
            pool_sum += float(deltas.sum())
            pool_count += int(deltas.size)
        boots[b_idx] = pool_sum / pool_count if pool_count > 0 else 0.0
    alpha = (1.0 - ci) / 2.0
    low = float(np.percentile(boots, 100 * alpha))
    high = float(np.percentile(boots, 100 * (1 - alpha)))
    return (low, high)


def _ndcg10_per_positive_contribs(
    labels: np.ndarray, scores: np.ndarray, fund_ids: np.ndarray,
    positives: set[int], k: int = 10,
) -> dict[int, float]:
    """Per-positive NDCG@k contributions for one LP.

    Returns {fund_id: contribution} for every fund_id in `positives`.
    Contribution = (1 / log2(rank+2)) / IDCG if rank < k, else 0.
    IDCG = DCG of the perfect ordering over min(k, |positives|) positions.
    """
    n_rel = len(positives)
    if n_rel == 0:
        return {}
    idcg = float(sum(1.0 / np.log2(i + 2) for i in range(min(k, n_rel))))
    if idcg <= 0:
        return {fid: 0.0 for fid in positives}
    # Rank all funds; find the rank of each positive.
    order = np.argsort(-scores)
    rank_of: dict[int, int] = {}
    for rank, idx in enumerate(order):
        fid = int(fund_ids[idx])
        if fid in positives:
            rank_of[fid] = rank
    out: dict[int, float] = {}
    for fid in positives:
        r = rank_of.get(int(fid), len(scores))
        if r < k:
            out[int(fid)] = float(1.0 / np.log2(r + 2) / idcg)
        else:
            out[int(fid)] = 0.0
    return out


ScoreCache = dict[int, np.ndarray]  # lp_id -> score vector over the fund pool


def _precompute_scores(
    name: str,
    scorer: Any,
    lps: list[int],
    fund_pool_list: list[int],
    hard_subsets: dict[int, np.ndarray],
) -> tuple[ScoreCache, dict[int, np.ndarray]]:
    """Returns (full_pool_scores_by_lp, hard_scores_by_lp)."""
    t0 = time.time()
    full: ScoreCache = {}
    hard: dict[int, np.ndarray] = {}
    for lp in lps:
        full[lp] = np.asarray(
            scorer.score_pairs(int(lp), fund_pool_list), dtype=np.float64
        )
        if lp in hard_subsets:
            hard_ids = [int(x) for x in hard_subsets[lp].tolist()]
            hard[lp] = np.asarray(
                scorer.score_pairs(int(lp), hard_ids), dtype=np.float64
            )
    print(f"[blend_search] precomputed {name:12s} in {time.time()-t0:.1f}s", flush=True)
    return full, hard


def _blend_scores(
    caches: dict[str, ScoreCache], weights: dict[str, float], lp: int,
) -> np.ndarray | None:
    present = {k: w for k, w in weights.items() if w > 0 and k in caches and lp in caches[k]}
    if not present:
        return None
    total = sum(present.values())
    accum = None
    for k, w in present.items():
        v = caches[k][lp] * (w / total)
        accum = v if accum is None else accum + v
    return accum


def _eval_blend(
    lps: list[int],
    fund_pool: np.ndarray,
    holdout: dict[int, set[int]],
    hard_subsets: dict[int, np.ndarray],
    full_caches: dict[str, ScoreCache],
    hard_caches: dict[str, dict[int, np.ndarray]],
    weights: dict[str, float],
) -> dict[str, float]:
    ndcg10, ndcg100, map100, recall100 = [], [], [], []
    hit10, mrr_v, prec50 = [], [], []
    hard_ndcg10, hard_hit10 = [], []
    # Per-LP per-positive contribution maps for D17 cluster-bootstrap CI.
    per_lp_per_positive_ndcg10: dict[int, dict[int, float]] = {}
    # Keep the per-LP order here aligned with `ndcg10` so a caller that
    # pairs per-LP deltas from two configs can match them up by position.
    per_lp_ids_in_order: list[int] = []
    evaluated = 0
    for lp in lps:
        positives = holdout.get(lp, set())
        if not positives:
            continue
        scores = _blend_scores(full_caches, weights, lp)
        if scores is None:
            continue
        labels = np.array(
            [1.0 if int(fid) in positives else 0.0 for fid in fund_pool]
        )
        if labels.sum() == 0:
            continue
        ndcg10.append(_ndcg_at_k(labels, scores, 10))
        ndcg100.append(_ndcg_at_k(labels, scores, 100))
        map100.append(_map_at_k(labels, scores, 100))
        recall100.append(_recall_at_k(labels, scores, 100))
        hit10.append(_hit_at_k(labels, scores, 10))
        mrr_v.append(_mrr(labels, scores))
        prec50.append(_precision_at_k(labels, scores, 50))
        per_lp_per_positive_ndcg10[int(lp)] = _ndcg10_per_positive_contribs(
            labels=labels, scores=scores, fund_ids=fund_pool,
            positives={int(f) for f in positives}, k=10,
        )
        per_lp_ids_in_order.append(int(lp))

        if lp in hard_subsets and lp in hard_caches.get(next(iter(hard_caches)), {}):
            hard_ids = hard_subsets[lp]
            hs = _blend_scores(hard_caches, weights, lp)
            if hs is not None:
                hlabels = np.array([
                    1.0 if int(fid) in positives else 0.0 for fid in hard_ids
                ])
                if hlabels.sum() > 0:
                    hard_ndcg10.append(_ndcg_at_k(hlabels, hs, 10))
                    hard_hit10.append(_hit_at_k(hlabels, hs, 10))
        evaluated += 1

    def _m(xs: list[float]) -> float:
        return float(np.mean(xs)) if xs else 0.0

    return {
        "ndcg_at_10": _m(ndcg10),
        "ndcg_at_100": _m(ndcg100),
        "map_at_100": _m(map100),
        "recall_at_100": _m(recall100),
        "hit_at_10": _m(hit10),
        "mrr": _m(mrr_v),
        "precision_at_50": _m(prec50),
        "hard_ndcg_at_10": _m(hard_ndcg10),
        "hard_hit_at_10": _m(hard_hit10),
        "n": evaluated,
        # Per-LP arrays retained for paired-bootstrap CI (D16 regimen).
        # Not part of the mean-metric schema — downstream readers that
        # don't need CIs can ignore them.
        "_per_lp_ndcg_at_10": list(ndcg10),
        "_per_lp_map_at_100": list(map100),
        "_per_lp_recall_at_100": list(recall100),
        "_per_lp_ids": per_lp_ids_in_order,
        # Per-LP per-positive NDCG@10 contributions for D17 cluster bootstrap.
        # Keyed by lp_id (int), inner dict keyed by fund_id (int).
        "_per_lp_per_positive_ndcg_at_10": per_lp_per_positive_ndcg10,
    }


def _build_scorers(
    profile: str,
    investors: pd.DataFrame,
    funds: pd.DataFrame,
    models_root: Path,
    train_interactions: pd.DataFrame | None = None,
) -> dict[str, Any]:
    scorers: dict[str, Any] = {}
    lgbm_path = models_root / profile / "lgbm.txt"
    if lgbm_path.exists():
        scorers["lgbm"] = LgbmScorer.from_profile(
            profile, investors, funds, models_root=models_root
        )
    from backend.scorers.ensemble import _load_tt_text_ensemble
    tt = _load_tt_text_ensemble(profile, investors, funds, models_root)
    if tt is not None:
        scorers["tt"] = tt
    scorers["heuristic"] = HeuristicV1Scorer(
        investors=investors, funds=funds, profile=profile,
        interactions=train_interactions,
    )
    return scorers


def search(
    profile: str, data_root: Path, models_root: Path,
    sweep_grid: str = "fast",
) -> dict[str, Any]:
    data_dir = data_root / profile
    investors = pd.read_csv(data_dir / "investors.csv")
    funds = pd.read_csv(data_dir / "funds.csv")
    interactions = pd.read_csv(data_dir / "interactions.csv").merge(
        funds[["fund_id", "vintage_year"]], on="fund_id", how="left",
    )

    # Warm holdout
    holdout: dict[int, set[int]] = {}
    for lp, grp in interactions[
        interactions["vintage_year"] >= HOLDOUT_VINTAGE_START
    ].groupby("investor_id"):
        holdout[int(lp)] = set(int(x) for x in grp["fund_id"].tolist())
    warm_lps = [lp for lp, pos in holdout.items() if pos]
    fund_pool = funds["fund_id"].to_numpy()
    fund_pool_list = [int(x) for x in fund_pool.tolist()]

    train_ix = interactions[interactions["vintage_year"] < HOLDOUT_VINTAGE_START]
    rng = np.random.default_rng(RANDOM_SEED)
    warm_hard = _build_hard_subsets(
        warm_lps, fund_pool, holdout, train_ix, funds, rng,
    )

    # Cold holdout
    gp_lookup = funds.set_index("fund_id")["gp_firm_name"].to_dict()
    lp_train_gps: dict[int, set[str]] = {}
    for lp, grp in train_ix.groupby("investor_id"):
        lp_train_gps[int(lp)] = set(
            str(gp_lookup.get(int(fid), "")).strip()
            for fid in grp["fund_id"].tolist()
            if gp_lookup.get(int(fid))
        )
    cold_holdout: dict[int, set[int]] = {}
    for lp, pos in holdout.items():
        train_gps = lp_train_gps.get(int(lp), set())
        cold_ids = {
            fid for fid in pos
            if str(gp_lookup.get(int(fid), "")).strip() not in train_gps
        }
        if cold_ids:
            cold_holdout[int(lp)] = cold_ids
    cold_lps = list(cold_holdout.keys())
    cold_rng = np.random.default_rng(RANDOM_SEED + 1)
    cold_hard = _build_hard_subsets(
        cold_lps, fund_pool, cold_holdout, train_ix, funds, cold_rng,
    ) if cold_lps else {}

    all_lps = sorted(set(warm_lps) | set(cold_lps))
    all_hard: dict[int, np.ndarray] = {**warm_hard, **cold_hard}

    scorers = _build_scorers(
        profile, investors, funds, models_root,
        train_interactions=train_ix,
    )
    random_scorer = _RandomScorer(seed=RANDOM_SEED, profile=profile)
    scorers["random"] = random_scorer

    print(
        f"\n[blend_search] profile={profile}  "
        f"warm_lps={len(warm_lps)}  cold_lps={len(cold_lps)}  "
        f"fund_pool={len(fund_pool)} (widened)", flush=True
    )
    for k in ("lgbm", "tt", "heuristic", "random"):
        present = k in scorers
        print(f"[blend_search]   scorer {k:10s} {'present' if present else 'MISSING'}", flush=True)

    # Precompute scores per scorer per LP on the full pool and hard subsets.
    full_caches: dict[str, ScoreCache] = {}
    hard_caches: dict[str, dict[int, np.ndarray]] = {}
    for key in ("lgbm", "tt", "heuristic", "random"):
        if key not in scorers:
            continue
        full, hard = _precompute_scores(
            key, scorers[key], all_lps, fund_pool_list, all_hard,
        )
        full_caches[key] = full
        hard_caches[key] = hard

    # Random baseline metrics — used for lift reporting.
    random_warm = _eval_blend(
        warm_lps, fund_pool, holdout, warm_hard,
        full_caches, hard_caches, {"random": 1.0},
    )
    random_cold = _eval_blend(
        cold_lps, fund_pool, cold_holdout, cold_hard,
        full_caches, hard_caches, {"random": 1.0},
    ) if cold_lps else None

    weight_configs: list[tuple[str, tuple[float, float, float]]]
    if sweep_grid == "full":
        weight_configs = _generate_full_grid()
        print(f"[blend_search] sweep_grid=full: {len(weight_configs)} configs", flush=True)
    else:
        weight_configs = FAST_WEIGHT_CONFIGS
        print(f"[blend_search] sweep_grid=fast: {len(weight_configs)} configs", flush=True)

    results: list[dict[str, Any]] = []
    for name, (lgbm_w, tt_w, heur_w) in weight_configs:
        weights = {"lgbm": lgbm_w, "tt": tt_w, "heuristic": heur_w}
        warm = _eval_blend(
            warm_lps, fund_pool, holdout, warm_hard,
            full_caches, hard_caches, weights,
        )
        cold = _eval_blend(
            cold_lps, fund_pool, cold_holdout, cold_hard,
            full_caches, hard_caches, weights,
        ) if cold_lps else None

        warm_lift = round(_lift(warm["ndcg_at_10"], random_warm["ndcg_at_10"]), 3)
        cold_lift = (
            round(_lift(cold["ndcg_at_10"], random_cold["ndcg_at_10"]), 3)
            if cold and random_cold else None
        )

        print(
            f"[blend_search] {name:25s} "
            f"warm ndcg@10={warm['ndcg_at_10']:.4f} "
            f"map@100={warm['map_at_100']:.4f} "
            f"hit@10={warm['hit_at_10']:.3f} "
            f"lift={warm_lift:>5}×  "
            f"cold ndcg@10={(cold['ndcg_at_10'] if cold else float('nan')):.4f}",
            flush=True,
        )

        results.append({
            "name": name,
            "weights": weights,
            "warm": warm,
            "cold": cold,
            "warm_lift_ndcg_at_10_vs_random": warm_lift,
            "cold_lift_ndcg_at_10_vs_random": cold_lift,
        })

    # Primary ranking key: warm NDCG@10. Tiebreak: warm MAP@100, then cold NDCG@10.
    results_sorted = sorted(
        results,
        key=lambda r: (
            -r["warm"]["ndcg_at_10"],
            -r["warm"]["map_at_100"],
            -(r["cold"]["ndcg_at_10"] if r["cold"] else 0.0),
        ),
    )
    winner = results_sorted[0] if results_sorted else None

    # Paired-bootstrap CI for the top-5 configs.
    # Two flavors emitted per pair:
    #  - per_lp: D16 percentile bootstrap over per-LP NDCG@10 deltas.
    #    Sampling unit = LP, N=8. Inference unit = LP, N=8.
    #  - cluster: D17 cluster bootstrap over per-positive NDCG@10 deltas.
    #    Sampling unit = LP (still N=8 clusters); statistic = pool mean
    #    of per-positive deltas drawn from sampled LPs. Narrower CI when
    #    within-LP variance dominates (common at small N, uneven
    #    per-LP positive counts 2..198).
    # Narrow CIs that don't cross zero mean the sweep can statistically
    # distinguish those configs; zero-crossing CIs mean the ranking is
    # noise at the current sample size.
    ci_analysis: list[dict[str, Any]] = []
    top_k_for_ci = min(5, len(results_sorted))
    for i in range(top_k_for_ci):
        for j in range(i + 1, top_k_for_ci):
            a = results_sorted[i]
            b = results_sorted[j]
            a_lp = a["warm"].get("_per_lp_ndcg_at_10") or []
            b_lp = b["warm"].get("_per_lp_ndcg_at_10") or []
            if len(a_lp) != len(b_lp) or not a_lp:
                continue
            deltas = [float(x) - float(y) for x, y in zip(a_lp, b_lp)]
            per_lp_low, per_lp_high = _paired_bootstrap_ci(deltas)
            # Cluster bootstrap over per-positive contributions.
            a_perpos = a["warm"].get("_per_lp_per_positive_ndcg_at_10") or {}
            b_perpos = b["warm"].get("_per_lp_per_positive_ndcg_at_10") or {}
            cluster_low, cluster_high = _paired_cluster_bootstrap_ci(a_perpos, b_perpos)
            ci_analysis.append({
                "config_a": a["name"],
                "config_b": b["name"],
                "mean_delta_ndcg_at_10": float(np.mean(deltas)),
                "per_lp_ci_95_low": per_lp_low,
                "per_lp_ci_95_high": per_lp_high,
                "per_lp_crosses_zero": bool(per_lp_low <= 0 <= per_lp_high),
                "cluster_ci_95_low": cluster_low,
                "cluster_ci_95_high": cluster_high,
                "cluster_crosses_zero": bool(cluster_low <= 0 <= cluster_high),
                "n_lps": len(deltas),
                # Back-compat fields so existing readers of D16-era outputs
                # still work. These alias per_lp_ci_*.
                "ci_95_low": per_lp_low,
                "ci_95_high": per_lp_high,
                "crosses_zero": bool(per_lp_low <= 0 <= per_lp_high),
            })

    # Strip the `_per_lp_*` helper arrays before serialization when emitting
    # the fast-grid file (stay schema-compatible with pre-D16 readers). The
    # full-grid file keeps them for downstream reproducibility.
    def _strip_per_lp(bucket: dict[str, Any] | None) -> dict[str, Any] | None:
        if bucket is None:
            return None
        return {k: v for k, v in bucket.items() if not k.startswith("_per_lp_")}

    if sweep_grid == "fast":
        serializable_results = [
            {
                **{k: v for k, v in r.items() if k not in ("warm", "cold")},
                "warm": _strip_per_lp(r["warm"]),
                "cold": _strip_per_lp(r["cold"]),
            }
            for r in results
        ]
        serializable_winner = (
            {
                **{k: v for k, v in winner.items() if k not in ("warm", "cold")},
                "warm": _strip_per_lp(winner["warm"]),
                "cold": _strip_per_lp(winner["cold"]),
            } if winner else None
        )
    else:
        serializable_results = results
        serializable_winner = winner

    report: dict[str, Any] = {
        "profile": profile,
        "sweep_grid": sweep_grid,
        "holdout_vintage_start": HOLDOUT_VINTAGE_START,
        "pool_mode": "all_funds_widened",
        "n_warm_lps": len(warm_lps),
        "n_cold_lps": len(cold_lps),
        "n_fund_pool": int(len(fund_pool)),
        "random_baselines": {"warm": random_warm, "cold": random_cold},
        "configs": serializable_results,
        "winner": serializable_winner,
        "ci_analysis_top5": ci_analysis if sweep_grid == "full" else None,
    }
    filename = "blend_search_v2.json" if sweep_grid == "full" else "blend_search.json"
    out_path = models_root / profile / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[blend_search] wrote {out_path}", flush=True)
    if winner:
        print(
            f"[blend_search] WINNER: {winner['name']}  "
            f"warm_ndcg@10={winner['warm']['ndcg_at_10']:.4f}  "
            f"warm_map@100={winner['warm']['map_at_100']:.4f}  "
            f"cold_ndcg@10={(winner['cold']['ndcg_at_10'] if winner['cold'] else float('nan')):.4f}  "
            f"weights={winner['weights']}",
            flush=True,
        )
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="public")
    ap.add_argument("--data-root", type=Path, default=Path("backend/data"))
    ap.add_argument("--models-root", type=Path, default=Path("backend/models"))
    ap.add_argument(
        "--sweep-grid", choices=["fast", "full"], default="fast",
        help=(
            "fast = 15 hand-picked configs → blend_search.json; "
            "full = ~70-config dense grid + paired-bootstrap CIs → blend_search_v2.json"
        ),
    )
    args = ap.parse_args()
    search(args.profile, args.data_root, args.models_root, sweep_grid=args.sweep_grid)


if __name__ == "__main__":
    main()
