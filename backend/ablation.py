"""Phase 10 ablation runner — compares every scorer family we ship on a
Profile Contract v1 holdout.

Evaluates `random_baseline`, `most_popular`, `cosine_text`, `heuristic_v1`,
`lgbm_lambdarank`, `tt_text_mean_ensemble`, and `ensemble_blend_active`
on the held-out vintage-window positives for each LP.

Candidate pool: **all** funds in the profile (not just the vintage window),
so positive density stays low enough that Hit@K is not saturated. For each
LP we additionally emit a `hard_subset` metric: positives plus vintage /
strategy / geography stratified negatives drawn from the LP's training-split
commitment distribution, which probes discrimination where it matters.

Run:
    python -m backend.ablation --profile public
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


HOLDOUT_VINTAGE_START = 2023
HARD_NEG_MULTIPLE = 50       # |hard negatives per LP| = min(pool, multiple × |positives|)
HARD_NEG_MIN = 100           # floor so LPs with few positives still see a real candidate set
VINTAGE_BANDWIDTH = 2        # ± years counted as vintage-similar for stratification
RANDOM_SEED = 42


# ───────────────────────── Metric primitives ──────────────────────────

def _ndcg_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Binary-NDCG@k over the full (labels, scores) pool."""
    if len(labels) == 0:
        return 0.0
    k = min(k, len(labels))
    order = np.argsort(-scores)[:k]
    ranked = labels[order]
    gains = (2.0 ** ranked - 1.0) / np.log2(np.arange(len(ranked)) + 2)
    dcg = float(gains.sum())
    ideal = np.sort(labels)[::-1][:k]
    ideal_gains = (2.0 ** ideal - 1.0) / np.log2(np.arange(len(ideal)) + 2)
    idcg = float(ideal_gains.sum())
    return float(dcg / idcg) if idcg > 0 else 0.0


def _hit_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    if len(labels) == 0:
        return 0.0
    k = min(k, len(labels))
    order = np.argsort(-scores)[:k]
    return 1.0 if labels[order].sum() > 0 else 0.0


def _recall_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    total = float(labels.sum())
    if total == 0:
        return 0.0
    k = min(k, len(labels))
    order = np.argsort(-scores)[:k]
    return float(labels[order].sum()) / total


def _precision_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    if len(labels) == 0 or k == 0:
        return 0.0
    k = min(k, len(labels))
    order = np.argsort(-scores)[:k]
    return float(labels[order].sum()) / float(k)


def _mrr(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    order = np.argsort(-scores)
    for rank, idx in enumerate(order, start=1):
        if labels[idx] > 0:
            return 1.0 / rank
    return 0.0


def _map_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Average precision truncated at k, using the classic 'P@j where rel[j]=1' formulation."""
    total = float(labels.sum())
    if total == 0 or len(labels) == 0:
        return 0.0
    k = min(k, len(labels))
    order = np.argsort(-scores)[:k]
    hits = 0.0
    score = 0.0
    for j, idx in enumerate(order, start=1):
        if labels[idx] > 0:
            hits += 1.0
            score += hits / j
    return float(score / min(total, k))


def _lift(metric: float, baseline: float) -> float:
    return float(metric / max(baseline, 1e-6))


# ─────────────────────────── Result dataclass ────────────────────────

@dataclass
class ExperimentResult:
    name: str
    scorer_family: str
    n_evaluated_lps: int
    # Primary metrics (full widened pool)
    ndcg_at_100: float = 0.0
    map_at_100: float = 0.0
    recall_at_100: float = 0.0
    # Diagnostic (saturation-sensitive) metrics
    ndcg_at_10: float = 0.0
    hit_at_10: float = 0.0
    mrr: float = 0.0
    precision_at_50: float = 0.0
    # Hard-subset metric (positives + stratified hard negatives)
    hard_ndcg_at_10: float = 0.0
    hard_hit_at_10: float = 0.0
    # Saturation diagnostics
    n_lps_saturated_hit_at_10: int = 0
    n_positives_median: float = 0.0
    n_positives_iqr: list[float] = field(default_factory=list)


def _eval_scorer(
    scorer: Any,
    name: str,
    family: str,
    lps: list[int],
    fund_pool: np.ndarray,
    holdout: dict[int, set[int]],
    hard_subsets: dict[int, np.ndarray],
) -> ExperimentResult:
    ndcg10_s, ndcg100_s, map100_s, recall100_s = [], [], [], []
    hit10_s, mrr_s, prec50_s = [], [], []
    hard_ndcg10_s, hard_hit10_s = [], []
    n_pos_per_lp: list[int] = []
    n_saturated = 0
    evaluated = 0
    for lp in lps:
        positive_funds = holdout.get(lp, set())
        if not positive_funds:
            continue
        n_pos = len(positive_funds)
        n_pos_per_lp.append(n_pos)

        scores = np.asarray(
            scorer.score_pairs(int(lp), fund_pool.tolist()), dtype=np.float64
        )
        labels = np.array(
            [1.0 if int(fid) in positive_funds else 0.0 for fid in fund_pool]
        )
        if labels.sum() == 0:
            continue

        ndcg10_s.append(_ndcg_at_k(labels, scores, 10))
        ndcg100_s.append(_ndcg_at_k(labels, scores, 100))
        map100_s.append(_map_at_k(labels, scores, 100))
        recall100_s.append(_recall_at_k(labels, scores, 100))
        hit10_s.append(_hit_at_k(labels, scores, 10))
        mrr_s.append(_mrr(labels, scores))
        prec50_s.append(_precision_at_k(labels, scores, 50))

        # Saturation guard: LPs where positive density makes random ≈ 1.0
        # at top-K are flagged so the primary table can discount them.
        if n_pos / max(len(fund_pool), 1) >= 10.0 / 10.0:
            n_saturated += 1
        elif hit10_s[-1] == 1.0 and (n_pos / max(len(fund_pool), 1)) > 0.3:
            n_saturated += 1

        # Hard subset: positives + stratified hard negatives (pre-built).
        hard_ids = hard_subsets.get(lp)
        if hard_ids is not None and len(hard_ids) > 0:
            hard_scores = np.asarray(
                scorer.score_pairs(int(lp), [int(x) for x in hard_ids.tolist()]),
                dtype=np.float64,
            )
            hard_labels = np.array([
                1.0 if int(fid) in positive_funds else 0.0 for fid in hard_ids
            ])
            if hard_labels.sum() > 0:
                hard_ndcg10_s.append(_ndcg_at_k(hard_labels, hard_scores, 10))
                hard_hit10_s.append(_hit_at_k(hard_labels, hard_scores, 10))

        evaluated += 1

    def _mean(xs: list[float]) -> float:
        return float(np.mean(xs)) if xs else 0.0

    iqr = (
        [float(np.percentile(n_pos_per_lp, 25)), float(np.percentile(n_pos_per_lp, 75))]
        if n_pos_per_lp else [0.0, 0.0]
    )
    return ExperimentResult(
        name=name,
        scorer_family=family,
        n_evaluated_lps=evaluated,
        ndcg_at_100=_mean(ndcg100_s),
        map_at_100=_mean(map100_s),
        recall_at_100=_mean(recall100_s),
        ndcg_at_10=_mean(ndcg10_s),
        hit_at_10=_mean(hit10_s),
        mrr=_mean(mrr_s),
        precision_at_50=_mean(prec50_s),
        hard_ndcg_at_10=_mean(hard_ndcg10_s),
        hard_hit_at_10=_mean(hard_hit10_s),
        n_lps_saturated_hit_at_10=n_saturated,
        n_positives_median=float(np.median(n_pos_per_lp)) if n_pos_per_lp else 0.0,
        n_positives_iqr=iqr,
    )


# ──────────────────────── Hard-negative sampler ──────────────────────

def _build_hard_subsets(
    lps: list[int],
    fund_pool: np.ndarray,
    holdout: dict[int, set[int]],
    train_interactions: pd.DataFrame,
    funds: pd.DataFrame,
    rng: np.random.Generator,
) -> dict[int, np.ndarray]:
    """For each LP, build `positives ∪ stratified_hard_negatives`.

    Stratification matches the LP's training-split commitment distribution
    over vintage_year (±VINTAGE_BANDWIDTH), strategy, and geography. LPs
    with fewer than 3 distinct training commitments fall back to uniform
    random negatives from the pool.
    """
    funds_idx = funds.set_index("fund_id")
    fund_set = set(int(x) for x in fund_pool.tolist())
    out: dict[int, np.ndarray] = {}
    for lp in lps:
        positives = holdout.get(lp, set())
        if not positives:
            continue

        lp_train = train_interactions[train_interactions["investor_id"] == lp]
        train_fund_ids = [
            int(f) for f in lp_train["fund_id"].tolist() if int(f) in funds_idx.index
        ]
        n_target = max(HARD_NEG_MIN, HARD_NEG_MULTIPLE * len(positives))
        n_target = min(n_target, len(fund_pool))

        non_positive_pool = np.array(
            [fid for fid in fund_pool if int(fid) not in positives], dtype=np.int64
        )
        if len(train_fund_ids) < 3 or len(non_positive_pool) == 0:
            # Fallback: uniform random negatives
            if len(non_positive_pool) <= (n_target - len(positives)):
                negs = non_positive_pool
            else:
                negs = rng.choice(
                    non_positive_pool,
                    size=max(0, n_target - len(positives)),
                    replace=False,
                )
            out[lp] = np.concatenate([np.array(sorted(positives), dtype=np.int64), negs])
            continue

        lp_train_funds = funds_idx.reindex(train_fund_ids)
        lp_vintages = pd.to_numeric(
            lp_train_funds.get("vintage_year"), errors="coerce"
        ).dropna().astype(int).tolist()
        lp_strategies = set(
            s for s in lp_train_funds.get("strategy", pd.Series([], dtype=str))
            .dropna().astype(str).tolist() if s and s.lower() != "nan"
        )
        lp_geos = set(
            s for s in lp_train_funds.get("geography", pd.Series([], dtype=str))
            .dropna().astype(str).tolist() if s and s.lower() != "nan"
        )
        vintage_bands: set[int] = set()
        for v in lp_vintages:
            for dv in range(-VINTAGE_BANDWIDTH, VINTAGE_BANDWIDTH + 1):
                vintage_bands.add(v + dv)

        # Score each candidate by how many strata it matches (0-3).
        cand_rows = funds_idx.reindex(non_positive_pool.tolist())
        cand_vintages = pd.to_numeric(
            cand_rows.get("vintage_year"), errors="coerce"
        ).fillna(-10_000).astype(int).to_numpy()
        cand_strategies = cand_rows.get("strategy", pd.Series([""] * len(cand_rows))).astype(str).to_numpy()
        cand_geos = cand_rows.get("geography", pd.Series([""] * len(cand_rows))).astype(str).to_numpy()

        strat_match = np.isin(cand_strategies, list(lp_strategies)) if lp_strategies else np.zeros(len(cand_rows), dtype=bool)
        geo_match = np.isin(cand_geos, list(lp_geos)) if lp_geos else np.zeros(len(cand_rows), dtype=bool)
        vintage_match = np.isin(cand_vintages, list(vintage_bands)) if vintage_bands else np.zeros(len(cand_rows), dtype=bool)
        match_score = (
            strat_match.astype(np.int64)
            + geo_match.astype(np.int64)
            + vintage_match.astype(np.int64)
        )

        # Sort by match_score descending, tiebreak by random perm.
        noise = rng.random(len(match_score))
        order = np.lexsort((noise, -match_score))
        negs_needed = max(0, n_target - len(positives))
        hard_negs = non_positive_pool[order[:negs_needed]]

        out[lp] = np.concatenate(
            [np.array(sorted(positives), dtype=np.int64), hard_negs]
        )
    return out


# ───────────────────────── Random baseline shim ──────────────────────

class _RandomScorer:
    """Fixed-seed random baseline — every fund gets a uniform score."""
    scorer_family: str = "random"
    version: str = "v1"

    def __init__(self, seed: int = RANDOM_SEED, profile: str = "public") -> None:
        self.profile = profile
        self._rng = np.random.default_rng(seed)

    def score_pairs(self, lp_id: int, fund_ids: list[int]) -> np.ndarray:
        return self._rng.random(len(fund_ids))


# ─────────────────────────── Main driver ─────────────────────────────

def run_ablation(profile: str, data_root: Path, models_root: Path) -> dict[str, Any]:
    data_dir = data_root / profile
    investors = pd.read_csv(data_dir / "investors.csv")
    funds = pd.read_csv(data_dir / "funds.csv")
    interactions = pd.read_csv(data_dir / "interactions.csv").merge(
        funds[["fund_id", "vintage_year"]], on="fund_id", how="left",
    )

    # Holdout: LP → set of fund_ids committed to in the holdout vintage window.
    holdout: dict[int, set[int]] = {}
    for lp, grp in interactions[
        interactions["vintage_year"] >= HOLDOUT_VINTAGE_START
    ].groupby("investor_id"):
        holdout[int(lp)] = set(int(x) for x in grp["fund_id"].tolist())
    lps = [lp for lp, pos in holdout.items() if pos]

    # Widened fund pool: every fund in the profile, not only the holdout vintage
    # window — keeps positive density low enough that Hit@K is informative.
    fund_pool = funds["fund_id"].to_numpy()

    train_interactions = interactions[
        interactions["vintage_year"] < HOLDOUT_VINTAGE_START
    ]
    rng = np.random.default_rng(RANDOM_SEED)
    hard_subsets = _build_hard_subsets(
        lps, fund_pool, holdout, train_interactions, funds, rng,
    )

    # ── Scorer registry ──
    from backend.scorers.heuristic_v1 import HeuristicV1Scorer
    from backend.scorers.most_popular import MostPopularScorer

    random_scorer = _RandomScorer(seed=RANDOM_SEED, profile=profile)
    most_popular_scorer = MostPopularScorer(
        investors=investors, funds=funds, profile=profile,
        interactions=train_interactions,
    )
    heuristic_scorer = HeuristicV1Scorer(
        investors=investors, funds=funds, profile=profile,
    )

    # CosineTextScorer requires the frozen bge-large backbone. Skip when the
    # model / sentence-transformers is unavailable (CI, sandboxed tests) so
    # the ablation still produces a usable report on lean environments.
    cosine_text_scorer = None
    try:
        from backend.scorers.cosine_text import CosineTextScorer
        cosine_text_scorer = CosineTextScorer(
            investors=investors, funds=funds, profile=profile,
        )
    except Exception as exc:
        print(f"[ablation] cosine_text_scorer unavailable: {exc}", flush=True)

    experiments: list[ExperimentResult] = [
        _eval_scorer(random_scorer, "random_baseline", "random",
                     lps, fund_pool, holdout, hard_subsets),
        _eval_scorer(most_popular_scorer, "most_popular", "popularity",
                     lps, fund_pool, holdout, hard_subsets),
    ]
    if cosine_text_scorer is not None:
        experiments.append(
            _eval_scorer(cosine_text_scorer, "cosine_text", "cosine_text",
                         lps, fund_pool, holdout, hard_subsets)
        )
    experiments.append(
        _eval_scorer(heuristic_scorer, "heuristic_v1", "heuristic",
                     lps, fund_pool, holdout, hard_subsets)
    )

    lgbm_model = models_root / profile / "lgbm.txt"
    lgbm_scorer = None
    if lgbm_model.exists():
        from backend.scorers.lgbm import LgbmScorer
        lgbm_scorer = LgbmScorer.from_profile(
            profile, investors, funds, models_root=models_root,
        )
        experiments.append(
            _eval_scorer(lgbm_scorer, "lgbm_lambdarank", "lgbm",
                         lps, fund_pool, holdout, hard_subsets)
        )

    tt_root = models_root / profile / "tt_text"
    tt_ensemble = None
    if tt_root.exists() and any(
        d.is_dir() and d.name.startswith("seed") for d in tt_root.iterdir()
    ):
        from backend.scorers.ensemble import _load_tt_text_ensemble
        tt_ensemble = _load_tt_text_ensemble(profile, investors, funds, models_root)
        if tt_ensemble is not None:
            experiments.append(
                _eval_scorer(tt_ensemble, "tt_text_mean_ensemble", "tt_text",
                             lps, fund_pool, holdout, hard_subsets)
            )

    # Calibrated blend — active default. See D9 / D10 for weight rationale.
    from backend.scorers.ensemble import EnsembleScorer
    blend = EnsembleScorer.from_profile(
        profile, investors, funds, models_root=models_root,
        interactions=train_interactions,
    )
    if blend is not None and len(blend.members) >= 2:
        experiments.append(
            _eval_scorer(blend, "ensemble_blend_active", "ensemble",
                         lps, fund_pool, holdout, hard_subsets)
        )

    # Deltas and lifts vs. random baseline (the canonical null).
    base = experiments[0]
    rows = []
    for exp in experiments:
        rows.append({
            **asdict(exp),
            "delta_hit_at_10_vs_random": round(exp.hit_at_10 - base.hit_at_10, 4),
            "delta_ndcg_at_10_vs_random": round(exp.ndcg_at_10 - base.ndcg_at_10, 4),
            "delta_ndcg_at_100_vs_random": round(exp.ndcg_at_100 - base.ndcg_at_100, 4),
            "delta_map_at_100_vs_random": round(exp.map_at_100 - base.map_at_100, 4),
            "delta_recall_at_100_vs_random": round(exp.recall_at_100 - base.recall_at_100, 4),
            "delta_mrr_vs_random": round(exp.mrr - base.mrr, 4),
            "lift_ndcg_at_10_vs_random": round(_lift(exp.ndcg_at_10, base.ndcg_at_10), 3),
            "lift_ndcg_at_100_vs_random": round(_lift(exp.ndcg_at_100, base.ndcg_at_100), 3),
            "lift_map_at_100_vs_random": round(_lift(exp.map_at_100, base.map_at_100), 3),
        })

    # ── Cold-start fold (unchanged from the prior design modulo new metrics) ──
    cold_report: dict[str, Any] = {}
    if "gp_firm_name" in funds.columns:
        train_ix = train_interactions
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
            cold_fund_ids = {
                fid for fid in pos
                if str(gp_lookup.get(int(fid), "")).strip() not in train_gps
            }
            if cold_fund_ids:
                cold_holdout[int(lp)] = cold_fund_ids

        cold_lps = list(cold_holdout.keys())
        n_cold_per_lp = {int(lp): len(pos) for lp, pos in cold_holdout.items()}
        n_cold_total = sum(n_cold_per_lp.values())

        if n_cold_total == 0:
            cold_report = {"status": "insufficient_data", "n_cold_funds": 0}
        else:
            cold_rng = np.random.default_rng(RANDOM_SEED + 1)
            cold_hard_subsets = _build_hard_subsets(
                cold_lps, fund_pool, cold_holdout,
                train_interactions, funds, cold_rng,
            )
            cold_experiments: list[ExperimentResult] = [
                _eval_scorer(random_scorer, "random_baseline_cold", "random",
                             cold_lps, fund_pool, cold_holdout, cold_hard_subsets),
                _eval_scorer(most_popular_scorer, "most_popular_cold", "popularity",
                             cold_lps, fund_pool, cold_holdout, cold_hard_subsets),
            ]
            if cosine_text_scorer is not None:
                cold_experiments.append(
                    _eval_scorer(cosine_text_scorer, "cosine_text_cold", "cosine_text",
                                 cold_lps, fund_pool, cold_holdout, cold_hard_subsets)
                )
            cold_experiments.append(
                _eval_scorer(heuristic_scorer, "heuristic_v1_cold", "heuristic",
                             cold_lps, fund_pool, cold_holdout, cold_hard_subsets)
            )
            if lgbm_scorer is not None:
                cold_experiments.append(
                    _eval_scorer(lgbm_scorer, "lgbm_lambdarank_cold", "lgbm",
                                 cold_lps, fund_pool, cold_holdout, cold_hard_subsets)
                )
            if tt_ensemble is not None:
                cold_experiments.append(
                    _eval_scorer(tt_ensemble, "tt_text_mean_ensemble_cold", "tt_text",
                                 cold_lps, fund_pool, cold_holdout, cold_hard_subsets)
                )
            if blend is not None and len(blend.members) >= 2:
                cold_experiments.append(
                    _eval_scorer(blend, "ensemble_blend_cold", "ensemble",
                                 cold_lps, fund_pool, cold_holdout, cold_hard_subsets)
                )
            cold_base = cold_experiments[0]
            cold_rows = []
            for exp in cold_experiments:
                cold_rows.append({
                    **asdict(exp),
                    "delta_hit_at_10_vs_random": round(exp.hit_at_10 - cold_base.hit_at_10, 4),
                    "delta_ndcg_at_10_vs_random": round(exp.ndcg_at_10 - cold_base.ndcg_at_10, 4),
                    "delta_ndcg_at_100_vs_random": round(exp.ndcg_at_100 - cold_base.ndcg_at_100, 4),
                    "delta_mrr_vs_random": round(exp.mrr - cold_base.mrr, 4),
                    "lift_ndcg_at_10_vs_random": round(_lift(exp.ndcg_at_10, cold_base.ndcg_at_10), 3),
                    "lift_ndcg_at_100_vs_random": round(_lift(exp.ndcg_at_100, cold_base.ndcg_at_100), 3),
                })
            cold_report = {
                "status": "evaluated",
                "n_cold_funds": int(n_cold_total),
                "n_cold_funds_per_lp": n_cold_per_lp,
                "n_lps_evaluated": int(cold_base.n_evaluated_lps),
                "experiments": cold_rows,
            }
    else:
        cold_report = {
            "status": "insufficient_data",
            "n_cold_funds": 0,
            "reason": "funds.csv has no gp_firm_name column",
        }

    report = {
        "profile": profile,
        "holdout_vintage_start": HOLDOUT_VINTAGE_START,
        "n_lps_evaluated": base.n_evaluated_lps,
        "n_funds_in_pool": int(len(fund_pool)),
        "pool_mode": "all_funds_widened",
        "hard_neg_config": {
            "multiple": HARD_NEG_MULTIPLE,
            "min": HARD_NEG_MIN,
            "vintage_bandwidth": VINTAGE_BANDWIDTH,
        },
        "run_at": datetime.now(timezone.utc).isoformat(),
        "primary_metrics": ["ndcg_at_100", "map_at_100", "recall_at_100", "lift_ndcg_at_10_vs_random"],
        "experiments": rows,
        "cold_start": cold_report,
    }
    out_path = models_root / profile / "ablation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[ablation] wrote {out_path}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="public")
    ap.add_argument("--data-root", type=Path, default=Path("backend/data"))
    ap.add_argument("--models-root", type=Path, default=Path("backend/models"))
    args = ap.parse_args()
    report = run_ablation(args.profile, args.data_root, args.models_root)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
