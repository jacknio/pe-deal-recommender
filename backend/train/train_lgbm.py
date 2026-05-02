"""Train a LightGBM ranker on a Profile Contract v1 dataset.

Reads investors.csv / funds.csv / interactions.csv from
`backend/data/<profile>/` and writes to `backend/models/<profile>/`:
  - lgbm.txt          — LightGBM booster text dump
  - lgbm_meta.json    — feature columns, categorical indices, label encoders,
                        holdout metrics, training metadata
  - lgbm_artifacts.pkl — fitted OrdinalEncoder-like dicts for each categorical,
                         global mean commitment size, etc.

The task is framed as pairwise fund ranking per LP. For each positive
(interaction) we sample `NEG_PER_POS` negative funds the LP did not commit
to. Lambdarank groups = one group per LP. Holdout is by vintage year so we
never train on funds whose vintage is in the validation window.

Why pairwise / lambdarank instead of pointwise binary:
- With only a handful of LPs, pointwise logit overfits to per-LP base rates
- LambdaRank directly optimizes the ranking metric we care about (NDCG@k)
- Gives a well-behaved numeric score for downstream calibration

Feature construction is delegated to `backend.scorers._lgbm_features` so
the training path and `LgbmScorer.score_pairs` produce byte-identical
rows (enforced by `tests/test_lgbm_inference_parity.py`).
"""
from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from backend.scorers._lgbm_features import (
    build_features,
    feature_cols as _canonical_feature_cols,
    fit_encoders_from_raw,
    fund_cat_cols,
    lp_cat_cols,
)

NEG_PER_POS = 5
SEED = 42
HOLDOUT_VINTAGE_START = 2023  # funds vintage >= this → holdout


@dataclass
class TrainMetrics:
    n_train: int
    n_val: int
    val_ndcg_at_5: float
    val_ndcg_at_10: float
    val_mrr: float
    hit_at_10: float


def _sample_negatives(
    positives: pd.DataFrame,
    all_fund_ids: np.ndarray,
    rng: np.random.Generator,
    exclude_per_lp: dict[int, set[int]] | None = None,
) -> pd.DataFrame:
    """For each positive (LP, fund), sample NEG_PER_POS negatives from the
    LP's universe of non-committed funds.

    `exclude_per_lp`, if given, overrides the per-LP positive set used to
    filter candidates — pass the union of train + val positives here to
    prevent train negatives from colliding with val positives for the
    same LP (which would be label leakage).

    Returns a DataFrame of (investor_id, fund_id, label) rows."""
    frames = []
    for lp_id, lp_df in positives.groupby("investor_id"):
        if exclude_per_lp is not None:
            pos_funds = exclude_per_lp.get(int(lp_id), set())
        else:
            pos_funds = set(lp_df["fund_id"].tolist())
        candidates = np.setdiff1d(all_fund_ids, list(pos_funds), assume_unique=False)
        if candidates.size == 0:
            continue
        n_neg = len(lp_df) * NEG_PER_POS
        # Sample with replacement if the negative pool is smaller than needed
        replace = candidates.size < n_neg
        neg_fund_ids = rng.choice(candidates, size=n_neg, replace=replace)
        frames.append(pd.DataFrame({
            "investor_id": lp_id,
            "fund_id": neg_fund_ids,
            "label": 0,
        }))
    if not frames:
        return pd.DataFrame(columns=["investor_id", "fund_id", "label"])
    return pd.concat(frames, ignore_index=True)


def _ndcg_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Binary-relevance NDCG@k for a single LP's ranking."""
    order = np.argsort(-scores)[:k]
    ranked = labels[order]
    gains = (2 ** ranked - 1) / np.log2(np.arange(len(ranked)) + 2)
    dcg = gains.sum()
    ideal_ranked = np.sort(labels)[::-1][:k]
    ideal_gains = (2 ** ideal_ranked - 1) / np.log2(np.arange(len(ideal_ranked)) + 2)
    idcg = ideal_gains.sum()
    return float(dcg / idcg) if idcg > 0 else 0.0


def _mrr(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores)
    for rank, idx in enumerate(order, start=1):
        if labels[idx] > 0:
            return 1.0 / rank
    return 0.0


def _hit_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    order = np.argsort(-scores)[:k]
    return 1.0 if labels[order].sum() > 0 else 0.0


def train_profile(
    profile: str,
    data_root: Path,
    models_root: Path,
    balance_lps: bool = False,
) -> TrainMetrics:
    rng = np.random.default_rng(SEED)
    data_dir = data_root / profile
    out_dir = models_root / profile
    out_dir.mkdir(parents=True, exist_ok=True)

    investors = pd.read_csv(data_dir / "investors.csv")
    funds = pd.read_csv(data_dir / "funds.csv")
    interactions = pd.read_csv(data_dir / "interactions.csv")

    # Attach vintage_year to every interaction via fund lookup for holdout split
    interactions = interactions.merge(
        funds[["fund_id", "vintage_year"]], on="fund_id", how="left",
    )

    # Per-LP random 80/20 split on ALL positives (vintages span freely).
    #
    # The legacy vintage-based split (train<2023 / val>=2023) was
    # doubly-wrong:
    #   (1) the booster never saw 2023+ funds as positives during
    #       training — at inference time it systematically ranked them
    #       below familiar pre-2023 funds, flushing ablation NDCG@10 to 0;
    #   (2) pairing this with a vintage-bounded negative pool also
    #       forbade cross-vintage ranking pairs — so even the notion
    #       "2023 positive > 2015 unrelated" was never a learnable
    #       comparison.
    # The ablation task IS "rank 2023+ positives above all funds for this
    # LP" — so training must expose that exact shape of ranking pair.
    # Per-LP random 20% holdout preserves a clean eval split (no LP has
    # all its interactions in train) while letting the training set span
    # all vintages on both sides of the label.
    all_pos = interactions[["investor_id", "fund_id"]].copy()
    all_pos["label"] = 1
    # Deterministic per-LP shuffle + 80/20 split
    val_mask = np.zeros(len(all_pos), dtype=bool)
    split_rng = np.random.default_rng(SEED + 1)
    for lp_id, idx in all_pos.groupby("investor_id").groups.items():
        idx_arr = np.asarray(list(idx))
        if len(idx_arr) < 2:
            # LPs with only 1 interaction can't be split — keep in train.
            continue
        split_rng.shuffle(idx_arr)
        n_val = max(1, int(round(0.2 * len(idx_arr))))
        val_mask[idx_arr[:n_val]] = True
    train_pos = all_pos[~val_mask].copy()
    val_pos = all_pos[val_mask].copy()

    # Negative pool spans ALL vintages on both sides so the booster sees
    # cross-vintage ranking pairs — the ablation pool is the full 1,962
    # funds and training must expose that shape.
    all_fund_pool = funds["fund_id"].to_numpy()

    # Union of train + val positives per LP — used to stop `_sample_negatives`
    # from drawing a val positive as a train negative for the same LP
    # (which would be label leakage in a per-LP split).
    exclude_per_lp: dict[int, set[int]] = {}
    for lp_id, grp in all_pos.groupby("investor_id"):
        exclude_per_lp[int(lp_id)] = set(int(x) for x in grp["fund_id"].tolist())

    train_neg = _sample_negatives(train_pos, all_fund_pool, rng, exclude_per_lp)
    val_neg = _sample_negatives(val_pos, all_fund_pool, rng, exclude_per_lp)

    train_pairs = pd.concat([train_pos, train_neg], ignore_index=True)
    val_pairs = pd.concat([val_pos, val_neg], ignore_index=True)

    # Fit encoders on the RAW investors / funds CSVs, not a train-time join.
    # Rationale in `_lgbm_features.fit_encoders_from_raw`.
    encoders = fit_encoders_from_raw(investors, funds)

    train_df = build_features(train_pairs, investors, funds, encoders)
    val_df = build_features(val_pairs, investors, funds, encoders)

    feat_cols = [c for c in _canonical_feature_cols() if c in train_df.columns]
    cat_feat = [c for c in lp_cat_cols() + fund_cat_cols() if c in feat_cols]

    # LambdaRank requires group sizes: how many rows per LP for this split.
    train_df = train_df.sort_values("investor_id").reset_index(drop=True)
    val_df = val_df.sort_values("investor_id").reset_index(drop=True)
    train_group = train_df.groupby("investor_id").size().to_numpy()
    val_group = val_df.groupby("investor_id").size().to_numpy()

    # Per-row sample weights inversely proportional to their LP's row count.
    # When a new LP (e.g. PSERS with 37 rows) lands in a dataset dominated
    # by LPs with 200+ rows, an unweighted lambdarank collapses its
    # contribution into noise — the model optimizes for the majority LPs
    # and everyone's NDCG drifts. Weighting by sqrt(median/n) softens the
    # disparity (a 10× gap becomes a 3.16× weight, not 10×) and preserves
    # the majority LPs' signal without drowning the smaller ones.
    train_weight: np.ndarray | None = None
    if balance_lps:
        lp_counts = train_df.groupby("investor_id").size()
        median_rows = float(lp_counts.median())
        # sqrt-scaled inverse frequency, with a generous cap so a hypothetical
        # 1-row LP doesn't produce a 20× weight.
        per_lp_weight = (median_rows / lp_counts.astype(float)).pow(0.5).clip(upper=3.0)
        train_weight = train_df["investor_id"].map(per_lp_weight).to_numpy()

    train_ds = lgb.Dataset(
        train_df[feat_cols], label=train_df["label"],
        group=train_group, categorical_feature=cat_feat,
        weight=train_weight,
    )
    val_ds = lgb.Dataset(
        val_df[feat_cols], label=val_df["label"],
        group=val_group, categorical_feature=cat_feat, reference=train_ds,
    )

    params = {
        "objective": "lambdarank",
        "metric": ["ndcg"],
        "ndcg_eval_at": [5, 10],
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 5,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 5,
        "lambdarank_truncation_level": 10,
        "verbose": -1,
        "seed": SEED,
    }

    booster = lgb.train(
        params,
        train_ds,
        num_boost_round=300,
        valid_sets=[val_ds],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(25), lgb.log_evaluation(period=50)],
    )

    # Per-LP holdout metrics
    val_scores = booster.predict(val_df[feat_cols])
    ndcg5s, ndcg10s, mrrs, hit10s = [], [], [], []
    for _, grp in val_df.assign(_score=val_scores).groupby("investor_id"):
        y = grp["label"].to_numpy()
        s = grp["_score"].to_numpy()
        if y.sum() == 0:
            continue
        ndcg5s.append(_ndcg_at_k(y, s, 5))
        ndcg10s.append(_ndcg_at_k(y, s, 10))
        mrrs.append(_mrr(y, s))
        hit10s.append(_hit_at_k(y, s, 10))

    metrics = TrainMetrics(
        n_train=len(train_df),
        n_val=len(val_df),
        val_ndcg_at_5=float(np.mean(ndcg5s)) if ndcg5s else 0.0,
        val_ndcg_at_10=float(np.mean(ndcg10s)) if ndcg10s else 0.0,
        val_mrr=float(np.mean(mrrs)) if mrrs else 0.0,
        hit_at_10=float(np.mean(hit10s)) if hit10s else 0.0,
    )

    # Persist
    booster.save_model(str(out_dir / "lgbm.txt"))
    (out_dir / "lgbm_meta.json").write_text(json.dumps({
        "profile": profile,
        "version": "v0.2-lgbm-lambdarank",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "feature_columns": feat_cols,
        "categorical_features": cat_feat,
        "split_strategy": "per_lp_random_80_20",
        "holdout_vintage_start": HOLDOUT_VINTAGE_START,  # retained for
        # downstream ablation (still uses 2023+ as the retrieval holdout)
        "neg_per_pos": NEG_PER_POS,
        "seed": SEED,
        "balance_lps": bool(balance_lps),
        "metrics": asdict(metrics),
    }, indent=2))
    with open(out_dir / "lgbm_artifacts.pkl", "wb") as fh:
        pickle.dump({"encoders": encoders}, fh)

    print(f"[train] profile={profile} saved to {out_dir}", flush=True)
    print(f"[train] {metrics}", flush=True)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["public", "private", "synthetic"], default="public")
    ap.add_argument("--data-root", type=Path, default=Path("backend/data"))
    ap.add_argument("--models-root", type=Path, default=Path("backend/models"))
    ap.add_argument(
        "--balance-lps", action="store_true",
        help=(
            "enable sqrt-inverse LP weight balancing to protect minority-LP "
            "recommendations. Trades NDCG on dominant LPs (CalPERS / NYSCRF / "
            "Florida SBA) for MRR + hit@10 on small ones (PSERS, ISIF). Default OFF."
        ),
    )
    args = ap.parse_args()
    train_profile(
        args.profile, args.data_root, args.models_root,
        balance_lps=args.balance_lps,
    )


if __name__ == "__main__":
    main()
