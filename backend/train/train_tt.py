"""TwoTower-text training runner — Phase 3 spec.

Produces a 5-seed × 6-CPCV-fold = 30 instance ensemble under
`backend/models/<profile>/tt_text/seed{S}_fold{F}/`. Each instance ships:
  - artifact.pt     — TwoTowerTextNet state dict
  - isotonic.pkl    — IsotonicRegression calibrator fit on the fold's test split
  - card.json       — profile, version, struct feature names, hyper params,
                      fold metadata, training metrics

Text embeddings are computed once per profile (bge-large is a frozen
singleton) and cached at `backend/models/<profile>/tt_text/text_emb.pkl`.
Re-running the trainer reuses the cache unless the profile CSVs change,
so the full 30-instance sweep on our public dataset runs in a few minutes
on a 4070 Ti.

CPCV implementation (spec §7):
  - fund universe sorted by vintage_year, split into 8 quantile groups
  - each fold picks 2 test groups; the 1 group immediately adjacent on either
    side is embargoed (positives in embargoed groups are masked from training)
  - 6 deterministic (test_group_pair) selections used per spec
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression

from backend.scorers.two_tower_text import (
    TwoTowerTextNet,
    describe_fund,
    describe_lp,
    encode_texts,
    text_embedding_dim,
)


# ── Feature engineering ─────────────────────────────────────────────────────
# Keep feature indices aligned with explain-group names so tower ablation
# maps to UI buckets without a separate lookup.
_LP_STRUCT_FEATURES: list[tuple[str, str]] = [
    ("aum_log", "other"),
    ("bite_min_log", "size_fit"),
    ("bite_max_log", "size_fit"),
    ("bite_range_log", "size_fit"),
]
_FUND_STRUCT_FEATURES: list[tuple[str, str]] = [
    ("sequence_log", "gp_quality"),
    ("vintage_norm", "vintage_match"),
    ("target_size_log", "size_fit"),
    ("track_record_pct", "gp_quality"),
]


def _safe_log1p(x: Any) -> float:
    try:
        v = float(x)
        if np.isnan(v):
            return 0.0
        return float(np.log1p(max(0.0, v)))
    except (TypeError, ValueError):
        return 0.0


def _safe_float(v: Any, default: float = 0.0) -> float:
    """Coerce to float; treat NaN, None, non-numeric as `default`.

    NOTE: `value or default` is WRONG because `float('nan') or 0.0`
    returns `nan` (NaN is truthy in Python). Every call site that used
    that pattern was a latent NaN-propagation bug — they only fired once
    we added PSERS funds with null `gp_track_record_irr_percentile`."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if np.isnan(f):
        return default
    return f


def _lp_struct_row(row: pd.Series) -> np.ndarray:
    bite_min = _safe_float(row.get("typical_bite_min"))
    bite_max = _safe_float(row.get("typical_bite_max"))
    bite_range = max(0.0, bite_max - bite_min)
    return np.array([
        _safe_log1p(row.get("aum_usd_millions")),
        _safe_log1p(bite_min),
        _safe_log1p(bite_max),
        _safe_log1p(bite_range),
    ], dtype=np.float32)


def _fund_struct_row(row: pd.Series, vintage_min: int, vintage_max: int) -> np.ndarray:
    v = _safe_float(row.get("vintage_year"))
    span = max(1.0, float(vintage_max - vintage_min))
    vintage_norm = (v - vintage_min) / span if v > 0 else 0.0
    track = _safe_float(row.get("gp_track_record_irr_percentile"))
    return np.array([
        _safe_log1p(row.get("fund_sequence_number")),
        float(vintage_norm),
        _safe_log1p(row.get("target_size_usd_millions")),
        float(track),
    ], dtype=np.float32)


def _build_struct_lookups(
    investors: pd.DataFrame, funds: pd.DataFrame,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    vintage_min = int(funds["vintage_year"].min())
    vintage_max = int(funds["vintage_year"].max())
    lp = {int(r["investor_id"]): _lp_struct_row(r) for _, r in investors.iterrows()}
    fund = {int(r["fund_id"]): _fund_struct_row(r, vintage_min, vintage_max) for _, r in funds.iterrows()}
    return lp, fund


def _build_text_lookups(
    profile: str, investors: pd.DataFrame, funds: pd.DataFrame,
    cache_path: Path, force: bool = False,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Encode every LP + fund text once. Cached to disk keyed on profile +
    row counts so a CSV rebuild invalidates the cache."""
    cache_key = {
        "profile": profile,
        "n_investors": len(investors),
        "n_funds": len(funds),
        "encoder": "bge-large-en-v1.5",
    }
    if cache_path.exists() and not force:
        with open(cache_path, "rb") as fh:
            cached = pickle.load(fh)
        if cached.get("key") == cache_key:
            return cached["lp"], cached["fund"]

    lp_descriptions = [describe_lp(r) for _, r in investors.iterrows()]
    fund_descriptions = [describe_fund(r) for _, r in funds.iterrows()]

    print(f"[tt_text] encoding {len(lp_descriptions)} LP + {len(fund_descriptions)} fund descriptions...", flush=True)
    lp_embs = encode_texts(lp_descriptions)
    fund_embs = encode_texts(fund_descriptions)

    lp_lookup = {int(r["investor_id"]): lp_embs[i] for i, (_, r) in enumerate(investors.iterrows())}
    fund_lookup = {int(r["fund_id"]): fund_embs[i] for i, (_, r) in enumerate(funds.iterrows())}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump({"key": cache_key, "lp": lp_lookup, "fund": fund_lookup}, fh)
    return lp_lookup, fund_lookup


# ── CPCV folds ──────────────────────────────────────────────────────────────

def _assign_vintage_groups(
    funds: pd.DataFrame, n_groups: int = 8,
) -> dict[int, int]:
    """Map fund_id → group index [0..n_groups) using vintage quantiles."""
    vintages = funds["vintage_year"].astype(float)
    quantiles = np.linspace(0, 1, n_groups + 1)
    edges = np.quantile(vintages, quantiles)
    edges[0] -= 1
    edges[-1] += 1
    bins = np.digitize(vintages, edges[1:-1])
    return {int(fid): int(b) for fid, b in zip(funds["fund_id"], bins)}


def _make_cpcv_folds(
    n_groups: int, test_groups: int, n_folds: int, seed: int = 20260418,
) -> list[tuple[set[int], set[int]]]:
    """Return list of (test_group_set, embargo_group_set) per fold.

    Deterministic given seed. Picks a contiguous sweep of test-group pairs
    so consecutive folds cover different vintages; embargo = one group on
    each side of the test pair."""
    pairs = list(itertools.combinations(range(n_groups), test_groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(pairs)
    folds: list[tuple[set[int], set[int]]] = []
    for pair in pairs[:n_folds]:
        test = set(pair)
        embargo: set[int] = set()
        for g in pair:
            if g - 1 >= 0:
                embargo.add(g - 1)
            if g + 1 < n_groups:
                embargo.add(g + 1)
        embargo -= test
        folds.append((test, embargo))
    return folds


# ── Training loop ────────────────────────────────────────────────────────────

@dataclass
class FoldMetrics:
    train_loss: float
    val_loss: float
    val_auc: float
    n_train: int
    n_val: int


def _sample_negatives(
    rng: np.random.Generator, lp_id: int, positives: set[int],
    fund_pool: np.ndarray, k: int,
) -> np.ndarray:
    """Sample k fund ids the LP did not commit to, uniformly without replacement
    where possible."""
    candidates = np.setdiff1d(fund_pool, list(positives), assume_unique=False)
    if candidates.size == 0:
        return np.zeros(0, dtype=np.int64)
    replace = candidates.size < k
    return rng.choice(candidates, size=k, replace=replace)


def _build_pairs(
    positives: pd.DataFrame, fund_pool: np.ndarray, rng: np.random.Generator,
    neg_per_pos: int = 4,
) -> pd.DataFrame:
    """Return a (investor_id, fund_id, label) frame with sampled negatives."""
    pos = positives[["investor_id", "fund_id"]].copy()
    pos["label"] = 1.0
    neg_rows: list[dict[str, Any]] = []
    for lp_id, g in pos.groupby("investor_id"):
        pos_set = set(int(x) for x in g["fund_id"])
        neg = _sample_negatives(rng, int(lp_id), pos_set, fund_pool, neg_per_pos * len(g))
        for fid in neg:
            neg_rows.append({"investor_id": int(lp_id), "fund_id": int(fid), "label": 0.0})
    if neg_rows:
        return pd.concat([pos, pd.DataFrame(neg_rows)], ignore_index=True)
    return pos


def _train_one(
    net: TwoTowerTextNet,
    train_pairs: pd.DataFrame,
    val_pairs: pd.DataFrame,
    lp_struct: dict[int, np.ndarray],
    fund_struct: dict[int, np.ndarray],
    lp_text: dict[int, np.ndarray],
    fund_text: dict[int, np.ndarray],
    device: str,
    epochs: int, batch_size: int, lr: float,
    weight_decay: float, label_smoothing: float, patience: int,
    amp: bool = False,
    loss_type: str = "bce",
) -> FoldMetrics:
    """loss_type ∈ {"bce", "sampled_softmax"}. BCE is the default (D1 fallback);
    sampled_softmax restores the spec'd in-batch contrastive loss — safe once
    distinct-LPs-per-batch ≥ ~50 (otherwise the softmax degenerates to an
    LP-base-rate classifier). See docs/superpowers/specs/deviations.md D1."""
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    bce = torch.nn.BCEWithLogitsLoss()
    # BF16 autocast on CUDA — has FP32's exponent range so no GradScaler needed.
    # No-op on CPU. Opt-in only; preserves previous FP32 default behavior.
    use_amp = bool(amp) and device.startswith("cuda")
    # Temperature-equivalent. BCE path uses 5.0 (cosine in [-1,1] × 5 → [-5,5]
    # logits — wide enough for BCE's per-pair signal). Softmax needs a sharper
    # distribution to counter the log(N) denominator dilution, so use 20.0
    # (CLIP-style 1/τ ≈ 14; we use 20 for the same order of magnitude).
    _LOGIT_SCALE = 20.0 if loss_type == "sampled_softmax" else 5.0
    # sampled_softmax uses only positives (in-batch negatives); filter upfront.
    if loss_type == "sampled_softmax":
        train_pairs = train_pairs[train_pairs["label"] == 1.0].reset_index(drop=True)
        val_positives = val_pairs[val_pairs["label"] == 1.0].reset_index(drop=True)
    else:
        val_positives = None

    def _tensors(df: pd.DataFrame) -> tuple[torch.Tensor, ...]:
        lps = df["investor_id"].to_numpy()
        funds = df["fund_id"].to_numpy()
        lp_s = np.stack([lp_struct[int(x)] for x in lps])
        lp_t = np.stack([lp_text[int(x)] for x in lps])
        f_s = np.stack([fund_struct[int(x)] for x in funds])
        f_t = np.stack([fund_text[int(x)] for x in funds])
        y = df["label"].to_numpy().astype(np.float32)
        y_smoothed = y * (1.0 - label_smoothing) + 0.5 * label_smoothing
        return (
            torch.from_numpy(lp_s).float().to(device),
            torch.from_numpy(lp_t).float().to(device),
            torch.from_numpy(f_s).float().to(device),
            torch.from_numpy(f_t).float().to(device),
            torch.from_numpy(y_smoothed).float().to(device),
        )

    val_tensors = _tensors(val_pairs)
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    wait = 0
    last_train_loss = 0.0
    last_val_loss = 0.0
    last_val_auc = 0.0

    for epoch in range(epochs):
        net.train()
        shuffled = train_pairs.sample(frac=1.0, random_state=epoch).reset_index(drop=True)
        running = 0.0
        n_batches = 0
        for start in range(0, len(shuffled), batch_size):
            batch = shuffled.iloc[start:start + batch_size]
            # Skip tail-batches of size 1 in softmax mode (cross_entropy on a
            # 1x1 matrix is trivially zero-loss).
            if loss_type == "sampled_softmax" and len(batch) < 2:
                continue
            lp_s, lp_t, f_s, f_t, y = _tensors(batch)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                if loss_type == "sampled_softmax":
                    lp_proj = net.embed_lp(lp_s, lp_t)       # (N, D), L2-normalized
                    fund_proj = net.embed_fund(f_s, f_t)     # (N, D), L2-normalized
                    # Similarity matrix: sim[i, j] = LP_i · fund_j. Diagonal
                    # is the true positive; off-diagonal are in-batch negatives.
                    logits = (lp_proj @ fund_proj.T) * _LOGIT_SCALE
                    # False-negative masking: when LP_i appears in row i and
                    # also in some row j, cell (i, j) would treat a VALID
                    # positive (LP_i × fund_j) as a negative. Mask it to -inf
                    # so softmax denominator ignores it. The diagonal stays
                    # live so the true positive gets pulled up.
                    lp_ids_t = torch.from_numpy(
                        batch["investor_id"].to_numpy()
                    ).to(logits.device)
                    n = logits.size(0)
                    same_lp = lp_ids_t.unsqueeze(0) == lp_ids_t.unsqueeze(1)
                    off_diag = ~torch.eye(n, dtype=torch.bool, device=logits.device)
                    logits = logits.masked_fill(same_lp & off_diag, float("-inf"))
                    targets = torch.arange(n, device=logits.device)
                    loss = torch.nn.functional.cross_entropy(logits, targets)
                else:
                    logits = net(lp_s, lp_t, f_s, f_t) * _LOGIT_SCALE
                    loss = bce(logits, y)
            loss.backward()
            opt.step()
            running += float(loss.item())
            n_batches += 1
        last_train_loss = running / max(1, n_batches)

        net.eval()
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                # Per-pair similarity over the full val frame — used for AUC
                # regardless of loss_type. Pairs include positives + negatives.
                logits = net(*val_tensors[:4]) * _LOGIT_SCALE
                if loss_type == "sampled_softmax" and val_positives is not None and len(val_positives) >= 2:
                    # Sampled-softmax val loss: cross-entropy over a single
                    # batch of val positives (diagonal-target similarity).
                    vp_lp_s, vp_lp_t, vp_f_s, vp_f_t, _ = _tensors(val_positives)
                    vp_lp = net.embed_lp(vp_lp_s, vp_lp_t)
                    vp_f = net.embed_fund(vp_f_s, vp_f_t)
                    vp_sim = (vp_lp @ vp_f.T) * _LOGIT_SCALE
                    vp_targets = torch.arange(vp_sim.size(0), device=vp_sim.device)
                    val_loss = float(torch.nn.functional.cross_entropy(vp_sim, vp_targets).item())
                else:
                    val_loss = float(bce(logits, val_tensors[4]).item())
            scores = torch.sigmoid(logits.float()).detach().cpu().numpy()
        y_val = val_pairs["label"].to_numpy()
        val_auc = _fast_auc(y_val, scores)
        last_val_loss, last_val_auc = val_loss, val_auc

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
    return FoldMetrics(
        train_loss=last_train_loss, val_loss=last_val_loss,
        val_auc=last_val_auc,
        n_train=len(train_pairs), n_val=len(val_pairs),
    )


def _fast_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels).astype(np.float32)
    scores = np.asarray(scores).astype(np.float32)
    if labels.sum() == 0 or labels.sum() == len(labels):
        return 0.5
    order = np.argsort(-scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(labels))
    pos = labels.sum()
    neg = len(labels) - pos
    pos_rank_sum = ranks[labels == 1].sum()
    auc = 1.0 - (pos_rank_sum - pos * (pos - 1) / 2) / (pos * neg)
    return float(auc)


# ── Orchestration ────────────────────────────────────────────────────────────

def train_ensemble(
    profile: str, data_root: Path, models_root: Path,
    seeds: tuple[int, ...] = (42, 137, 314, 271, 619),
    n_groups: int = 8, n_folds: int = 6, test_groups: int = 2,
    epochs: int = 20, batch_size: int = 256, lr: float = 1e-3,
    weight_decay: float = 1e-4, label_smoothing: float = 0.05,
    patience: int = 5, device: str | None = None,
    amp: bool = False,
    loss_type: str = "bce",
) -> None:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    out_root = models_root / profile / "tt_text"
    out_root.mkdir(parents=True, exist_ok=True)

    data_dir = data_root / profile
    investors = pd.read_csv(data_dir / "investors.csv")
    funds = pd.read_csv(data_dir / "funds.csv")
    interactions = pd.read_csv(data_dir / "interactions.csv")

    lp_struct, fund_struct = _build_struct_lookups(investors, funds)
    cache_path = out_root / "text_emb.pkl"
    lp_text, fund_text = _build_text_lookups(profile, investors, funds, cache_path)

    group_map = _assign_vintage_groups(funds, n_groups=n_groups)
    folds = _make_cpcv_folds(n_groups=n_groups, test_groups=test_groups, n_folds=n_folds)
    fund_ids_all = funds["fund_id"].astype(int).to_numpy()

    print(
        f"[tt_text] profile={profile} seeds={seeds} folds={n_folds} "
        f"device={device} batch_size={batch_size} amp={amp}",
        flush=True,
    )
    for seed in seeds:
        for fold_idx, (test_groups_set, embargo_set) in enumerate(folds):
            rng = np.random.default_rng(seed * 1000 + fold_idx)
            torch.manual_seed(seed * 1000 + fold_idx)

            train_pos = interactions[
                ~interactions["fund_id"].map(group_map).isin(test_groups_set | embargo_set)
            ]
            val_pos = interactions[
                interactions["fund_id"].map(group_map).isin(test_groups_set)
            ]
            # fund pool for negatives within the fold's train vs val split
            train_pool = np.array(
                [fid for fid in fund_ids_all if group_map.get(fid) not in test_groups_set | embargo_set],
                dtype=np.int64,
            )
            val_pool = np.array(
                [fid for fid in fund_ids_all if group_map.get(fid) in test_groups_set],
                dtype=np.int64,
            )
            if len(train_pos) == 0 or len(val_pos) == 0 or len(train_pool) == 0 or len(val_pool) == 0:
                print(f"[tt_text] skipping seed={seed} fold={fold_idx} (empty split)", flush=True)
                continue

            train_pairs = _build_pairs(train_pos, train_pool, rng, neg_per_pos=4)
            val_pairs = _build_pairs(val_pos, val_pool, rng, neg_per_pos=4)

            net = TwoTowerTextNet(struct_feat_dim=len(_LP_STRUCT_FEATURES))
            metrics = _train_one(
                net, train_pairs, val_pairs,
                lp_struct, fund_struct, lp_text, fund_text, device,
                epochs=epochs, batch_size=batch_size, lr=lr,
                weight_decay=weight_decay, label_smoothing=label_smoothing,
                patience=patience, amp=amp, loss_type=loss_type,
            )

            # Isotonic calibration on val set
            net.eval()
            with torch.no_grad():
                lps = val_pairs["investor_id"].to_numpy()
                fids = val_pairs["fund_id"].to_numpy()
                lp_s = torch.from_numpy(np.stack([lp_struct[int(x)] for x in lps])).float().to(device)
                lp_t = torch.from_numpy(np.stack([lp_text[int(x)] for x in lps])).float().to(device)
                f_s = torch.from_numpy(np.stack([fund_struct[int(x)] for x in fids])).float().to(device)
                f_t = torch.from_numpy(np.stack([fund_text[int(x)] for x in fids])).float().to(device)
                raw = net(lp_s, lp_t, f_s, f_t).detach().cpu().numpy()
            iso = IsotonicRegression(out_of_bounds="clip").fit(raw, val_pairs["label"].to_numpy())

            # Persist
            fold_dir = out_root / f"seed{seed}_fold{fold_idx}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()},
                       fold_dir / "artifact.pt")
            with open(fold_dir / "isotonic.pkl", "wb") as fh:
                pickle.dump(iso, fh)
            card = {
                "profile": profile,
                "version": f"v1.0.0-seed{seed}-fold{fold_idx}",
                "scorer_family": "tt_text",
                "trained_at": datetime.now(timezone.utc).isoformat(),
                "struct_feat_dim": len(_LP_STRUCT_FEATURES),
                "text_dim": text_embedding_dim(),
                "proj_dim": 64, "hidden_dim": 128, "output_dim": 64, "dropout": 0.3,
                "lp_struct_features": [name for name, _ in _LP_STRUCT_FEATURES],
                "fund_struct_features": [name for name, _ in _FUND_STRUCT_FEATURES],
                "struct_feature_groups_lp": [g for _, g in _LP_STRUCT_FEATURES],
                "struct_feature_groups_fund": [g for _, g in _FUND_STRUCT_FEATURES],
                "cpcv": {"fold": fold_idx, "seed": seed, "n_groups": n_groups,
                          "test_groups": sorted(test_groups_set), "embargo": sorted(embargo_set)},
                "training": {"epochs": epochs, "batch_size": batch_size, "lr": lr,
                              "weight_decay": weight_decay, "label_smoothing": label_smoothing,
                              "patience": patience, "amp": amp},
                "metrics": asdict(metrics),
            }
            (fold_dir / "card.json").write_text(json.dumps(card, indent=2))
            print(f"[tt_text] seed={seed} fold={fold_idx}  "
                  f"n_train={metrics.n_train} n_val={metrics.n_val}  "
                  f"train_loss={metrics.train_loss:.4f}  val_loss={metrics.val_loss:.4f}  "
                  f"val_auc={metrics.val_auc:.3f}", flush=True)

    # Pin the current ensemble pointer
    current = [d.name for d in sorted(out_root.iterdir())
               if d.is_dir() and d.name.startswith("seed")]
    (out_root / "current").write_text("\n".join(current) + "\n")
    print(f"[tt_text] wrote current pointer with {len(current)} instances", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="public")
    ap.add_argument("--data-root", type=Path, default=Path("backend/data"))
    ap.add_argument("--models-root", type=Path, default=Path("backend/models"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 314, 271, 619])
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument(
        "--batch-size", type=int, default=256,
        help="per-step mini-batch size; raise for H100/A100 (e.g. 1024-2048).",
    )
    ap.add_argument(
        "--lr", type=float, default=1e-3,
        help="AdamW learning rate. Scale ~linearly with batch size (256->1e-3, 1024->4e-3).",
    )
    ap.add_argument(
        "--amp", action="store_true",
        help="enable BF16 autocast on CUDA (H100/A100 native; no GradScaler needed).",
    )
    ap.add_argument(
        "--loss", choices=("bce", "sampled_softmax"), default="bce",
        help=(
            "Training loss. bce (default, D1 fallback) = pointwise BCE on "
            "positives + 4 random negatives per positive. sampled_softmax "
            "(spec-original) = in-batch cross-entropy over the NxN LP-fund "
            "similarity matrix. Only safe when distinct-LPs-per-batch is "
            "large enough that in-batch negatives are informative "
            "(rule-of-thumb: >= 50 distinct LPs)."
        ),
    )
    args = ap.parse_args()
    train_ensemble(
        profile=args.profile, data_root=args.data_root, models_root=args.models_root,
        seeds=tuple(args.seeds), n_folds=args.folds, epochs=args.epochs, device=args.device,
        batch_size=args.batch_size, lr=args.lr, amp=args.amp,
        loss_type=args.loss,
    )


if __name__ == "__main__":
    main()
