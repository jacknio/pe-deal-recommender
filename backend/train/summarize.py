"""Produce `backend/models/training_summary.json` from on-disk artifacts.

Rolls up the per-(seed, fold) `tt_text/*/card.json` files, the single
`lgbm_meta.json`, and the latest `ablation.json` into one summary that
the BFF's `/api/training-summary` endpoint serves. All paths are stored
RELATIVE to the repo root so the artifact is portable across machines
(the prior legacy summary leaked `/Users/haofeng/...` absolute paths).

Run:
    python -m backend.train.summarize --profile public
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _collect_tt_cards(tt_root: Path) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    if not tt_root.exists():
        return cards
    for sub in sorted(tt_root.iterdir()):
        if not sub.is_dir() or not sub.name.startswith("seed"):
            continue
        card = _read_json(sub / "card.json")
        if card is None:
            continue
        card["_dir"] = sub.name
        cards.append(card)
    return cards


def _tt_rollup(cards: list[dict[str, Any]]) -> dict[str, Any]:
    if not cards:
        return {
            "n_instances": 0,
            "best_val_loss": None,
            "median_val_loss": None,
            "median_val_auc": None,
            "epochs_per_instance": None,
            "n_train_median": None,
            "n_val_median": None,
            "members": [],
        }
    val_losses = [c.get("metrics", {}).get("val_loss") for c in cards]
    val_aucs = [c.get("metrics", {}).get("val_auc") for c in cards]
    n_trains = [c.get("metrics", {}).get("n_train") for c in cards]
    n_vals = [c.get("metrics", {}).get("n_val") for c in cards]
    epochs = [c.get("training", {}).get("epochs") for c in cards]
    val_losses = [v for v in val_losses if isinstance(v, (int, float))]
    val_aucs = [v for v in val_aucs if isinstance(v, (int, float))]
    n_trains = [v for v in n_trains if isinstance(v, (int, float))]
    n_vals = [v for v in n_vals if isinstance(v, (int, float))]
    epochs_clean = [v for v in epochs if isinstance(v, (int, float))]
    epochs_per_instance = None
    if epochs_clean:
        unique_epochs = set(int(v) for v in epochs_clean)
        epochs_per_instance = (
            int(unique_epochs.pop()) if len(unique_epochs) == 1 else sorted(unique_epochs)
        )
    return {
        "n_instances": len(cards),
        "best_val_loss": float(min(val_losses)) if val_losses else None,
        "median_val_loss": float(np.median(val_losses)) if val_losses else None,
        "median_val_auc": float(np.median(val_aucs)) if val_aucs else None,
        "epochs_per_instance": epochs_per_instance,
        "n_train_median": int(np.median(n_trains)) if n_trains else None,
        "n_val_median": int(np.median(n_vals)) if n_vals else None,
        "members": [
            {
                "dir": c.get("_dir"),
                "val_loss": c.get("metrics", {}).get("val_loss"),
                "val_auc": c.get("metrics", {}).get("val_auc"),
            }
            for c in cards
        ],
    }


def _lgbm_rollup(meta: dict[str, Any] | None) -> dict[str, Any]:
    if meta is None:
        return {
            "version": None,
            "trained_at": None,
            "val_ndcg_at_5": None,
            "val_ndcg_at_10": None,
            "val_mrr": None,
            "hit_at_10": None,
            "n_train": None,
            "n_val": None,
            "features": [],
        }
    metrics = meta.get("metrics", {})
    return {
        "version": meta.get("version"),
        "trained_at": meta.get("trained_at"),
        "val_ndcg_at_5": metrics.get("val_ndcg_at_5"),
        "val_ndcg_at_10": metrics.get("val_ndcg_at_10"),
        "val_mrr": metrics.get("val_mrr"),
        "hit_at_10": metrics.get("hit_at_10"),
        "n_train": metrics.get("n_train"),
        "n_val": metrics.get("n_val"),
        "features": list(meta.get("feature_columns", [])),
    }


def _ablation_rollup(ablation: dict[str, Any] | None) -> dict[str, Any]:
    if ablation is None:
        return {"run_at": None, "n_lps_evaluated": None, "scorers": {}}
    scorers: dict[str, dict[str, Any]] = {}
    for exp in ablation.get("experiments", []):
        name = exp.get("name")
        if not name:
            continue
        scorers[name] = {
            "ndcg_at_10": exp.get("ndcg_at_10"),
            "hit_at_10": exp.get("hit_at_10"),
            "mrr": exp.get("mrr"),
            "ndcg_at_100": exp.get("ndcg_at_100"),
            "map_at_100": exp.get("map_at_100"),
            "recall_at_100": exp.get("recall_at_100"),
            "lift_ndcg_at_10_vs_random": exp.get("lift_ndcg_at_10_vs_random"),
        }
    return {
        "run_at": ablation.get("run_at"),
        "n_lps_evaluated": ablation.get("n_lps_evaluated"),
        "n_funds_in_pool": ablation.get("n_funds_in_pool"),
        "scorers": scorers,
    }


def summarize(profile: str, models_root: Path) -> dict[str, Any]:
    profile_root = models_root / profile
    tt_root = profile_root / "tt_text"
    lgbm_meta_path = profile_root / "lgbm_meta.json"
    ablation_path = profile_root / "ablation.json"

    cards = _collect_tt_cards(tt_root)
    lgbm_meta = _read_json(lgbm_meta_path)
    ablation = _read_json(ablation_path)

    tt_block = _tt_rollup(cards)
    tt_block["relative_root"] = str(
        tt_root.relative_to(models_root.parent)
    ) if tt_root.exists() else None

    lgbm_block = _lgbm_rollup(lgbm_meta)
    lgbm_block["relative_model_path"] = str(
        (profile_root / "lgbm.txt").relative_to(models_root.parent)
    ) if (profile_root / "lgbm.txt").exists() else None

    summary = {
        "profile": profile,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "tt_text": tt_block,
        "lgbm": lgbm_block,
        "ablation_baselines": _ablation_rollup(ablation),
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="public")
    ap.add_argument("--models-root", type=Path, default=Path("backend/models"))
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path (defaults to <models_root>/training_summary.json).",
    )
    args = ap.parse_args()

    summary = summarize(args.profile, args.models_root)
    out_path = args.out or (args.models_root / "training_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[summarize] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
