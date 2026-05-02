"""Explanation aggregator — maps per-feature contributions (SHAP, ablation)
into the 7 display groups used by the UI.

The group config at `configs/explain_groups.yaml` is the single source of
truth for both group names/colors (loaded by the web layer) and per-feature
membership (loaded here). When adding new model features, update the config
rather than hardcoding group membership in scorer code.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml


_CONFIG_PATH = Path("configs/explain_groups.yaml")


@lru_cache(maxsize=1)
def load_explain_groups(config_path: str | None = None) -> dict[str, list[str]]:
    path = Path(config_path) if config_path else _CONFIG_PATH
    config = yaml.safe_load(path.read_text()) or {}
    groups = config.get("explain_groups", {}) or {}
    return {g: list(cfg.get("features", []) or []) for g, cfg in groups.items()}


def bucket_feature(feature_name: str, groups: dict[str, list[str]]) -> str:
    """Return the group name a given feature belongs to.

    Exact-match first. Wildcard "*" in a group is treated as a catch-all so
    at most one group must contain "*" (typically "other")."""
    for g, feats in groups.items():
        if g == "other":
            continue
        if feature_name in feats:
            return g
    return "other"


def aggregate_to_groups(
    per_feature: np.ndarray, feature_names: list[str],
    groups: dict[str, list[str]] | None = None,
) -> list[dict[str, float]]:
    """(n_rows, n_features) contributions → list of {group: sum} dicts."""
    if groups is None:
        groups = load_explain_groups()
    n_rows = per_feature.shape[0]
    keys = list(groups.keys())
    out: list[dict[str, float]] = []
    for i in range(n_rows):
        d: dict[str, float] = {g: 0.0 for g in keys}
        for j, fname in enumerate(feature_names):
            g = bucket_feature(fname, groups)
            d[g] = d.get(g, 0.0) + float(per_feature[i, j])
        out.append(d)
    return out
