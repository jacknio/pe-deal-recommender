"""Scorer protocol + EnsembleMember dataclass.

Every Scorer:
- exposes score_pairs(lp_id, fund_ids) -> np.ndarray of calibrated probabilities
- optionally exposes explain_pairs(lp_id, fund_ids) -> list[dict[group, contribution]]
- carries .profile, .version, .scorer_family attributes for the model card
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Scorer(Protocol):
    profile: str
    version: str
    scorer_family: str

    def score_pairs(self, lp_id: int, fund_ids: list[int]) -> np.ndarray:
        """Return calibrated p(commit) per (lp_id, fund_id). Shape (len(fund_ids),)."""

    def explain_pairs(
        self, lp_id: int, fund_ids: list[int]
    ) -> list[dict[str, float]] | None:
        """Optional. Return per-fund per-group attribution. None = not implemented."""


@dataclass
class EnsembleMember:
    scorer_family: str
    version: str
    weight: float
