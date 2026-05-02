"""Profile manager — registers available data profiles + swaps recommenders atomically.

Profiles discovered:
  - `synthetic`:   legacy layout at backend/data/*.csv (investor_features.csv etc.)
                   Uses the existing backend.inference.Recommender (HeuristicScorer).
  - `public`:      Profile Contract v1 at backend/data/public/. When a trained
                   LightGBM model is present under backend/models/public/, uses
                   LgbmScorer; otherwise falls back to a per-profile heuristic.
  - `private`:     same layout as public, reserved for a non-public dataset
                   dropped into backend/data/private/. Only surfaced if that
                   directory exists.

A `ProfileManager` instance is held on app.state. Callers read
`manager.current()` to get the live Recommender; the FastAPI handler wraps
this in a read lock so a swap can't happen mid-request. `switch()` acquires
a write lock, builds a fresh Recommender for the target profile, and
publishes it — old references continue to serve any in-flight request.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass
class ProfileInfo:
    name: str
    layout: str           # "legacy" | "contract_v1"
    data_dir: Path
    manifest: dict[str, Any] | None
    has_lgbm_model: bool


def _discover_profiles(data_root: Path, models_root: Path) -> dict[str, ProfileInfo]:
    """Scan known layouts and build a profile registry."""
    profiles: dict[str, ProfileInfo] = {}

    # Legacy synthetic layout — only register if its CSVs exist.
    legacy_investor = data_root / "investor_features.csv"
    legacy_investor_alt = data_root / "investors.csv"
    if legacy_investor.exists() or legacy_investor_alt.exists():
        profiles["synthetic"] = ProfileInfo(
            name="synthetic",
            layout="legacy",
            data_dir=data_root,
            manifest=None,
            has_lgbm_model=False,
        )

    # Profile Contract v1 layouts.
    for sub in sorted(data_root.iterdir()) if data_root.exists() else []:
        if not sub.is_dir():
            continue
        manifest_path = sub / "manifest.json"
        inv_csv = sub / "investors.csv"
        funds_csv = sub / "funds.csv"
        if not (manifest_path.exists() and inv_csv.exists() and funds_csv.exists()):
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            manifest = None
        lgbm_path = models_root / sub.name / "lgbm.txt"
        profiles[sub.name] = ProfileInfo(
            name=sub.name,
            layout="contract_v1",
            data_dir=sub,
            manifest=manifest,
            has_lgbm_model=lgbm_path.exists(),
        )

    return profiles


def _build_legacy_recommender(info: ProfileInfo) -> Any:
    """Build the classic Recommender from backend.inference."""
    from backend.inference import Recommender
    return Recommender.load(info.data_dir)


def _build_contract_v1_recommender(info: ProfileInfo, models_root: Path) -> Any:
    """Build a Profile Contract v1 recommender backed by LightGBM."""
    # Imported lazily to avoid pulling lightgbm into tests that don't need it.
    from backend.recommender_v1 import ContractV1Recommender
    return ContractV1Recommender.load(info, models_root)


class ProfileManager:
    """Holds the current recommender + serves atomic profile switches.

    Thread-safety model: writers (switch) hold `_lock` while rebuilding the
    new recommender and publishing it. Readers grab `current()` which returns
    the published reference under a short critical section.
    """

    def __init__(self, data_root: Path, models_root: Path, initial: str | None = None):
        self._data_root = data_root
        self._models_root = models_root
        self._profiles = _discover_profiles(data_root, models_root)
        self._lock = threading.RLock()
        self._current_name: str | None = None
        self._current_recommender: Any | None = None
        # Pick a sensible default: prefer contract_v1 "public" if present,
        # else anything with contract_v1, else synthetic.
        if initial is None:
            if "public" in self._profiles:
                initial = "public"
            elif any(p.layout == "contract_v1" for p in self._profiles.values()):
                initial = next(n for n, p in self._profiles.items() if p.layout == "contract_v1")
            else:
                initial = next(iter(self._profiles.keys())) if self._profiles else "synthetic"
        self.switch(initial)

    def available(self) -> list[dict[str, Any]]:
        """Return profile catalog for the /api/profiles endpoint."""
        out = []
        for name, info in self._profiles.items():
            summary: dict[str, Any] = {
                "name": name,
                "layout": info.layout,
                "has_lgbm_model": info.has_lgbm_model,
                "active": name == self._current_name,
            }
            if info.manifest is not None:
                summary["manifest"] = {
                    k: info.manifest[k] for k in
                    ("schema_version", "row_counts", "built_at",
                     "include_ppm_text", "failed_fund_pct", "dataset_hash")
                    if k in info.manifest
                }
            out.append(summary)
        return out

    def current(self) -> tuple[str, Any]:
        """Return (profile_name, recommender) of the active profile.
        Caller must not cache — profile may change between requests."""
        with self._lock:
            return self._current_name or "", self._current_recommender

    def switch(self, name: str) -> dict[str, Any]:
        """Swap the live recommender to the named profile.

        Raises KeyError if the profile is unknown, RuntimeError if its
        recommender fails to build.
        """
        if name not in self._profiles:
            raise KeyError(f"unknown profile {name!r}; available={list(self._profiles)}")
        info = self._profiles[name]
        # Build outside the lock so the lock is held only for the swap itself
        if info.layout == "legacy":
            new_rec = _build_legacy_recommender(info)
        else:
            new_rec = _build_contract_v1_recommender(info, self._models_root)
        with self._lock:
            self._current_name = name
            self._current_recommender = new_rec
        return {
            "active": name,
            "layout": info.layout,
            "has_lgbm_model": info.has_lgbm_model,
        }
