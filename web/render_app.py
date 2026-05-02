"""Render entrypoint for the public demo.

The full local app can load the TT-text ensemble and precompute recommendation
payloads at startup. Render's free instance is intentionally smaller, so this
entrypoint keeps the demo on the LGBM + heuristic blend and skips the eager
cache while preserving the same FastAPI routes and static UI.
"""
from __future__ import annotations

import os

os.environ.setdefault("PE_DISABLE_SCORE_CACHE", "1")
os.environ.setdefault("PE_DISABLE_TT_TEXT", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

if os.environ.get("PE_DISABLE_TT_TEXT") == "1":
    import backend.scorers.ensemble as ensemble

    ensemble._load_tt_text_ensemble = lambda *args, **kwargs: None

from web.app import app
