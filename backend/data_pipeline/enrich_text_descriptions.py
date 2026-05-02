"""GP firm + fund description text enricher.

Reads backend/data/_raw/gp_descriptions.csv (manually curated or auto-
generated), joins on gp_firm_name. Returns the input df unchanged (with
empty description_text) if the CSV is missing. Never raises.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


DESC_CSV = Path("backend/data/_raw/gp_descriptions.csv")


def enrich(funds: pd.DataFrame) -> pd.DataFrame:
    out = funds.copy()
    if "description_text" not in out.columns:
        out["description_text"] = ""

    if not DESC_CSV.exists() or "gp_firm_name" not in out.columns:
        return out

    try:
        desc = pd.read_csv(DESC_CSV)
    except Exception:
        return out

    if "gp_firm_name" not in desc.columns:
        return out

    merged = out.drop(columns=["description_text"]).merge(
        desc[["gp_firm_name", "description_text"]],
        on="gp_firm_name",
        how="left",
    )
    merged["description_text"] = merged["description_text"].fillna("")
    return merged
