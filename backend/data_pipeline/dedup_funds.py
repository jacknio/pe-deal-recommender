"""One-shot cleanup: collapse fund rows that differ only in legal-suffix
punctuation (LP / L.P. / LLC / Inc / Ltd …) after they've already been
written to funds.csv. Remaps interactions.csv fund_id to the kept row.

Keeps original fund_ids (no renumbering), so trained artifacts that
reference fund_ids remain valid for the IDs that survive. Artifacts
attached to removed IDs are effectively dead (retraining regenerates
everything anyway).

Usage (from repo root):
    python -m backend.data_pipeline.dedup_funds --profile public
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd


_ENTITY_SUFFIX_RE = re.compile(
    r"[,\s]+"
    r"(?:Limited Partners(?:hip)?|L\.?P\.?|L\.?L\.?P\.?|L\.?L\.?C\.?|"
    r"Inc\.?|Ltd\.?(?:\s+Partnership)?|Corp\.?|Co\.?|"
    r"Fund\s+L\.?P\.?|Fund\s+Limited)"
    r"\s*\.?$",
    re.IGNORECASE,
)


def canonical_fund_name(name: object) -> str:
    """Lowercased fund name with trailing legal suffix + punctuation stripped.
    Collapses "LP", "L.P.", ", L.P.", "Limited Partnership", "Limited Partners",
    "LLC", "Ltd Partnership", etc. Runs twice to catch compound tails
    like "Fund, L.P." → "Fund" (first pass strips L.P., second pass trims
    dangling "Fund" if the caller wants — kept as a single pass for now)."""
    if not isinstance(name, str):
        return ""
    prev = None
    n = name.strip()
    # Apply the suffix strip iteratively — e.g. "X Fund LP" → "X Fund" → "X"
    # is wrong, but "X, Fund LP" → "X" after two passes is right. Only loop
    # while the string keeps shrinking and doesn't collapse to empty.
    for _ in range(2):
        stripped = _ENTITY_SUFFIX_RE.sub("", n)
        if stripped == n or not stripped.strip():
            break
        n = stripped
    n = re.sub(r"\s+", " ", n).strip(" ,.")
    return n.lower()


def _score_completeness(row: pd.Series) -> int:
    """Tiebreaker score: more non-null cells = more complete row."""
    return int(row.notna().sum())


def dedupe(funds: pd.DataFrame, interactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, int]]:
    """Return (deduped_funds, remapped_interactions, old_id_to_kept_id)."""
    funds = funds.copy()
    funds["_canon"] = funds["name"].map(canonical_fund_name)
    funds["_score"] = funds.apply(_score_completeness, axis=1)

    # Sort by completeness desc, then fund_id asc — first row per group is the keeper.
    ordered = funds.sort_values(by=["_score", "fund_id"], ascending=[False, True])
    keepers = ordered.drop_duplicates(subset=["_canon", "vintage_year"], keep="first")

    # Map every original fund_id to its group's kept fund_id.
    id_map: dict[int, int] = {}
    for (canon, vintage), group in funds.groupby(["_canon", "vintage_year"]):
        kept = keepers[(keepers["_canon"] == canon) & (keepers["vintage_year"] == vintage)]
        if kept.empty:
            continue
        kept_id = int(kept.iloc[0]["fund_id"])
        for fid in group["fund_id"]:
            id_map[int(fid)] = kept_id

    deduped = keepers.drop(columns=["_canon", "_score"]).sort_values("fund_id").reset_index(drop=True)

    interactions = interactions.copy()
    interactions["fund_id"] = interactions["fund_id"].astype(int).map(
        lambda fid: id_map.get(int(fid), int(fid))
    )
    # Collapse any now-duplicate (investor, fund) pairs; keep first occurrence.
    interactions = interactions.drop_duplicates(
        subset=["investor_id", "fund_id", "commitment_date"], keep="first"
    ).reset_index(drop=True)

    return deduped, interactions, id_map


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="public")
    ap.add_argument("--data-root", default="backend/data")
    args = ap.parse_args()

    profile_dir = Path(args.data_root) / args.profile
    funds_path = profile_dir / "funds.csv"
    inter_path = profile_dir / "interactions.csv"
    if not funds_path.exists() or not inter_path.exists():
        print(f"missing CSVs at {profile_dir}", file=sys.stderr)
        return 1

    funds = pd.read_csv(funds_path)
    interactions = pd.read_csv(inter_path)
    before_funds, before_inter = len(funds), len(interactions)

    deduped, remapped, id_map = dedupe(funds, interactions)
    removed = before_funds - len(deduped)
    collapsed_inter = before_inter - len(remapped)
    remapped_ids = sum(1 for k, v in id_map.items() if k != v)

    print(f"[dedup] funds: {before_funds} -> {len(deduped)} (-{removed})")
    print(f"[dedup] interactions: {before_inter} -> {len(remapped)} (-{collapsed_inter})")
    print(f"[dedup] fund_id remapped: {remapped_ids}")

    deduped.to_csv(funds_path, index=False)
    remapped.to_csv(inter_path, index=False)
    print(f"[dedup] wrote {funds_path} and {inter_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
