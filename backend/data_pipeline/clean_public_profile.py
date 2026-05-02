"""One-shot cleanup pass that applies P0 recommendations R1 + R4 + R5
from the data-quality audit to the public profile.

Runs AFTER build_dataset + enrichers, as a final stage. Reuses
canonical_fund_name from dedup_funds for R5's reroute step.

Steps (each idempotent):

    R1. Quarantine Aware Super scrape (investor_id=12) + asset-class
        stub funds (ids 3428..3436).
    R4. Drop whole-GP rows (name == gp_firm_name) and vintage_year == 0.
    R5. Dedup funds on (canonical_name, vintage_year); remap interactions
        via fund_id -> canonical_fund_id map (no orphan drop — reroute);
        sum same-(investor,fund) tranche commitments; drop residual
        unparseable-date / NaN-commitment rows; drop any interaction
        left pointing at a removed fund (true orphans only).

Usage (from repo root):
    python -m backend.data_pipeline.clean_public_profile --profile public

Writes back to backend/data/<profile>/{investors,funds,interactions}.csv
and emits a JSON summary at backend/data/<profile>/_clean_summary.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from backend.data_pipeline.dedup_funds import canonical_fund_name


AWARE_SUPER_INVESTOR_ID = 12
ASSET_CLASS_STUB_FUND_IDS = list(range(3428, 3437))  # 3428..3436 inclusive


def _step_r1_quarantine(
    funds: pd.DataFrame, interactions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    drop_int = interactions["investor_id"] == AWARE_SUPER_INVESTOR_ID
    drop_fund = funds["fund_id"].isin(ASSET_CLASS_STUB_FUND_IDS)
    n_int = int(drop_int.sum())
    n_fund = int(drop_fund.sum())
    return (
        funds[~drop_fund].reset_index(drop=True),
        interactions[~drop_int].reset_index(drop=True),
        {"aware_super_interactions_dropped": n_int, "stub_funds_dropped": n_fund},
    )


def _step_r4_filter_nonfund(funds: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    # Compare on canonicalized forms so punctuation variants ("Actis" vs
    # "Actis.", "Blackstone" vs "Blackstone Inc.") are all caught as
    # whole-GP rows (review finding M3). Reuses the dedup canonicalizer.
    canon_name = funds["name"].map(canonical_fund_name)
    canon_gp = funds["gp_firm_name"].map(canonical_fund_name)
    whole_gp = canon_name == canon_gp
    bad_vintage = funds["vintage_year"] == 0
    drop = whole_gp | bad_vintage
    stats = {
        "whole_gp_rows": int(whole_gp.sum()),
        "vintage_zero_rows": int(bad_vintage.sum()),
        "overlap": int((whole_gp & bad_vintage).sum()),
        "dropped_total": int(drop.sum()),
    }
    return funds[~drop].reset_index(drop=True), stats


def _score_completeness(row: pd.Series) -> int:
    return int(row.notna().sum())


def _step_r5_reroute_and_tranche(
    funds: pd.DataFrame, interactions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Dedup funds on (canonical_name, vintage_year), build an id remap,
    reroute interactions through it, sum same-(investor,fund) tranches,
    drop unparseable-date / NaN-commitment rows, drop true orphans."""

    funds = funds.copy()
    funds["_canon"] = funds["name"].map(canonical_fund_name)
    funds["_score"] = funds.apply(_score_completeness, axis=1)

    ordered = funds.sort_values(by=["_score", "fund_id"], ascending=[False, True])
    keepers = ordered.drop_duplicates(subset=["_canon", "vintage_year"], keep="first")
    kept_ids: dict[tuple[str, int], int] = {
        (r["_canon"], int(r["vintage_year"])): int(r["fund_id"])
        for _, r in keepers.iterrows()
    }

    id_map: dict[int, int] = {}
    for _, r in funds.iterrows():
        key = (r["_canon"], int(r["vintage_year"]))
        kept = kept_ids.get(key)
        if kept is not None:
            id_map[int(r["fund_id"])] = kept

    remapped_count = sum(1 for k, v in id_map.items() if k != v)

    deduped = (
        keepers.drop(columns=["_canon", "_score"])
        .sort_values("fund_id")
        .reset_index(drop=True)
    )
    surviving_ids = set(deduped["fund_id"].astype(int))

    ints = interactions.copy()
    ints["fund_id"] = ints["fund_id"].astype(int).map(
        lambda fid: id_map.get(int(fid), int(fid))
    )

    orphan_mask = ~ints["fund_id"].isin(surviving_ids)
    n_orphan = int(orphan_mask.sum())
    ints = ints[~orphan_mask].reset_index(drop=True)

    bad_date_mask = ints["commitment_date"].astype(str).str.startswith("0-", na=False)
    n_bad_date = int(bad_date_mask.sum())
    ints = ints[~bad_date_mask].reset_index(drop=True)

    nan_commit_mask = ints["commitment_usd_millions"].isna()
    n_nan_commit = int(nan_commit_mask.sum())
    ints = ints[~nan_commit_mask].reset_index(drop=True)

    before_tranche = len(ints)
    agg = (
        ints.groupby(["investor_id", "fund_id"], sort=False)
        .agg(
            commitment_date=("commitment_date", "max"),
            commitment_usd_millions=("commitment_usd_millions", "sum"),
            disclosure_lag_months=("disclosure_lag_months", "min"),
            realized_irr=("realized_irr", "mean"),
            realized_multiple=("realized_multiple", "mean"),
            current_status=("current_status", "first"),
        )
        .reset_index()
    )
    n_tranche_collapsed = before_tranche - len(agg)

    stats = {
        "fund_ids_remapped": remapped_count,
        "funds_after_dedup": len(deduped),
        "orphan_interactions_dropped": n_orphan,
        "bad_date_interactions_dropped": n_bad_date,
        "nan_commit_interactions_dropped": n_nan_commit,
        "tranches_collapsed": n_tranche_collapsed,
        "interactions_after": len(agg),
    }
    return deduped, agg, stats


def clean(
    investors: pd.DataFrame, funds: pd.DataFrame, interactions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    summary: dict = {
        "before": {
            "investors": len(investors),
            "funds": len(funds),
            "interactions": len(interactions),
        }
    }

    funds1, ints1, r1 = _step_r1_quarantine(funds, interactions)
    summary["r1"] = r1

    funds2, r4 = _step_r4_filter_nonfund(funds1)
    summary["r4"] = r4

    funds3, ints3, r5 = _step_r5_reroute_and_tranche(funds2, ints1)
    summary["r5"] = r5

    # Note: the cleaner does not drop investor rows (Aware Super's row is
    # kept as a stub even after its interactions are quarantined), so
    # summary["after"]["investors"] always equals summary["before"]["investors"].
    summary["after"] = {
        "investors": len(investors),
        "funds": len(funds3),
        "interactions": len(ints3),
    }
    return investors, funds3, ints3, summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="public")
    ap.add_argument("--data-root", default="backend/data")
    ap.add_argument("--dry-run", action="store_true", help="Print summary without writing CSVs")
    args = ap.parse_args()

    profile_dir = Path(args.data_root) / args.profile
    inv_path = profile_dir / "investors.csv"
    funds_path = profile_dir / "funds.csv"
    inter_path = profile_dir / "interactions.csv"
    for p in (inv_path, funds_path, inter_path):
        if not p.exists():
            print(f"missing {p}", file=sys.stderr)
            return 1

    investors = pd.read_csv(inv_path)
    funds = pd.read_csv(funds_path)
    interactions = pd.read_csv(inter_path)

    new_inv, new_funds, new_ints, summary = clean(investors, funds, interactions)

    print(json.dumps(summary, indent=2))

    if args.dry_run:
        print("[dry-run] no files written")
        return 0

    new_funds.to_csv(funds_path, index=False)
    new_ints.to_csv(inter_path, index=False)
    (profile_dir / "_clean_summary.json").write_text(json.dumps(summary, indent=2))

    # Regenerate manifest.json so `/api/profiles` and downstream consumers
    # see the cleaned row_counts / dataset_hash / failed_fund_pct. Without
    # this, the manifest keeps the pre-clean build_dataset.py values and the
    # UI surfaces stale counts.
    manifest_path = profile_dir / "manifest.json"
    existing = {}
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text())
        except Exception:
            existing = {}
    h = hashlib.sha256()
    for df in (new_inv, new_funds, new_ints):
        h.update(df.shape.__repr__().encode())
        h.update(df.to_csv(index=False).encode())
    reported = new_ints["realized_irr"].dropna()
    failed_fund_pct = float((reported < 0).mean()) if len(reported) else 0.0
    manifest = {
        "schema_version": existing.get("schema_version", "v1"),
        "profile": args.profile,
        "dataset_hash": h.hexdigest(),
        "row_counts": {
            "investors": len(new_inv),
            "funds": len(new_funds),
            "interactions": len(new_ints),
        },
        "built_at": datetime.now(timezone.utc).isoformat(),
        "include_ppm_text": existing.get("include_ppm_text", False),
        "failed_fund_pct": failed_fund_pct,
        "cleaned_by": "clean_public_profile (R1+R4+R5)",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"wrote {funds_path}, {inter_path}, manifest.json, and _clean_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
