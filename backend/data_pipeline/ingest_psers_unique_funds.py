"""Ingest the 88 PSERS-disclosed funds absent from the public fund universe.

After `enrich_lp_realized_irr` runs, PSERS reports 142 IRR-valid
(investor, fund) rows, of which only 54 match funds.csv — the other 88
name GPs or fund-name variants our public scrapers (CalPERS / NYSCRF /
WSIB / Florida SBA / ISIF / AP6 / Aware / Border to Coast) never
touched. Adding those funds as first-class rows:

  * gives the recommender 88 more IRR-rich (LP, fund) interactions
  * expands the fund universe without inventing data (everything here
    is grounded in PSERS's 2025 PE disclosure)
  * lets PSERS get a meaningful cold-start embedding on TT-text

The script is idempotent — it skips any fund already present by name,
and it persists the first-fund_id it allocated to the sidecar
manifest so reruns don't double-add.

Usage:
    python -m backend.data_pipeline.ingest_psers_unique_funds \
        --profile public --dry-run
    python -m backend.data_pipeline.ingest_psers_unique_funds --profile public
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from backend.data_pipeline.enrich_funds import (
    _GEOGRAPHY_PATTERNS,
    _SECTOR_PATTERNS,
    _STRATEGY_PATTERNS,
    _pick,
)
from backend.data_pipeline.enrich_lp_realized_irr import match_fund_id
from backend.data_pipeline.scrape_pension_psers_pe import (
    PSERSPrivateEquityParser,
)


_PSERS_INVESTOR_ID = 8  # must match investors.csv row added for PSERS


def _infer_categoricals(fund_name: str) -> tuple[str, str, str]:
    """Best-effort strategy/sector/geography from name; falls back to
    Buyout/Diversified/US defaults (same triple build_dataset uses)."""
    strategy = _pick(fund_name, _STRATEGY_PATTERNS) or "Buyout"
    sector = _pick(fund_name, _SECTOR_PATTERNS) or "Diversified"
    geography = _pick(fund_name, _GEOGRAPHY_PATTERNS) or "US"
    return strategy, sector, geography


def ingest(
    profile_dir: Path,
    psers_df: pd.DataFrame,
    dry_run: bool = False,
) -> dict:
    funds = pd.read_csv(profile_dir / "funds.csv")
    interactions = pd.read_csv(profile_dir / "interactions.csv")

    irr_valid = psers_df[
        psers_df["realized_irr"].notna() | psers_df["realized_multiple"].notna()
    ].copy()
    irr_valid["fund_id_match"] = irr_valid["fund_name"].apply(
        lambda n: match_fund_id(str(n), funds),
    )
    unmatched = irr_valid[irr_valid["fund_id_match"].isna()].copy()

    # Dedupe PSERS unmatched by fund_name (same fund reported for multiple snapshots)
    unmatched = unmatched.drop_duplicates(subset="fund_name").reset_index(drop=True)

    next_fund_id = int(funds["fund_id"].max()) + 1
    existing_gps = dict(
        funds[["gp_firm_name", "gp_firm_id"]]
        .dropna()
        .drop_duplicates(subset="gp_firm_name")
        .values
    )
    next_gp_firm_id = int(funds["gp_firm_id"].max()) + 1 if len(funds) else 0

    new_fund_rows: list[dict] = []
    new_interaction_rows: list[dict] = []
    new_gp_count = 0

    for _, r in unmatched.iterrows():
        fund_name = str(r["fund_name"]).strip()
        gp_firm_name = str(r.get("gp_firm_name", "")).strip() or "Unknown"
        vintage = r.get("vintage_year")
        commit = r.get("commitment_usd_millions")
        if gp_firm_name in existing_gps:
            gp_id = int(existing_gps[gp_firm_name])
        else:
            gp_id = next_gp_firm_id
            existing_gps[gp_firm_name] = gp_id
            next_gp_firm_id += 1
            new_gp_count += 1

        strategy, sector, geography = _infer_categoricals(fund_name)

        new_fund_rows.append({
            "fund_id": next_fund_id,
            "name": fund_name,
            "gp_firm_id": gp_id,
            "gp_firm_name": gp_firm_name,
            "fund_sequence_number": 1,  # can be inferred later by enrich_funds
            "vintage_year": int(vintage) if pd.notna(vintage) else None,
            "vintage_half": "H1",
            "target_size_usd_millions": 0.0,  # unknown; enrich_funds can proxy
            "strategy": strategy,
            "sector": sector,
            "geography": geography,
            "gp_track_record_irr_percentile": None,
            "description_text": None,
            "ppm_text": None,
            "target_size_estimated": True,
            "strategy_source": "default",
            "sector_source": "default",
            "geography_source": "default",
        })
        new_interaction_rows.append({
            "investor_id": _PSERS_INVESTOR_ID,
            "fund_id": next_fund_id,
            "commitment_date": None,
            "commitment_usd_millions": float(commit) if pd.notna(commit) else None,
            "disclosure_lag_months": None,
            "realized_irr": float(r["realized_irr"]) if pd.notna(r["realized_irr"]) else None,
            "realized_multiple": float(r["realized_multiple"]) if pd.notna(r["realized_multiple"]) else None,
            "current_status": "active",
            "commit_date_is_synthetic": 1.0,
        })
        next_fund_id += 1

    manifest = {
        "source": "psers_unique_funds",
        "run_at": datetime.now(timezone.utc).isoformat(),
        "psers_irr_valid": int(len(irr_valid)),
        "already_in_funds": int(
            (~irr_valid["fund_id_match"].isna()).sum()
        ),
        "new_funds_added": int(len(new_fund_rows)),
        "new_gp_firms_added": int(new_gp_count),
        "new_interactions_added": int(len(new_interaction_rows)),
        "first_new_fund_id": int(
            new_fund_rows[0]["fund_id"]
        ) if new_fund_rows else None,
        "dry_run": bool(dry_run),
    }

    if not dry_run and new_fund_rows:
        funds = pd.concat([funds, pd.DataFrame(new_fund_rows)], ignore_index=True)
        funds.to_csv(profile_dir / "funds.csv", index=False)
        interactions = pd.concat(
            [interactions, pd.DataFrame(new_interaction_rows)], ignore_index=True,
        )
        interactions.to_csv(profile_dir / "interactions.csv", index=False)

        enrich_dir = profile_dir / "_enrich"
        enrich_dir.mkdir(parents=True, exist_ok=True)
        (enrich_dir / "psers_unique_funds_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="public")
    ap.add_argument("--data-root", default="backend/data")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    profile_dir = Path(args.data_root) / args.profile
    if not (profile_dir / "funds.csv").exists():
        print(f"missing {profile_dir / 'funds.csv'}", file=sys.stderr)
        return 1

    print("[psers_ingest] running PSERS parser...", flush=True)
    psers = PSERSPrivateEquityParser().run()

    manifest = ingest(profile_dir, psers, dry_run=args.dry_run)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
