"""D20: Splice CalSTRS AB 2833 rows into the `public` profile CSVs.

Context: a fresh `python -m backend.data_pipeline.build_dataset --profile public`
run regresses several LPs (NYSCRF, LACERA, PSERS — URL drift against the
prior D18 fetch). Rather than lose cached LP data, this script surgically
splices CalSTRS rows on top of the checked-in D19 CSVs:

  - adds the CalSTRS investor row (next investor_id)
  - dedups CalSTRS funds against the existing catalogue on
    (canonical_fund_name, vintage_year); new funds get a fresh fund_id
    and inherit the default fund metadata the builder stamps
  - emits CalSTRS interactions (commitment_date = vintage H1 by default,
    realized_irr + realized_multiple from the AB 2833 table)
  - rewrites manifest.json with fresh row counts + build hash
  - regenerates PSI baselines so drift tests don't false-positive

Run once after checking out the D19 baseline; the CalSTRS scraper
reads its cached PDF from `backend/data/_raw/calstrs/*.pdf`.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from backend.data_pipeline.dedup_funds import canonical_fund_name
from backend.data_pipeline.scrape_pension_calstrs import CalSTRSScraper


PROFILE_DIR = Path("backend/data/public")
_DEFAULT_FUND_COLS = {
    "gp_firm_id": 0,
    "fund_sequence_number": 1,
    "vintage_half": "H1",
    "target_size_usd_millions": 0.0,
    "strategy": "Buyout",
    "sector": "Diversified",
    "geography": "US",
    "gp_track_record_irr_percentile": 0.5,
    "description_text": "",
    "ppm_text": "",
    "pfid": "",
    "gav_usd": np.nan,
    "is_master": False,
    "master_pfid": "",
    "adv_state": "",
    "adv_country": "",
    "target_size_estimated": False,
}


def _hash_dataframes(*dfs: pd.DataFrame) -> str:
    h = hashlib.sha256()
    for df in dfs:
        h.update(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    return h.hexdigest()


def _compute_quality_tier(sub: pd.DataFrame) -> str:
    n = len(sub)
    if n < 3:
        return "thin"
    committed_ok = pd.to_numeric(
        sub.get("commitment_usd_millions", pd.Series(dtype=float)), errors="coerce"
    ).notna().sum()
    irr_ok = pd.to_numeric(
        sub.get("realized_irr", pd.Series(dtype=float)), errors="coerce"
    ).notna().sum()
    mult_ok = pd.to_numeric(
        sub.get("realized_multiple", pd.Series(dtype=float)), errors="coerce"
    ).notna().sum()
    if irr_ok / n >= 0.5 and mult_ok / n >= 0.5:
        return "full"
    if committed_ok / n >= 0.5:
        return "partial"
    return "thin"


def main() -> None:
    investors = pd.read_csv(PROFILE_DIR / "investors.csv")
    funds = pd.read_csv(PROFILE_DIR / "funds.csv")
    interactions = pd.read_csv(PROFILE_DIR / "interactions.csv")

    print(
        f"[splice] baseline: {len(investors)} investors, "
        f"{len(funds)} funds, {len(interactions)} interactions",
        file=sys.stderr,
    )

    if "CalSTRS" in investors["name"].values:
        print("[splice] CalSTRS already present — aborting so we don't double-splice.", file=sys.stderr)
        return

    # 1. Scrape CalSTRS (reads cached PDF from _raw/calstrs/)
    raw_dir = PROFILE_DIR / "_scrapes"
    raw_dir.mkdir(exist_ok=True)
    cal_df = CalSTRSScraper(raw_dir).run()
    print(f"[splice] CalSTRS scrape: {len(cal_df)} rows", file=sys.stderr)
    if cal_df.empty:
        print("[splice] CalSTRS produced zero rows — aborting.", file=sys.stderr)
        sys.exit(1)

    # 2. New investor row
    next_inv_id = int(investors["investor_id"].max()) + 1
    committed_vals = pd.to_numeric(cal_df["capital_committed"], errors="coerce").dropna()
    new_inv = {
        "investor_id": next_inv_id,
        "name": "CalSTRS",
        "type": "Pension",
        "country": "USA",
        "region": "North America",
        "risk_profile": "Moderate",
        "aum_usd_millions": float(committed_vals.sum() / 1_000_000),
        "typical_bite_min": float(committed_vals.quantile(0.25) / 1_000_000),
        "typical_bite_max": float(committed_vals.quantile(0.75) / 1_000_000),
        "data_quality": "full",  # AB 2833 is fully disclosed
        "ips_text": investors.iloc[0].get("ips_text", "") if "ips_text" in investors.columns else "",
    }
    # Re-compute ips_text via enrich_text_ips for realism, but the cold
    # string is adequate for the training signal.
    try:
        from backend.data_pipeline import enrich_text_ips
        new_inv_df = pd.DataFrame([new_inv], columns=investors.columns)
        new_inv_df = enrich_text_ips.enrich(new_inv_df)
        new_inv = new_inv_df.iloc[0].to_dict()
    except Exception as e:
        print(f"[splice] enrich_text_ips skipped: {e}", file=sys.stderr)

    investors_out = pd.concat(
        [investors, pd.DataFrame([new_inv], columns=investors.columns)],
        ignore_index=True,
    )

    # 3. Dedup CalSTRS funds vs existing catalogue on (canonical name, vintage)
    funds = funds.copy()
    funds["_canon"] = funds["name"].astype(str).map(canonical_fund_name)
    fund_idx: dict[tuple[str, int], int] = {
        (str(row["_canon"]), int(row["vintage_year"])): int(row["fund_id"])
        for _, row in funds.iterrows()
    }

    new_fund_rows: list[dict] = []
    cal_fund_id_map: list[int] = []  # index-parallel to cal_df rows
    next_fund_id = int(funds["fund_id"].max()) + 1

    for _, r in cal_df.iterrows():
        fn = str(r["fund_name"])
        canon = canonical_fund_name(fn)
        try:
            vy = int(r["vintage_year"])
        except (TypeError, ValueError):
            cal_fund_id_map.append(-1)
            continue
        key = (canon, vy)
        if key in fund_idx:
            cal_fund_id_map.append(fund_idx[key])
            continue
        row = {
            "fund_id": next_fund_id,
            "name": fn[:200],
            "gp_firm_name": fn.split()[0] if fn else "Unknown",
            "vintage_year": vy,
        }
        row.update(_DEFAULT_FUND_COLS)
        # Align columns to existing funds.csv
        for col in funds.columns:
            if col not in row and col != "_canon":
                row[col] = _DEFAULT_FUND_COLS.get(col, "")
        new_fund_rows.append(row)
        fund_idx[key] = next_fund_id
        cal_fund_id_map.append(next_fund_id)
        next_fund_id += 1

    funds = funds.drop(columns=["_canon"])
    new_funds_df = pd.DataFrame(new_fund_rows, columns=funds.columns)
    funds_out = pd.concat([funds, new_funds_df], ignore_index=True)
    print(f"[splice] appended {len(new_fund_rows)} new funds from CalSTRS", file=sys.stderr)

    # 4. CalSTRS interactions
    new_interactions = []
    for fid, (_, r) in zip(cal_fund_id_map, cal_df.iterrows()):
        if fid < 0:
            continue
        try:
            vy = int(r["vintage_year"])
        except (TypeError, ValueError):
            continue
        commit_usd = float(r.get("capital_committed") or 0.0)
        new_interactions.append({
            "investor_id": next_inv_id,
            "fund_id": fid,
            "commitment_date": f"{vy}-01-01",
            "commitment_usd_millions": commit_usd / 1_000_000,
            "disclosure_lag_months": 12,
            "realized_irr": float(r.get("net_irr")) if pd.notna(r.get("net_irr")) else np.nan,
            "realized_multiple": float(r.get("investment_multiple")) if pd.notna(r.get("investment_multiple")) else np.nan,
            "current_status": "Active",
            "commit_date_is_synthetic": True,
        })
    new_inter_df = pd.DataFrame(new_interactions, columns=interactions.columns)
    interactions_out = pd.concat([interactions, new_inter_df], ignore_index=True)
    print(f"[splice] appended {len(new_inter_df)} new CalSTRS interactions", file=sys.stderr)

    # Recompute data_quality for the new LP from its interactions
    new_lp_inter = interactions_out[interactions_out["investor_id"] == next_inv_id]
    investors_out.loc[investors_out["investor_id"] == next_inv_id, "data_quality"] = (
        _compute_quality_tier(new_lp_inter)
    )

    # 5. Write CSVs
    investors_out.to_csv(PROFILE_DIR / "investors.csv", index=False)
    funds_out.to_csv(PROFILE_DIR / "funds.csv", index=False)
    interactions_out.to_csv(PROFILE_DIR / "interactions.csv", index=False)

    # 6. Manifest
    manifest = {
        "schema_version": "v1",
        "profile": "public",
        "dataset_hash": _hash_dataframes(investors_out, funds_out, interactions_out),
        "row_counts": {
            "investors": int(len(investors_out)),
            "funds": int(len(funds_out)),
            "interactions": int(len(interactions_out)),
        },
        "built_at": datetime.now(timezone.utc).isoformat(),
        "include_ppm_text": False,
        "failed_fund_pct": _failed_fund_pct(interactions_out),
    }
    (PROFILE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # 7. Regenerate PSI baselines so drift tests don't false-positive
    _write_psi_baselines(investors_out, funds_out, interactions_out)

    print(
        f"[splice] final: {len(investors_out)} investors, "
        f"{len(funds_out)} funds, {len(interactions_out)} interactions",
        file=sys.stderr,
    )


def _failed_fund_pct(interactions: pd.DataFrame) -> float:
    if "realized_irr" not in interactions.columns or len(interactions) == 0:
        return 0.0
    irr = pd.to_numeric(interactions["realized_irr"], errors="coerce").dropna()
    if len(irr) == 0:
        return 0.0
    return float((irr < 0.0).sum() / len(irr))


def _write_psi_baselines(
    investors: pd.DataFrame,
    funds: pd.DataFrame,
    interactions: pd.DataFrame,
) -> None:
    baseline_dir = PROFILE_DIR / "baselines"
    baseline_dir.mkdir(exist_ok=True)
    for name, df in [("investors", investors), ("funds", funds), ("interactions", interactions)]:
        numeric = df.select_dtypes(include=[np.number])
        if numeric.empty:
            continue
        (baseline_dir / f"{name}.json").write_text(
            json.dumps(numeric.describe().to_dict(), indent=2, default=str)
        )


if __name__ == "__main__":
    main()
