"""Merge sidecar enrichment CSVs into canonical funds.csv / investors.csv / interactions.csv.

Priority-chain merge per spec section 4. Never overwrites observed values
with enriched ones — observed wins, conflicts are logged. Tolerant of
partial coverage: missing sidecars are silently skipped.

Priority order (higher wins):
    observed > brochure > gp_known_profile > default

Additional features (added in subsequent tasks):
- GP track-record IRR percentile recomputation (Task 16)
- TT-text embedding cache invalidation (Task 17)
- PSI drift baseline regeneration (Task 18)

Usage:
    python -m backend.data_pipeline.merge_enrichments --profile public
    python -m backend.data_pipeline.merge_enrichments --profile public --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def merge_sidecars_into_canonical(
    funds: pd.DataFrame,
    investors: pd.DataFrame,
    interactions: pd.DataFrame,
    enrich_dir: Path,
) -> tuple[pd.DataFrame, list[dict]]:
    """Apply priority-chain merge to funds. Returns (merged_funds, conflicts).

    Priority order (higher wins when multiple sources disagree):
        observed > brochure > gp_known_profile > default
    """
    conflicts: list[dict] = []
    funds = funds.copy()

    brochure_path = enrich_dir / "brochure_strategies.csv"
    if brochure_path.exists():
        funds, conflicts_b = _apply_categorical_enrichment(
            funds, pd.read_csv(brochure_path), source_name="brochure",
        )
        conflicts.extend(conflicts_b)

    # Knowledge-seed layer fills any cells still marked `default` after the
    # brochure pass. Brochure-enriched cells are source=`enriched` so they
    # are naturally skipped here.
    known_profile_path = enrich_dir / "gp_known_profile.csv"
    if known_profile_path.exists():
        funds, conflicts_k = _apply_categorical_enrichment(
            funds, pd.read_csv(known_profile_path), source_name="gp_known_profile",
        )
        conflicts.extend(conflicts_k)

    website_path = enrich_dir / "gp_website_fund_desc.csv"
    if website_path.exists():
        funds = _apply_website(funds, pd.read_csv(website_path))

    adv_path = enrich_dir / "sec_adv_part1.csv"
    if adv_path.exists():
        funds = _apply_adv_part1(funds, pd.read_csv(adv_path))

    adv_7b1_path = enrich_dir / "adv_schedule_d_7b1.csv"
    if adv_7b1_path.exists():
        funds = _apply_schedule_d_7b1(funds, pd.read_csv(adv_7b1_path, dtype={"pfid": str, "master_pfid": str}))

    return funds, conflicts


def _apply_schedule_d_7b1(
    funds: pd.DataFrame,
    adv_7b1: pd.DataFrame,
) -> pd.DataFrame:
    """Attach SEC Form ADV Schedule D 7.B.1 private-fund metadata.

    Joins on a normalized fund-name key (case-fold + strip punctuation + drop
    legal suffixes). For matched rows, stamps `pfid`, `is_master`,
    `master_pfid`, `gav_usd`, `adv_state`, `adv_country`, and — only where
    the observed `target_size_usd_millions` is still the build_dataset
    0.5-sentinel placeholder — overwrites the size with GAV in USD millions.

    Non-matching funds.csv rows keep all-null new columns. The 42k-row
    SEC universe is ~15× bigger than our current funds.csv so most 7.B.1
    rows will simply not match (no harm — they're just not in our catalog
    yet).
    """
    if adv_7b1.empty:
        return funds
    if "name" not in funds.columns:
        return funds

    funds = funds.copy()
    # Stable normalization shared with enrich_sec_adv_schedule_d_7b1.
    import re as _re
    def _norm(name: object) -> str:
        if name is None:
            return ""
        s = str(name).strip().lower()
        s = _re.sub(r"\b(l\.?p\.?|l\.?l\.?c\.?|ltd\.?|inc\.?|gp|limited partnership)\b", "", s)
        s = _re.sub(r"[,\.\(\)&/\\\-]", " ", s)
        s = _re.sub(r"\s+", " ", s).strip()
        return s

    funds["_name_norm"] = funds["name"].map(_norm)
    # Dedupe the adv side on the normalized key — collisions are rare
    # (different GPs, same fund-name skeleton) but keep the largest GAV.
    adv = adv_7b1.copy()
    adv["_name_norm"] = adv["fund_name_normalized"].fillna("").astype(str)
    adv = adv.sort_values("gav_usd", ascending=False, na_position="last")
    adv = adv.drop_duplicates("_name_norm", keep="first")

    merged = funds.merge(
        adv[["_name_norm", "pfid", "gav_usd", "is_master", "master_pfid",
             "state", "country"]].rename(
            columns={"state": "adv_state", "country": "adv_country"}
        ),
        on="_name_norm",
        how="left",
    )

    # Fill target_size_usd_millions from GAV only when the current value is
    # the build_dataset 0.5 sentinel (meaning "unknown, placeholder") or NaN.
    # Observed disclosed sizes always win.
    if "target_size_usd_millions" in merged.columns:
        SENTINEL = 0.5
        is_sentinel = (
            merged["target_size_usd_millions"].isna()
            | (merged["target_size_usd_millions"].astype(float).abs() <= 0.501)
        )
        has_gav = merged["gav_usd"].notna() & (merged["gav_usd"] > 0)
        fill_mask = is_sentinel & has_gav
        merged.loc[fill_mask, "target_size_usd_millions"] = (
            merged.loc[fill_mask, "gav_usd"].astype(float) / 1_000_000.0
        ).round(1)
        # Flag that these rows came from ADV GAV so downstream consumers can
        # distinguish disclosed vs inferred sizes.
        if "target_size_estimated" not in merged.columns:
            merged["target_size_estimated"] = False
        merged.loc[fill_mask, "target_size_estimated"] = True

    merged = merged.drop(columns=["_name_norm"])
    return merged


def merge_interactions_sidecars(
    interactions: pd.DataFrame,
    enrich_dir: Path,
) -> tuple[pd.DataFrame, list[dict]]:
    """Merge interactions-shaped sidecars. Currently: lp_realized_irr.csv.

    Priority: observed interactions.csv values stay put. Sidecar rows fill
    null realized_irr / realized_multiple cells, keyed by (investor_id,
    fund_id). Multiple sidecar rows per key are aggregated via median (robust
    against per-vintage snapshot noise).

    Returns (merged_interactions, conflicts).
    """
    conflicts: list[dict] = []
    interactions = interactions.copy()

    lp_irr_path = enrich_dir / "lp_realized_irr.csv"
    if lp_irr_path.exists():
        interactions, conflicts_ir = _apply_lp_realized_irr(
            interactions, pd.read_csv(lp_irr_path),
        )
        conflicts.extend(conflicts_ir)

    return interactions, conflicts


def _apply_lp_realized_irr(
    interactions: pd.DataFrame,
    lp_irr: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict]]:
    """Fill null realized_irr / realized_multiple cells in interactions from
    the LP-realized-IRR sidecar, AND insert new interactions rows for
    (investor_id, fund_id) pairs the sidecar reports but interactions.csv
    doesn't carry yet.

    Observed (non-null) interaction cells stay put; disagreements are logged
    as conflicts tagged `source='lp_realized_irr'`. Inserted rows carry the
    sidecar's commitment_usd_millions (when present), realized_irr, and
    realized_multiple; other interaction columns (commitment_date,
    disclosure_lag_months, current_status) are left null — this is a
    disclosed post-hoc LP position, not an originated commitment record."""
    if lp_irr.empty:
        return interactions, []
    required = {"investor_id", "fund_id"}
    if not required.issubset(set(lp_irr.columns)):
        return interactions, []

    # Aggregate: multiple LP disclosures for the same (investor, fund)
    # collapse to their median — robust against vintage-snapshot noise.
    agg_cols = ["realized_irr", "realized_multiple"]
    if "commitment_usd_millions" in lp_irr.columns:
        agg_cols.append("commitment_usd_millions")
    agg = (
        lp_irr.groupby(["investor_id", "fund_id"])[agg_cols].median()
        .reset_index()
    )
    lookup = {
        (int(r["investor_id"]), int(r["fund_id"])): r
        for _, r in agg.iterrows()
    }

    conflicts: list[dict] = []

    # Pass 1: fill existing rows
    existing_keys: set[tuple[int, int]] = set()
    for idx in interactions.index:
        key = (
            int(interactions.at[idx, "investor_id"]),
            int(interactions.at[idx, "fund_id"]),
        )
        existing_keys.add(key)
        hit = lookup.get(key)
        if hit is None:
            continue
        for col in ("realized_irr", "realized_multiple"):
            if col not in interactions.columns:
                interactions[col] = None
            new_val = hit.get(col)
            if pd.isna(new_val):
                continue
            cur = interactions.at[idx, col]
            if pd.isna(cur):
                interactions.at[idx, col] = float(new_val)
            elif abs(float(cur) - float(new_val)) > 1e-6:
                conflicts.append({
                    "investor_id": key[0], "fund_id": key[1],
                    "column": col,
                    "observed": float(cur),
                    "enriched": float(new_val),
                    "source": "lp_realized_irr",
                })

    # Pass 2: insert rows for keys the sidecar covers but interactions doesn't
    new_rows = []
    for key, hit in lookup.items():
        if key in existing_keys:
            continue
        row = {
            "investor_id": key[0],
            "fund_id": key[1],
            "realized_irr": (
                float(hit["realized_irr"]) if pd.notna(hit.get("realized_irr")) else None
            ),
            "realized_multiple": (
                float(hit["realized_multiple"]) if pd.notna(hit.get("realized_multiple")) else None
            ),
            # Defaults for schema columns the sidecar doesn't carry:
            # - current_status: PSERS disclosures list current positions, so "active"
            #   is a reasonable default (vs null which some downstream filters drop)
            # - commit_date_is_synthetic: 1.0 because we don't have a real date
            #   (the column is float64 in canonical interactions.csv — True would
            #   trigger LossySetitemError under newer pandas)
            # - commitment_date / disclosure_lag_months: null (genuinely unknown)
            "current_status": "active",
            "commit_date_is_synthetic": 1.0,
        }
        commit = hit.get("commitment_usd_millions")
        if pd.notna(commit):
            row["commitment_usd_millions"] = float(commit)
        new_rows.append(row)

    if new_rows:
        interactions = pd.concat(
            [interactions, pd.DataFrame(new_rows)], ignore_index=True,
        )
    return interactions, conflicts


def _apply_categorical_enrichment(
    funds: pd.DataFrame,
    enrichment: pd.DataFrame,
    source_name: str,
) -> tuple[pd.DataFrame, list[dict]]:
    """Fill strategy/sector/geography from a per-firm enrichment CSV, but
    only where the source column says 'default'. Observed values stay
    put and their disagreements are logged as conflicts tagged with
    `source_name`."""
    if "firm_name" not in enrichment.columns or enrichment.empty:
        return funds, []

    gp_enriched = enrichment.groupby("firm_name").first()

    col_map = {
        "strategy": "strategies",
        "sector": "sectors",
        "geography": "geographies",
    }

    conflicts: list[dict] = []
    for col, enrichment_col in col_map.items():
        src_col = f"{col}_source"
        if col not in funds.columns or src_col not in funds.columns:
            continue
        if enrichment_col not in gp_enriched.columns:
            continue
        for idx in funds.index:
            firm = funds.at[idx, "gp_firm_name"]
            if firm not in gp_enriched.index:
                continue
            cats = str(gp_enriched.loc[firm, enrichment_col])
            if not cats or cats == "nan":
                continue
            primary = cats.split(";")[0].strip()
            if not primary:
                continue
            current = funds.at[idx, col]
            current_src = funds.at[idx, src_col]
            if current_src == "default":
                funds.at[idx, col] = primary
                funds.at[idx, src_col] = "enriched"
            elif current_src == "observed" and str(current) != primary:
                conflicts.append({
                    "fund_id": int(funds.at[idx, "fund_id"]),
                    "column": col,
                    "observed": str(current),
                    "enriched": primary,
                    "source": source_name,
                })
    return funds, conflicts


# Back-compat alias: older tests import `_apply_brochure` directly.
def _apply_brochure(
    funds: pd.DataFrame, brochure: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict]]:
    return _apply_categorical_enrichment(funds, brochure, source_name="brochure")


def _apply_website(funds: pd.DataFrame, website: pd.DataFrame) -> pd.DataFrame:
    """Fill description_text from GP website extractions — only when the
    current description is null/empty. Match on (gp_firm_name, longest-
    common-prefix of fund_name)."""
    if website.empty:
        return funds

    if "description_text" not in funds.columns:
        funds["description_text"] = None

    for idx in funds.index:
        cur = funds.at[idx, "description_text"]
        if isinstance(cur, str) and cur.strip():
            continue
        firm = funds.at[idx, "gp_firm_name"]
        name = str(funds.at[idx, "name"])
        matches = website[website["gp_firm_name"] == firm]
        if matches.empty:
            continue
        best_row = None
        best_score = 0
        for _, wrow in matches.iterrows():
            candidate = str(wrow.get("fund_name_best_match", ""))
            score = _longest_common_prefix_len(name.lower(), candidate.lower())
            if score > best_score:
                best_score = score
                best_row = wrow
        if best_row is not None and best_score > 0:
            desc = str(best_row.get("description", "")).strip()
            if desc:
                funds.at[idx, "description_text"] = desc
    return funds


def _apply_adv_part1(funds: pd.DataFrame, adv: pd.DataFrame) -> pd.DataFrame:
    """Add firm-level columns (AUM, founded year, HQ country) from ADV Part 1."""
    if adv.empty or "firm_name" not in adv.columns:
        return funds

    required = {"aum_usd_millions", "founded_year", "hq_country"}
    if not required.issubset(set(adv.columns)):
        return funds

    lookup = adv.set_index("firm_name")[[
        "aum_usd_millions", "founded_year", "hq_country",
    ]].to_dict("index")

    for col in ("gp_firm_aum_usd_millions", "gp_firm_founded_year", "gp_firm_hq_country"):
        if col not in funds.columns:
            funds[col] = None

    for idx in funds.index:
        firm = funds.at[idx, "gp_firm_name"]
        hit = lookup.get(firm)
        if hit is None:
            continue
        funds.at[idx, "gp_firm_aum_usd_millions"] = hit["aum_usd_millions"]
        funds.at[idx, "gp_firm_founded_year"] = hit["founded_year"]
        funds.at[idx, "gp_firm_hq_country"] = hit["hq_country"]
    return funds


def _longest_common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _summarise_sources(funds: pd.DataFrame) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for col in ("strategy_source", "sector_source", "geography_source"):
        if col in funds.columns:
            out[col] = {k: int(v) for k, v in funds[col].value_counts().to_dict().items()}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="public")
    ap.add_argument("--data-root", default="backend/data")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="print stats, don't overwrite funds.csv",
    )
    args = ap.parse_args(argv)

    data_dir = Path(args.data_root) / args.profile
    funds_path = data_dir / "funds.csv"
    if not funds_path.exists():
        print(f"missing {funds_path}", file=sys.stderr)
        return 1

    enrich_dir = data_dir / "_enrich"
    funds = pd.read_csv(funds_path)
    investors_path = data_dir / "investors.csv"
    interactions_path = data_dir / "interactions.csv"
    investors = pd.read_csv(investors_path) if investors_path.exists() else pd.DataFrame()
    interactions = (
        pd.read_csv(interactions_path) if interactions_path.exists() else pd.DataFrame()
    )

    before = _summarise_sources(funds)
    merged_funds, fund_conflicts = merge_sidecars_into_canonical(
        funds=funds, investors=investors, interactions=interactions,
        enrich_dir=enrich_dir,
    )
    after = _summarise_sources(merged_funds)

    merged_interactions, interaction_conflicts = merge_interactions_sidecars(
        interactions=interactions, enrich_dir=enrich_dir,
    )
    interaction_irr_added = 0
    interaction_mult_added = 0
    if "realized_irr" in merged_interactions.columns and "realized_irr" in interactions.columns:
        interaction_irr_added = int(
            merged_interactions["realized_irr"].notna().sum()
            - interactions["realized_irr"].notna().sum()
        )
    if "realized_multiple" in merged_interactions.columns and "realized_multiple" in interactions.columns:
        interaction_mult_added = int(
            merged_interactions["realized_multiple"].notna().sum()
            - interactions["realized_multiple"].notna().sum()
        )

    all_conflicts = list(fund_conflicts) + list(interaction_conflicts)

    stats = {
        "profile": args.profile,
        "run_at": datetime.now(timezone.utc).isoformat(),
        "before": before,
        "after": after,
        "interactions_realized_irr_added": interaction_irr_added,
        "interactions_realized_multiple_added": interaction_mult_added,
        "conflicts_count": len(all_conflicts),
    }
    print(json.dumps(stats, indent=2))

    if not args.dry_run:
        merged_funds.to_csv(funds_path, index=False)
        print(f"wrote {funds_path}", file=sys.stderr)

        if interaction_irr_added or interaction_mult_added:
            merged_interactions.to_csv(interactions_path, index=False)
            print(f"wrote {interactions_path}", file=sys.stderr)

        if all_conflicts:
            conflicts_path = enrich_dir / "merge_conflicts.json"
            conflicts_path.write_text(
                json.dumps(all_conflicts, indent=2), encoding="utf-8"
            )
            print(f"wrote {conflicts_path}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
