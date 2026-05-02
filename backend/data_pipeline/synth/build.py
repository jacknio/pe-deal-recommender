"""CLI driver for the statistical-bootstrap synthetic profile.

Reads cleaned public profile (for distribution fitting + collision checks),
generates 100 LPs x ~5,000 funds x ~15,000 interactions, writes:
  backend/data/synthetic/{investors,funds,interactions}.csv
  backend/data/synthetic/manifest.json
  backend/data/synthetic/baselines/{investors,funds,interactions}.json
  backend/data/synthetic/_calibration_report.json
  backend/data/synthetic/_generator_config.json

Usage (from repo root):
    python -m backend.data_pipeline.synth.build --profile synthetic \
        --n-funds 5000 --seed 42
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from backend.data_pipeline.synth import (
    archetypes, calibration, fit_distributions, fund_generator,
    interaction_generator, names, templates,
)


_FUND_COLUMN_ORDER = [
    "fund_id", "name", "gp_firm_id", "gp_firm_name", "fund_sequence_number",
    "vintage_year", "vintage_half", "target_size_usd_millions", "strategy",
    "sector", "geography", "gp_track_record_irr_percentile",
    "description_text", "ppm_text", "strategy_source", "sector_source",
    "geography_source", "pfid", "gav_usd", "is_master", "master_pfid",
    "adv_state", "adv_country", "target_size_estimated",
]

_INV_COLUMN_ORDER = [
    "investor_id", "name", "type", "country", "region", "risk_profile",
    "aum_usd_millions", "typical_bite_min", "typical_bite_max",
    "data_quality", "ips_text",
]

_INT_COLUMN_ORDER = [
    "investor_id", "fund_id", "commitment_date", "commitment_usd_millions",
    "disclosure_lag_months", "realized_irr", "realized_multiple",
    "current_status",
]


def _build_investors(seed: int) -> pd.DataFrame:
    """Build the 100-LP investors DataFrame."""
    rng = random.Random(seed)
    roots = names.lp_root_pool(archetypes.expected_lp_count(), seed)
    root_iter = iter(roots)
    rows: list[dict] = []
    investor_id = 0
    for arch_key, arch in archetypes.ARCHETYPES.items():
        for _ in range(arch.count):
            row = archetypes.sample_lp_row(arch_key, arch, rng)
            root = next(root_iter)
            row["name"] = names.lp_name_for(arch.name, root)
            row["investor_id"] = investor_id
            rows.append(row)
            investor_id += 1
    df = pd.DataFrame(rows)
    # Attach IPS text from archetype + top strategies
    ips: list[str] = []
    for _, r in df.iterrows():
        arch = archetypes.ARCHETYPES[r["archetype_key"]]
        top = sorted(arch.strategy_weights.items(), key=lambda kv: kv[1], reverse=True)
        top_names = [k for k, _ in top[:3]]
        ips.append(templates.ips_text_for_lp(
            lp_name=r["name"],
            archetype_key=r["archetype_key"],
            aum=r["aum_usd_millions"],
            top_strategies=top_names,
            region=r["region"],
        ))
    df["ips_text"] = ips
    return df


def _enrich_funds_with_descriptions(funds: pd.DataFrame) -> pd.DataFrame:
    descs: list[str] = []
    for _, f in funds.iterrows():
        descs.append(templates.fund_description(
            gp_name=f["gp_firm_name"],
            fund_name=f["name"],
            strategy=f["strategy"],
            sector=f["sector"],
            geography=f["geography"],
            target_size=float(f["target_size_usd_millions"]),
            sequence=int(f["fund_sequence_number"]),
            vintage_year=int(f["vintage_year"]),
        ))
    funds = funds.copy()
    funds["description_text"] = descs
    return funds


def _assert_no_name_collisions(
    inv_df: pd.DataFrame,
    fund_df: pd.DataFrame,
    real_inv: pd.DataFrame,
    real_funds: pd.DataFrame,
    aliases_path: Path,
) -> None:
    banned_lp = set(real_inv["name"].astype(str))
    banned_gp: set[str] = set(real_funds["gp_firm_name"].astype(str).unique())
    # Also include gp_firm_aliases canonical keys if importable
    try:
        from backend.data_pipeline.gp_firm_aliases import CANONICAL_NAMES  # type: ignore
        banned_gp |= set(CANONICAL_NAMES)
    except Exception:
        pass
    names.assert_no_collision(list(inv_df["name"]), banned_lp, "LP names")
    names.assert_no_collision(list(fund_df["gp_firm_name"].unique()), banned_gp, "GP firm names")


def _assert_integrity(inv: pd.DataFrame, funds: pd.DataFrame, ints: pd.DataFrame) -> None:
    assert inv["investor_id"].is_unique, "investor_id not unique"
    assert funds["fund_id"].is_unique, "fund_id not unique"
    assert (inv["typical_bite_max"] >= inv["typical_bite_min"]).all(), "bite max < min"
    assert (inv["aum_usd_millions"] > 0).all(), "AUM not positive"
    assert (funds["target_size_usd_millions"] > 0).all(), "fund target size not positive"
    assert funds["vintage_year"].between(1990, 2027).all(), "vintage out of range"
    assert funds["vintage_half"].isin({"H1", "H2"}).all(), "bad vintage_half"
    assert funds["strategy"].isin({
        "Buyout", "Growth", "Venture", "Credit", "Secondaries",
        "Real Estate", "Infrastructure",
    }).all(), "unknown strategy"
    assert (ints["commitment_usd_millions"] > 0).all(), "commitment not positive"
    assert ints["fund_id"].isin(set(funds["fund_id"])).all(), "orphan fund_id"
    assert ints["investor_id"].isin(set(inv["investor_id"])).all(), "orphan investor_id"
    # Distribution-shape soft checks
    reported_irr = ints["realized_irr"].dropna()
    neg_frac = (reported_irr < 0).mean() if len(reported_irr) else 0.0
    if neg_frac < 0.02:
        raise AssertionError(f"failed_fund_pct floor not met: {neg_frac:.3%} < 2%")


def _write_baselines(profile_dir: Path, inv: pd.DataFrame, funds: pd.DataFrame, ints: pd.DataFrame) -> None:
    # Reuse the canonical implementation in build_dataset.py so the two
    # paths (build_dataset for real data, synth.build for synthetic) write
    # byte-compatible baseline JSONs for /api/drift.
    from backend.data_pipeline.build_dataset import _write_psi_baselines
    (profile_dir / "baselines").mkdir(parents=True, exist_ok=True)
    _write_psi_baselines(profile_dir, inv, funds, ints)


def _dataset_hash(inv: pd.DataFrame, funds: pd.DataFrame, ints: pd.DataFrame) -> str:
    h = hashlib.sha256()
    for df in (inv, funds, ints):
        h.update(df.shape.__repr__().encode())
        h.update(df.to_csv(index=False).encode())
    return h.hexdigest()


def build(
    out_root: Path,
    public_root: Path,
    seed: int,
    n_funds: int,
    today_year: int,
) -> None:
    print(f"[synth.build] seed={seed}  n_funds={n_funds}", flush=True)

    # Load cleaned public for distribution fitting + collision-check base
    real_inv, real_funds, real_ints = fit_distributions.load_cleaned_public(public_root)
    fitted = fit_distributions.fit_on_gold_tier(real_funds, real_ints)
    print(
        f"[synth.build] fit_on_gold_tier: irr_emp_std={fitted.irr_empirical_std:.3f}",
        flush=True,
    )

    # Generate
    inv_df = _build_investors(seed)
    print(f"[synth.build] investors: {len(inv_df)}", flush=True)

    funds_df = fund_generator.generate_funds(n_funds=n_funds, seed=seed, today_year=today_year)
    funds_df = _enrich_funds_with_descriptions(funds_df)
    print(f"[synth.build] funds: {len(funds_df)}", flush=True)

    ints_df = interaction_generator.generate_interactions(
        investors=inv_df, funds=funds_df, seed=seed, today_year=today_year,
    )
    print(f"[synth.build] interactions: {len(ints_df)}", flush=True)

    # Integrity + collision checks
    _assert_no_name_collisions(
        inv_df, funds_df, real_inv, real_funds,
        aliases_path=Path("backend/data_pipeline/gp_firm_aliases.py"),
    )
    _assert_integrity(inv_df, funds_df, ints_df)
    print("[synth.build] integrity + collision checks PASS", flush=True)

    # Drop internal helper columns before writing
    inv_out = inv_df.drop(columns=["archetype_key", "lp_skill"], errors="ignore")
    inv_out = inv_out[_INV_COLUMN_ORDER]
    funds_out = funds_df[_FUND_COLUMN_ORDER]
    ints_out = ints_df[_INT_COLUMN_ORDER]

    # Write CSVs
    profile_dir = out_root
    profile_dir.mkdir(parents=True, exist_ok=True)
    inv_out.to_csv(profile_dir / "investors.csv", index=False)
    funds_out.to_csv(profile_dir / "funds.csv", index=False)
    ints_out.to_csv(profile_dir / "interactions.csv", index=False)

    _write_baselines(profile_dir, inv_out, funds_out, ints_out)

    # Manifest
    dh = _dataset_hash(inv_out, funds_out, ints_out)
    reported = ints_out["realized_irr"].dropna()
    failed_fund_pct = float((reported < 0).mean()) if len(reported) else 0.0
    manifest = {
        "schema_version": "v1",
        "profile": "synthetic",
        "dataset_hash": dh,
        "row_counts": {
            "investors": len(inv_out),
            "funds": len(funds_out),
            "interactions": len(ints_out),
        },
        "built_at": datetime.now(timezone.utc).isoformat(),
        "include_ppm_text": False,
        "failed_fund_pct": failed_fund_pct,
        "is_synthetic": True,
        "generator_version": "1.0",
        "generator_seed": seed,
        "profile_type": "statistical_bootstrap",
    }
    (profile_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Calibration report
    report = calibration.calibration_report(
        real_funds, real_ints, funds_out, ints_out,
    )
    (profile_dir / "_calibration_report.json").write_text(json.dumps(report, indent=2))

    # Generator config
    generator_config = {
        "seed": seed,
        "n_funds_target": n_funds,
        "archetype_counts": {k: a.count for k, a in archetypes.ARCHETYPES.items()},
        "strategy_mix_target": {
            s: p for s, p in __import__(
                "backend.data_pipeline.synth.outcome_model",
                fromlist=["STRATEGY_MIX"],
            ).STRATEGY_MIX.items()
        },
        "vintage_deltas": __import__(
            "backend.data_pipeline.synth.outcome_model", fromlist=["VINTAGE_DELTA"],
        ).VINTAGE_DELTA,
    }
    (profile_dir / "_generator_config.json").write_text(json.dumps(generator_config, indent=2, default=str))

    print(
        f"[synth.build] wrote profile to {profile_dir}\n"
        f"  rows: {len(inv_out)} investors / {len(funds_out)} funds / {len(ints_out)} interactions\n"
        f"  dataset_hash: {dh[:12]}...\n"
        f"  failed_fund_pct: {failed_fund_pct:.3%}\n"
        f"  calibration verdicts: {report['verdicts']}",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="synthetic")
    ap.add_argument("--data-root", default="backend/data")
    ap.add_argument("--public-root", default="backend/data/public",
                    help="cleaned public profile used for distribution fitting")
    ap.add_argument("--n-funds", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--today-year", type=int, default=2026)
    ap.add_argument("--allow-large", action="store_true",
                    help="opt-in to --n-funds > 50,000 (resource guardrail)")
    args = ap.parse_args()

    # DoS guardrail: cap default --n-funds to 50k. The interaction
    # generator is roughly O(n_LP * n_funds) and the calibration NN
    # comparison is O(n_funds * sample). 50k funds is already 10x the
    # design target of 5k.
    if args.n_funds > 50_000 and not args.allow_large:
        print(
            f"--n-funds={args.n_funds} exceeds the 50,000 default ceiling. "
            f"Pass --allow-large to override.",
            file=sys.stderr,
        )
        return 2

    out_root = Path(args.data_root) / args.profile
    public_root = Path(args.public_root)
    if not public_root.exists():
        print(f"public profile missing at {public_root}", file=sys.stderr)
        return 1

    build(
        out_root=out_root,
        public_root=public_root,
        seed=args.seed,
        n_funds=args.n_funds,
        today_year=args.today_year,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
