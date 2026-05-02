"""Dataset builder — combines scrapes + enrichers into Profile Contract v1 CSVs.

Usage:
    python -m backend.data_pipeline.build_dataset --profile public
    python -m backend.data_pipeline.build_dataset --profile public --include-ppm
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from backend.data_pipeline import enrich_text_descriptions, enrich_text_ips, enrich_text_ppm
from backend.data_pipeline.scrape_calpers import CalPERSScraper
from backend.data_pipeline.scrape_form_d import FormDScraper
from backend.data_pipeline.scrape_fred import FREDScraper
from backend.data_pipeline.scrape_pension_florida_sba import FloridaSBAScraper
from backend.data_pipeline.scrape_pension_nyscrf import NYSCRFScraper
from backend.data_pipeline.scrape_pension_oregon import OregonPERFScraper
from backend.data_pipeline.scrape_pension_psers import PSERSScraper
from backend.data_pipeline.scrape_pension_wsib import WSIBScraper
# NOTE: Texas TRS is intentionally omitted — fund-level partnership holdings
# are not publicly published. Open-records request required for detailed data,
# so Texas TRS is skipped for the public profile.

# US state/municipal pensions (Phase 3 Agent A)
from backend.data_pipeline.scrape_pension_colorado_pera import ColoradoPERAScraper
from backend.data_pipeline.scrape_pension_nj_doi import NJDOIScraper
from backend.data_pipeline.scrape_pension_minnesota_sbi import MinnesotaSBIScraper
from backend.data_pipeline.scrape_pension_virginia_vrs import VirginiaVRSScraper
from backend.data_pipeline.scrape_pension_illinois_trs import IllinoisTRSScraper
from backend.data_pipeline.scrape_pension_maryland_srps import MarylandSRPSScraper
from backend.data_pipeline.scrape_pension_tennessee_tcrs import TennesseeTCRSScraper
from backend.data_pipeline.scrape_pension_wisconsin_swib import WisconsinSWIBScraper
from backend.data_pipeline.scrape_pension_calstrs import CalSTRSScraper
from backend.data_pipeline.scrape_pension_lacera import LACERAScraper
from backend.data_pipeline.scrape_pension_sfers import SFERSScraper
from backend.data_pipeline.scrape_pension_nycers import NYCERSScraper
from backend.data_pipeline.scrape_pension_nyc_trs import NYCTRSScraper
from backend.data_pipeline.scrape_pension_sdcera import SDCERAScraper
from backend.data_pipeline.scrape_pension_ohio_strs import OhioSTRSScraper
from backend.data_pipeline.scrape_pension_arizona_srs import ArizonaSRSScraper

# Canadian plans (Phase 3 Agent B — forward-compatible stubs)
from backend.data_pipeline.scrape_pension_cppib import CPPIBScraper
from backend.data_pipeline.scrape_pension_otpp import OTPPScraper
from backend.data_pipeline.scrape_pension_omers import OMERSScraper
from backend.data_pipeline.scrape_pension_psp_investments import PSPInvestmentsScraper
from backend.data_pipeline.scrape_pension_bci import BCIScraper
from backend.data_pipeline.scrape_pension_aimco import AIMCoScraper
from backend.data_pipeline.scrape_pension_cdpq import CDPQScraper
from backend.data_pipeline.scrape_pension_hoopp import HOOPPScraper

# Nordic + Ireland (Phase 3 Agent C)
from backend.data_pipeline.scrape_pension_isif import ISIFScraper
from backend.data_pipeline.scrape_pension_ap6 import AP6Scraper

# Asia-Pacific (Phase 3 Agent D)
from backend.data_pipeline.scrape_pension_nz_super import NZSuperScraper
from backend.data_pipeline.scrape_pension_australian_super import AustralianSuperScraper
from backend.data_pipeline.scrape_pension_unisuper import UniSuperScraper
from backend.data_pipeline.scrape_pension_aware_super import AwareSuperScraper
from backend.data_pipeline.scrape_pension_future_fund_au import FutureFundAUScraper
from backend.data_pipeline.scrape_pension_korea_nps import KoreaNPSScraper

# UK LGPS pools (Phase 3 Agent E)
from backend.data_pipeline.scrape_pension_brunel import BrunelScraper
from backend.data_pipeline.scrape_pension_border_to_coast import BorderToCoastScraper


INVESTOR_TYPE_LOOKUP = {
    "CalPERS": "Pension",
    "CalSTRS": "Pension",
    "NYSCRF": "Pension",
    "WSIB": "Pension",
    "Oregon PERF": "Pension",
    "PSERS": "Pension",
    "Florida SBA": "Pension",
    "Texas TRS": "Pension",
}

# ISO-3 country code per LP name. Drives the new `country` column.
COUNTRY_LOOKUP: dict[str, str] = {
    # US (existing + new in Phase 3)
    "CalPERS": "USA", "CalSTRS": "USA", "NYSCRF": "USA", "WSIB": "USA", "Florida SBA": "USA",
    "Oregon PERF": "USA", "PSERS": "USA", "NJ DOI": "USA",
    "Massachusetts PRIT": "USA", "Virginia Retirement System": "USA",
    "Maryland SRPS": "USA", "Ohio STRS": "USA", "Ohio PERS": "USA",
    "Illinois TRS": "USA", "Colorado PERA": "USA", "Arizona SRS": "USA",
    "Wisconsin SWIB": "USA", "Tennessee TCRS": "USA", "Minnesota SBI": "USA",
    "LACERA": "USA", "SFERS": "USA", "NYCERS": "USA", "NYC TRS": "USA",
    "SDCERA": "USA",
    # Canada
    "CPPIB": "CAN", "OTPP": "CAN", "OMERS": "CAN", "PSP Investments": "CAN",
    "BCI": "CAN", "AIMCo": "CAN", "CDPQ": "CAN", "HOOPP": "CAN",
    # Nordic + Ireland
    "NBIM": "NOR",
    "AP1": "SWE", "AP2": "SWE", "AP3": "SWE", "AP4": "SWE", "AP6": "SWE", "AP7": "SWE",
    "Varma": "FIN", "Ilmarinen": "FIN",
    "ISIF": "IRL",
    # Asia-Pacific
    "NZ Super": "NZL",
    "Future Fund": "AUS", "AustralianSuper": "AUS",
    "UniSuper": "AUS", "Aware Super": "AUS",
    "Korea NPS": "KOR",
    # UK LGPS pools
    "Brunel Pension Partnership": "GBR", "Border to Coast": "GBR",
    "London CIV": "GBR", "LGPS Central": "GBR",
    "LPP": "GBR", "ACCESS Pool": "GBR",
}

# Broad region bucket — drives the `region` column.
REGION_LOOKUP: dict[str, str] = {
    "USA": "North America", "CAN": "North America",
    "NOR": "Europe", "SWE": "Europe", "FIN": "Europe",
    "IRL": "Europe", "GBR": "Europe",
    "NZL": "Asia-Pacific", "AUS": "Asia-Pacific", "KOR": "Asia-Pacific",
}

# Investor type — "Sovereign" for NBIM + ISIF, "Pension" for everything else by default.
SOVEREIGN_OVERRIDE = {"NBIM", "ISIF"}


def _hash_dataframes(*dfs: pd.DataFrame) -> str:
    h = hashlib.sha256()
    for df in dfs:
        h.update(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    return h.hexdigest()


def _derive_bite_sizes(
    investors: pd.DataFrame, interactions: pd.DataFrame
) -> pd.DataFrame:
    """Replace typical_bite_min / typical_bite_max with p10 / p90 of
    each LP's OBSERVED commitment distribution. Only applies to LPs
    with >= 10 resolved commitments — below that, the percentiles
    are too noisy. LPs with no commitment_usd_millions data (WSIB,
    AP6, Aware Super, Border to Coast today) keep their existing
    values as honest "insufficient data".

    Motivation: scraper defaults badly under-represent reality
    (CalPERS has committed up to $2B but the scraper-default max is
    $400M), which made the bite-fit scoring feature wrongly penalize
    real LP ↔ fund matches. Derive from ground truth instead.
    """
    if "commitment_usd_millions" not in interactions.columns:
        return investors
    ia = interactions.copy()
    ia["commitment_usd_millions"] = pd.to_numeric(
        ia["commitment_usd_millions"], errors="coerce"
    )
    grp = (
        ia.dropna(subset=["commitment_usd_millions"])
          .groupby("investor_id")["commitment_usd_millions"]
    )
    stats = grp.agg(
        n="count",
        p10=lambda x: x.quantile(0.10),
        p90=lambda x: x.quantile(0.90),
    )
    strong = stats[stats["n"] >= 10]
    if strong.empty:
        return investors
    inv = investors.copy()
    for lp_id, row in strong.iterrows():
        mask = inv["investor_id"] == lp_id
        inv.loc[mask, "typical_bite_min"] = round(float(row["p10"]), 1)
        inv.loc[mask, "typical_bite_max"] = round(float(row["p90"]), 1)
    return inv


def _assign_gp_irr_percentile(
    funds: pd.DataFrame, interactions: pd.DataFrame
) -> pd.DataFrame:
    """Replace the 0.5 gp_track_record_irr_percentile sentinel with
    per-GP median realized IRR ranked globally. Only for GPs with
    >= 3 resolved IRRs; weaker GPs keep 0.5 (recommender_v1 already
    hides the 0.5 sentinel in UI via an abs-tolerance check)."""
    if "realized_irr" not in interactions.columns:
        return funds
    joined = interactions.merge(
        funds[["fund_id", "gp_firm_id"]], on="fund_id", how="left"
    )
    joined["realized_irr"] = pd.to_numeric(
        joined["realized_irr"], errors="coerce"
    )
    by_gp = (
        joined.dropna(subset=["realized_irr"])
              .groupby("gp_firm_id")["realized_irr"]
              .agg(median="median", count="count")
    )
    strong = by_gp[by_gp["count"] >= 3].copy()
    if strong.empty:
        return funds
    strong["pct"] = strong["median"].rank(pct=True)
    pct_map = strong["pct"].to_dict()
    funds = funds.copy()
    funds["gp_track_record_irr_percentile"] = (
        funds["gp_firm_id"].map(pct_map).fillna(0.5)
    )
    return funds


def _failed_fund_pct(interactions: pd.DataFrame) -> float:
    """Fraction of interactions whose realized IRR is known and negative.

    The goal of this signal is to catch a scraper bug where an LP's "failed
    fund" rows were silently filtered — e.g. by dropping N/M entries instead
    of coercing them to NaN. Denominator is the number of interactions with
    a known (non-null) realized_irr; young or active funds without a
    resolved IRR are excluded.

    "Negative" (IRR < 0) is the right threshold because real PE has very few
    catastrophic (<-10%) losers — CalPERS' current tail is ~1% at that bar
    — but ~7% of its funds end up negative, a stable order-of-magnitude
    signal we can regression-test against.
    """
    if "realized_irr" not in interactions.columns or len(interactions) == 0:
        return 0.0
    irr = pd.to_numeric(interactions["realized_irr"], errors="coerce")
    known = irr.dropna()
    if len(known) == 0:
        return 0.0
    negative = (known < 0.0).sum()
    return float(negative / len(known))


def _build_investors(
    pension_dfs: list[pd.DataFrame],
    interactions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per unique lp_name across all pension scrapes.

    `data_quality` is computed from the LP's own interactions:
      - full    : >= 50% of LP's rows have both realized_irr AND realized_multiple
      - partial : >= 50% have committed_$ + vintage_year but realized fields may be NaN
      - thin    : fewer than 3 interactions OR < 50% have committed_$
    """
    rows: list[dict] = []
    seen: set[str] = set()
    next_id = 0
    for df in pension_dfs:
        if df.empty or "lp_name" not in df.columns:
            continue
        lp_name = df["lp_name"].iloc[0]
        if lp_name in seen:
            continue
        seen.add(lp_name)
        committed = df.get("capital_committed", pd.Series([0.0], dtype=float))
        committed = pd.to_numeric(committed, errors="coerce").dropna()
        country = COUNTRY_LOOKUP.get(lp_name, "USA")
        region = REGION_LOOKUP.get(country, "North America")
        inv_type = "Sovereign" if lp_name in SOVEREIGN_OVERRIDE else INVESTOR_TYPE_LOOKUP.get(lp_name, "Pension")
        rows.append({
            "investor_id": next_id,
            "name": lp_name,
            "type": inv_type,
            "country": country,
            "region": region,
            "risk_profile": "Moderate",
            "aum_usd_millions": float(committed.sum() / 1_000_000) if not committed.empty else 0.0,
            "typical_bite_min": float(committed.quantile(0.25) / 1_000_000) if not committed.empty else 0.0,
            "typical_bite_max": float(committed.quantile(0.75) / 1_000_000) if not committed.empty else 0.0,
        })
        next_id += 1
    inv_df = pd.DataFrame(rows, columns=[
        "investor_id", "name", "type", "country", "region", "risk_profile",
        "aum_usd_millions", "typical_bite_min", "typical_bite_max",
    ])
    # Compute data_quality from interactions presence; falls through to "thin" on missing.
    # Pre-group interactions once so each LP's lookup is O(1) rather than O(n_interactions).
    if interactions is None or interactions.empty or "investor_id" not in interactions.columns:
        inv_df["data_quality"] = "thin"
    else:
        groups: dict[int, pd.DataFrame] = {
            int(k): v for k, v in interactions.groupby("investor_id")
        }
        inv_df["data_quality"] = inv_df["investor_id"].map(
            lambda iid: _compute_quality_tier(groups.get(int(iid), pd.DataFrame()))
        )
    return inv_df


def _compute_quality_tier(sub: pd.DataFrame) -> str:
    """Classify an LP's data quality from its pre-filtered interactions slice.

    Args:
        sub: Rows from interactions that belong to a single investor.
             May be an empty DataFrame (investor has no interactions at all).

    Returns:
        "full"    — >= 50 % of rows have both realized_irr AND realized_multiple
        "partial" — >= 50 % of rows have commitment_usd_millions
        "thin"    — fewer than 3 interactions, or < 50 % have committed_$
    """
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


def _build_funds(
    pension_dfs: list[pd.DataFrame],
    form_d_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Dedupe fund rows on (fund_name, vintage_year). Populate what we can.

    Args:
        pension_dfs: List of scraped pension DataFrames with at minimum
            ``fund_name`` and ``vintage_year`` columns.
        form_d_df: Optional Form D raw DataFrame from EDGAR. Columns expected:
            ``name``, ``vintage_year``, ``vintage_half``, ``gp_firm_name_raw``.
            Form D rows are appended after pension rows and deduped on
            (name, vintage_year) against what is already present.
            IRR / cash flow fields are left as NaN for Form D rows — they do
            not produce investor interactions (no LP commitment data), but they
            do enrich the fund catalogue.
    """
    # Note: companion columns `strategy_source`, `sector_source`,
    # `geography_source` (observed|default) and `commit_date_is_synthetic`
    # (on interactions.csv) are stamped post-hoc by
    # `backend.data_pipeline.data_quality_flags` because raw scrapes are
    # gitignored and cannot always be rebuilt. Downstream LGBM training
    # consumes the source columns to keep defaulted rows from colliding
    # with genuine Buyout / Diversified / US labels.
    _FUND_SCHEMA = [
        "fund_id", "name", "gp_firm_id", "gp_firm_name",
        "fund_sequence_number", "vintage_year", "vintage_half",
        "target_size_usd_millions", "strategy", "sector", "geography",
        "gp_track_record_irr_percentile", "description_text",
    ]

    all_rows: list[pd.DataFrame] = []
    for df in pension_dfs:
        if df.empty or "fund_name" not in df.columns:
            continue
        all_rows.append(df[["fund_name", "vintage_year"]].copy())

    if not all_rows and (form_d_df is None or form_d_df.empty):
        return pd.DataFrame(columns=_FUND_SCHEMA)

    if all_rows:
        merged = pd.concat(all_rows, ignore_index=True)
        # Normalise vintage_year: coerce non-numeric, fill NaN with 0
        merged["vintage_year"] = pd.to_numeric(merged["vintage_year"], errors="coerce").fillna(0).astype(int)
        # Dedup on a canonical name that strips trailing legal suffixes
        # (LP / L.P. / LLC / Inc / Ltd) so "X, L.P." and "X LP" collapse.
        from backend.data_pipeline.dedup_funds import canonical_fund_name
        merged["_canon"] = merged["fund_name"].map(canonical_fund_name)
        merged = (
            merged.drop_duplicates(subset=["_canon", "vintage_year"])
                  .drop(columns=["_canon"])
                  .reset_index(drop=True)
        )
    else:
        merged = pd.DataFrame(columns=["fund_name", "vintage_year"])

    # Append Form D funds — they enrich the catalogue but carry no LP data
    if form_d_df is not None and not form_d_df.empty and "name" in form_d_df.columns:
        # Build a minimal pension-shaped slice for Form D rows so we can concat
        fd_subset = form_d_df[["name", "vintage_year"]].copy()
        fd_subset = fd_subset.rename(columns={"name": "fund_name"})
        fd_subset["vintage_year"] = pd.to_numeric(fd_subset["vintage_year"], errors="coerce")
        fd_subset = fd_subset.dropna(subset=["fund_name", "vintage_year"])
        fd_subset["vintage_year"] = fd_subset["vintage_year"].astype(int)

        if not fd_subset.empty:
            # Existing (name, vintage_year) pairs — used for dedup
            existing_keys: set[tuple[str, int]] = set(
                zip(merged["fund_name"].astype(str), merged["vintage_year"].astype(int))
            )
            fd_new = fd_subset[
                ~fd_subset.apply(
                    lambda r: (str(r["fund_name"]), int(r["vintage_year"])) in existing_keys,
                    axis=1,
                )
            ].copy()
            if not fd_new.empty:
                print(
                    f"[build_funds] appending {len(fd_new)} Form D funds "
                    f"(deduped from {len(fd_subset)} total)",
                    file=sys.stderr,
                )
                merged = pd.concat([merged, fd_new], ignore_index=True)

    merged = merged.reset_index(drop=True)
    merged["fund_id"] = merged.index
    # GP firm name: crude first-word fallback, upgraded immediately below.
    merged["gp_firm_name"] = merged["fund_name"].astype(str).str.split(" ").str[0].fillna("Unknown")
    # Upgrade to multi-word stem where possible — enrich_funds._extract_gp
    # cuts at stopwords like "Partners"/"Capital"/"Fund" so "Silver Lake
    # Partners III" yields "Silver Lake" instead of "Silver". Only overwrite
    # when the extracted form is longer (protects single-word firms).
    from backend.data_pipeline.enrich_funds import _extract_gp
    import re as _re_gp
    def _better_gp(name: str, current: str) -> str:
        extracted = _extract_gp(name or "")
        if extracted and len(extracted) > len(current or ""):
            return extracted
        # A3: if crude split gave a pure-digit stem ("1209" from
        # "1209 Capital Fund III"), strip leading numeric tokens and
        # retry _extract_gp — rescues year-leading fund names.
        if (current or "").isdigit():
            stripped = _re_gp.sub(r"^\s*\d+\s+", "", name or "", count=1)
            extracted2 = _extract_gp(stripped)
            if extracted2:
                return extracted2
        return current or "Unknown"
    merged["gp_firm_name"] = [
        _better_gp(n, g)
        for n, g in zip(merged["fund_name"].astype(str), merged["gp_firm_name"])
    ]
    # Canonicalize via the curated alias map ("Thoma" → "Thoma Bravo",
    # "Hellman" → "Hellman & Friedman", Blackstone/Apollo variants
    # collapsed to their parent). Also dense-reencodes gp_firm_id.
    from backend.data_pipeline.gp_firm_aliases import rewrite_funds as _alias_rewrite
    merged, _alias_stats = _alias_rewrite(merged)
    print(
        f"[build_dataset] gp_firm_aliases: "
        f"{_alias_stats['unique_firms_before']} -> "
        f"{_alias_stats['unique_firms_after']} unique firms",
        file=sys.stderr,
    )
    # A1: derive sequence from fund name ("VIII"→8, "XIII"→13).
    # Falls back to 1 when no Roman/Arabic marker is found.
    from backend.data_pipeline.enrich_funds import _extract_sequence
    merged["fund_sequence_number"] = [
        _extract_sequence(n) or 1
        for n in merged["fund_name"].astype(str)
    ]
    merged["vintage_half"] = "H1"
    merged["target_size_usd_millions"] = 0.0
    merged["strategy"] = "Buyout"
    merged["sector"] = "Diversified"
    merged["geography"] = "US"
    merged["gp_track_record_irr_percentile"] = 0.5
    merged["description_text"] = ""
    merged = merged.rename(columns={"fund_name": "name"})
    return merged[_FUND_SCHEMA]


def _build_interactions(
    pension_dfs: list[pd.DataFrame],
    investors: pd.DataFrame,
    funds: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []
    inv_lookup = dict(zip(investors["name"], investors["investor_id"]))
    # Fund key: (name, vintage_year) → fund_id
    fund_lookup = {
        (row["name"], int(row["vintage_year"])): int(row["fund_id"])
        for _, row in funds.iterrows()
    }
    for df in pension_dfs:
        if df.empty or "lp_name" not in df.columns:
            continue
        for _, r in df.iterrows():
            lp_name = r.get("lp_name")
            if lp_name not in inv_lookup:
                continue
            try:
                vy = int(r.get("vintage_year"))
            except (ValueError, TypeError):
                continue
            fund_id = fund_lookup.get((r.get("fund_name"), vy))
            if fund_id is None:
                continue
            rows.append({
                "investor_id": inv_lookup[lp_name],
                "fund_id": fund_id,
                "commitment_date": f"{vy}-01-01",
                "commitment_usd_millions": float(r.get("capital_committed", 0.0) or 0.0) / 1_000_000,
                "disclosure_lag_months": 12,
                "realized_irr": float(r.get("net_irr", float("nan"))) if pd.notna(r.get("net_irr")) else float("nan"),
                "realized_multiple": float(r.get("investment_multiple", float("nan"))) if pd.notna(r.get("investment_multiple")) else float("nan"),
                "current_status": "Active",
            })
    return pd.DataFrame(rows, columns=[
        "investor_id", "fund_id", "commitment_date",
        "commitment_usd_millions", "disclosure_lag_months",
        "realized_irr", "realized_multiple", "current_status",
    ])


def _write_psi_baselines(
    profile_dir: Path,
    investors: pd.DataFrame,
    funds: pd.DataFrame,
    interactions: pd.DataFrame,
) -> None:
    baseline_dir = profile_dir / "baselines"
    baseline_dir.mkdir(exist_ok=True)
    for name, df in [("investors", investors), ("funds", funds), ("interactions", interactions)]:
        numeric = df.select_dtypes(include=[np.number])
        if numeric.empty:
            continue
        (baseline_dir / f"{name}.json").write_text(
            json.dumps(numeric.describe().to_dict(), indent=2, default=str)
        )


def _safe_run(scraper, label: str) -> pd.DataFrame:
    try:
        return scraper.run()
    except Exception as e:
        print(f"[skip] {label}: {e}", file=sys.stderr)
        return pd.DataFrame()


def build(profile: str, output_root: Path, form_d_years: tuple[int, int] = (2014, 2024)) -> None:
    profile_dir = output_root / profile
    profile_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = profile_dir / "_scrapes"
    raw_dir.mkdir(exist_ok=True)

    # 1. Run scrapers (fail-safe)
    # Form D: capture its DataFrame so we can wire it into the fund catalogue.
    form_d_df = _safe_run(
        FormDScraper(raw_dir, start_year=form_d_years[0], end_year=form_d_years[1]),
        "FormD",
    )
    _safe_run(FREDScraper(raw_dir), "FRED")
    calpers_df = _safe_run(CalPERSScraper(raw_dir), "CalPERS")
    nyscrf_df = _safe_run(NYSCRFScraper(raw_dir), "NYSCRF")
    wsib_df = _safe_run(WSIBScraper(raw_dir), "WSIB")
    florida_df = _safe_run(FloridaSBAScraper(raw_dir), "FloridaSBA")
    oregon_df = _safe_run(OregonPERFScraper(raw_dir), "OregonPERF")
    psers_df = _safe_run(PSERSScraper(raw_dir), "PSERS")
    # Texas TRS: no scraper — requires an open-records request; skipped here.

    # ── Phase 3 Agent A: US state/municipal ────────────────────────────
    colorado_pera_df = _safe_run(ColoradoPERAScraper(raw_dir), "Colorado PERA")
    nj_doi_df = _safe_run(NJDOIScraper(raw_dir), "NJ DOI")
    minnesota_sbi_df = _safe_run(MinnesotaSBIScraper(raw_dir), "Minnesota SBI")
    virginia_vrs_df = _safe_run(VirginiaVRSScraper(raw_dir), "Virginia VRS")
    illinois_trs_df = _safe_run(IllinoisTRSScraper(raw_dir), "Illinois TRS")
    maryland_srps_df = _safe_run(MarylandSRPSScraper(raw_dir), "Maryland SRPS")
    tennessee_tcrs_df = _safe_run(TennesseeTCRSScraper(raw_dir), "Tennessee TCRS")
    wisconsin_swib_df = _safe_run(WisconsinSWIBScraper(raw_dir), "Wisconsin SWIB")
    calstrs_df = _safe_run(CalSTRSScraper(raw_dir), "CalSTRS")
    lacera_df = _safe_run(LACERAScraper(raw_dir), "LACERA")
    sfers_df = _safe_run(SFERSScraper(raw_dir), "SFERS")
    nycers_df = _safe_run(NYCERSScraper(raw_dir), "NYCERS")
    nyc_trs_df = _safe_run(NYCTRSScraper(raw_dir), "NYC TRS")
    sdcera_df = _safe_run(SDCERAScraper(raw_dir), "SDCERA")
    ohio_strs_df = _safe_run(OhioSTRSScraper(raw_dir), "Ohio STRS")
    arizona_srs_df = _safe_run(ArizonaSRSScraper(raw_dir), "Arizona SRS")

    # ── Phase 3 Agent B: Canadian plans ────────────────────────────────
    cppib_df = _safe_run(CPPIBScraper(raw_dir), "CPPIB")
    otpp_df = _safe_run(OTPPScraper(raw_dir), "OTPP")
    omers_df = _safe_run(OMERSScraper(raw_dir), "OMERS")
    psp_df = _safe_run(PSPInvestmentsScraper(raw_dir), "PSP Investments")
    bci_df = _safe_run(BCIScraper(raw_dir), "BCI")
    aimco_df = _safe_run(AIMCoScraper(raw_dir), "AIMCo")
    cdpq_df = _safe_run(CDPQScraper(raw_dir), "CDPQ")
    hoopp_df = _safe_run(HOOPPScraper(raw_dir), "HOOPP")

    # ── Phase 3 Agent C: Nordic + Ireland ──────────────────────────────
    isif_df = _safe_run(ISIFScraper(raw_dir), "ISIF")
    ap6_df = _safe_run(AP6Scraper(raw_dir), "AP6")

    # ── Phase 3 Agent D: Asia-Pacific ──────────────────────────────────
    nz_super_df = _safe_run(NZSuperScraper(raw_dir), "NZ Super")
    australian_super_df = _safe_run(AustralianSuperScraper(raw_dir), "AustralianSuper")
    unisuper_df = _safe_run(UniSuperScraper(raw_dir), "UniSuper")
    aware_super_df = _safe_run(AwareSuperScraper(raw_dir), "Aware Super")
    future_fund_au_df = _safe_run(FutureFundAUScraper(raw_dir), "Future Fund")
    korea_nps_df = _safe_run(KoreaNPSScraper(raw_dir), "Korea NPS")

    # ── Phase 3 Agent E: UK LGPS pools ─────────────────────────────────
    brunel_df = _safe_run(BrunelScraper(raw_dir), "Brunel Pension Partnership")
    border_to_coast_df = _safe_run(BorderToCoastScraper(raw_dir), "Border to Coast")

    pension_dfs = [
        # Original 6
        calpers_df, nyscrf_df, wsib_df, florida_df, oregon_df, psers_df,
        # Phase 3 Agent A: US state/municipal
        colorado_pera_df, nj_doi_df, minnesota_sbi_df, virginia_vrs_df,
        illinois_trs_df, maryland_srps_df, tennessee_tcrs_df, wisconsin_swib_df,
        calstrs_df, lacera_df, sfers_df, nycers_df, nyc_trs_df, sdcera_df, ohio_strs_df,
        arizona_srs_df,
        # Phase 3 Agent B: Canadian plans
        cppib_df, otpp_df, omers_df, psp_df, bci_df, aimco_df, cdpq_df, hoopp_df,
        # Phase 3 Agent C: Nordic + Ireland
        isif_df, ap6_df,
        # Phase 3 Agent D: Asia-Pacific
        nz_super_df, australian_super_df, unisuper_df, aware_super_df,
        future_fund_au_df, korea_nps_df,
        # Phase 3 Agent E: UK LGPS pools
        brunel_df, border_to_coast_df,
    ]

    print(
        f"[build] per-scraper rows — "
        f"CalPERS:{len(calpers_df)} "
        f"NYSCRF:{len(nyscrf_df)} "
        f"WSIB:{len(wsib_df)} "
        f"Florida SBA:{len(florida_df)} "
        f"Oregon PERF:{len(oregon_df)} "
        f"PSERS:{len(psers_df)} "
        f"FormD:{len(form_d_df)}",
        file=sys.stderr,
    )

    # 2. Build investors / funds / interactions
    # Two-pass: build investors w/ id mapping, then interactions, then recompute
    # investors with interactions to fill data_quality.
    investors_stub = _build_investors(pension_dfs, interactions=None)
    funds = _build_funds(pension_dfs, form_d_df=form_d_df)
    interactions = _build_interactions(pension_dfs, investors_stub, funds)
    investors = _build_investors(pension_dfs, interactions=interactions)

    # 3. Enrich text
    investors = enrich_text_ips.enrich(investors)
    funds = enrich_text_descriptions.enrich(funds)
    funds = enrich_text_ppm.enrich(funds, profile_dir)

    # 3b. Merge enrichment sidecars into funds.
    # merge_sidecars_into_canonical reads brochure_strategies.csv,
    # gp_known_profile.csv, gp_website_fund_desc.csv, and sec_adv_part1.csv
    # from profile_dir/_enrich and fills cells where strategy_source /
    # sector_source / geography_source equals "default". Source columns
    # must exist on the funds frame or the merge silently skips
    # (merge_enrichments.py:302), so initialize them here. Priority
    # chain inside the merge: observed > brochure > gp_known_profile >
    # default.
    for col in ("strategy", "sector", "geography"):
        src_col = f"{col}_source"
        if src_col not in funds.columns:
            funds[src_col] = "default"

    enrich_dir = profile_dir / "_enrich"
    # Rebuild the gp_known_profile sidecar from the current PROFILES
    # list so seed changes take effect without a separate build step.
    from backend.data_pipeline import seed_gp_known_profile
    seed_gp_known_profile.build(enrich_dir)

    from backend.data_pipeline.merge_enrichments import merge_sidecars_into_canonical
    funds, enrich_conflicts = merge_sidecars_into_canonical(
        funds, investors, interactions, enrich_dir=enrich_dir,
    )
    if enrich_conflicts:
        print(
            f"[build_dataset] enrichment merge: {len(enrich_conflicts)} "
            f"observed-vs-sidecar conflicts (observed kept)",
            file=sys.stderr,
        )

    # 4. Validate failed-fund coverage (only when we have ≥ 100 resolved IRRs
    # — otherwise the denominator is too small to reason about).
    # Threshold is 2% (real PE distribution has ~5-10% negative-IRR funds;
    # 2% is the lower-bound alarm level — below that we almost certainly
    # silently filtered the failures out).
    failed_pct = _failed_fund_pct(interactions)
    resolved_irr_count = (
        int(pd.to_numeric(interactions["realized_irr"], errors="coerce").notna().sum())
        if "realized_irr" in interactions.columns and len(interactions) > 0
        else 0
    )
    if resolved_irr_count >= 100 and failed_pct < 0.02:
        raise RuntimeError(
            f"Failed-fund coverage {failed_pct:.3f} < 0.02 with "
            f"{resolved_irr_count} resolved IRRs. Scrape may have silently "
            "filtered failed funds. Check scraper logic."
        )

    # 5. Write CSVs (with defense-in-depth filter: drop funds whose names
    # look like PDF bleed-through — embedded newlines, >120 chars, or
    # balance-sheet phrases that leaked in from financial-statement pages
    # (Border to Coast pool annual report, Q3 2025). Individual scrapers
    # should catch these too, but a global filter here guards against
    # regressions when a new pension is onboarded without a tight parser.
    if "name" in funds.columns:
        names = funds["name"].fillna("").astype(str)
        balance_sheet_pat = (
            r"Creditors:|"
            r"\bNet assets\b|"
            r"\bShareholders\b|"
            r"\bDebtors\b|"
            r"\bCash at bank\b|"
            r"\bTotal assets\b|"
            r"\bCurrent assets\b|"
            r"amounts falling due|"
            r"\bDue (?:within|after)\b"
        )
        mask = (
            names.str.contains(r"[\n\r]", regex=True, na=False)
            | (names.str.len() > 120)
            | names.str.contains(balance_sheet_pat, regex=True, case=False, na=False)
        )
        if mask.any():
            dropped_ids = set(funds.loc[mask, "fund_id"].astype(int).tolist())
            dropped = int(mask.sum())
            print(
                f"[build_dataset] dropping {dropped} funds with PDF-bleed / "
                f"balance-sheet names (fund_ids={sorted(dropped_ids)[:10]}"
                f"{'...' if len(dropped_ids) > 10 else ''})"
            )
            funds = funds.loc[~mask].reset_index(drop=True)
            # Cascade-drop interactions pointing at dropped fund_ids so the
            # CSV pair stays referentially consistent. Without this, the
            # trainer sees orphan fund_ids during its fund-feature lookup.
            if "fund_id" in interactions.columns:
                before = len(interactions)
                interactions = interactions.loc[
                    ~interactions["fund_id"].astype(int).isin(dropped_ids)
                ].reset_index(drop=True)
                cascaded = before - len(interactions)
                if cascaded:
                    print(
                        f"[build_dataset] cascade-dropped {cascaded} interactions "
                        f"referencing removed fund_ids"
                    )

    # C1: Derive realistic bite sizes from observed LP commitments.
    # Replaces scraper-defaulted bite_min/max with p10/p90 of actual
    # commitment_usd_millions for each LP with ≥ 10 observations.
    investors = _derive_bite_sizes(investors, interactions)

    # C2: Derive GP-IRR percentile from observed realized_irr, replacing
    # the 0.5 sentinel where we have ≥ 3 resolved IRR records per GP.
    funds = _assign_gp_irr_percentile(funds, interactions)

    investors.to_csv(profile_dir / "investors.csv", index=False)
    funds.to_csv(profile_dir / "funds.csv", index=False)
    interactions.to_csv(profile_dir / "interactions.csv", index=False)

    # 6. Manifest
    manifest = {
        "schema_version": "v1",
        "profile": profile,
        "dataset_hash": _hash_dataframes(investors, funds, interactions),
        "row_counts": {
            "investors": int(len(investors)),
            "funds": int(len(funds)),
            "interactions": int(len(interactions)),
        },
        "built_at": datetime.now(timezone.utc).isoformat(),
        "include_ppm_text": enrich_text_ppm.is_enabled(),
        "failed_fund_pct": failed_pct,
    }
    (profile_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # 7. PSI baselines
    _write_psi_baselines(profile_dir, investors, funds, interactions)

    print(
        f"Built {profile}: {len(investors)} investors, "
        f"{len(funds)} funds, {len(interactions)} interactions"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="public", choices=["public", "private", "synthetic"])
    ap.add_argument("--output-root", type=Path, default=Path("backend/data"))
    ap.add_argument("--include-ppm", action="store_true")
    ap.add_argument("--form-d-start", type=int, default=2014)
    ap.add_argument("--form-d-end", type=int, default=2024)
    args = ap.parse_args()
    if args.include_ppm:
        os.environ["INCLUDE_PPM_TEXT"] = "1"
    build(args.profile, args.output_root, (args.form_d_start, args.form_d_end))


if __name__ == "__main__":
    main()
