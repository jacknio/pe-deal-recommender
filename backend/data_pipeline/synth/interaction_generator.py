"""Generate synthetic (LP, fund) interactions with re-up dynamics.

Key domain rules encoded:
  * LP's archetype drives strategy / geography / sequence preference.
  * Re-up probability dominates (P ~ 0.5-0.75 that LP holding Fund N also
    holds Fund N+1 when it exists).
  * Commitment size derived from LP bite range, clamped by fund-level
    concentration cap (no single LP > 5% of a mega fund, 15% of endowment
    vehicles).
  * Density target ~20% of LP × fund matrix.
  * LP skill (latent) and archetype disclosure-lag distribution affect
    outcome reporting.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from backend.data_pipeline.synth import archetypes, outcome_model


# Concentration caps per archetype (max commitment as fraction of fund target).
_CONCENTRATION_CAP = {
    "Pension_Mega": 0.05,
    "Pension_Mid": 0.08,
    "Sovereign": 0.05,
    "Endowment": 0.15,
    "Corporate": 0.10,
    "Insurance": 0.06,
    "AssetManager": 0.12,
    "FamilyOffice": 0.18,
}


def _weighted_choice_match(
    funds: pd.DataFrame,
    strategy_weights: dict[str, float],
    geo_weights: dict[str, float],
    seq_pref: tuple[int, int],
    rng: random.Random,
    k: int,
) -> pd.DataFrame:
    """Pick `k` funds biased by strategy + geo + sequence preferences.

    Uses rejection sampling weighted by per-fund composite score."""
    # Compute score per fund
    strat_score = funds["strategy"].map(strategy_weights).fillna(0.01)
    geo_score = funds["geography"].map(geo_weights).fillna(0.05)
    in_seq = funds["fund_sequence_number"].between(*seq_pref).astype(float)
    seq_score = 0.2 + 0.8 * in_seq  # funds in pref get 1.0, out get 0.2
    w = strat_score * geo_score * seq_score
    if w.sum() == 0:
        raise ValueError(
            "All candidate funds have zero weight under this archetype's "
            "strategy/geo/seq preferences. Check the archetype definition in "
            "backend.data_pipeline.synth.archetypes — at least one strategy "
            "in strategy_weights must be present in the funds pool."
        )
    probs = w / w.sum()
    idx = rng.choices(list(funds.index), weights=list(probs), k=min(k, len(funds)))
    return funds.loc[list(dict.fromkeys(idx))]  # dedup preserves first occurrence


def _sample_commitment(
    lp_row: pd.Series,
    fund_row: pd.Series,
    archetype_key: str,
    rng: random.Random,
) -> float:
    bite_min = float(lp_row["typical_bite_min"])
    bite_max = float(lp_row["typical_bite_max"])
    # Use the actual target for the concentration cap (no artificial floor).
    # If the fund target is small, the cap is proportionally small, which is
    # the correct semantic: one LP cannot own >cap_pct of a small fund.
    target = float(fund_row["target_size_usd_millions"])
    cap = _CONCENTRATION_CAP.get(archetype_key, 0.10) * target
    bite_mid = math.sqrt(max(bite_min, 1.0) * max(bite_max, 10.0))
    # Draw from lognormal around bite_mid.
    val = math.exp(rng.gauss(math.log(bite_mid), 0.35))
    # Respect bite range first, THEN hard-cap at the concentration cap.
    # If bite_min > cap (mega-pension × small-fund mismatch), the cap wins —
    # a single LP cannot commit more than `cap_pct` of the fund's target.
    val = max(bite_min, min(bite_max, val))
    val = min(val, cap)
    val = max(1.0, val)
    # Snap to disclosure-granularity grid; re-enforce `cap` after rounding
    # so a round-up never overshoots the concentration limit. The final
    # value may not land on the grid when the cap is tighter than the
    # grid step — correctness wins over prettiness.
    if val < 100:
        val = max(5.0, round(val / 5) * 5)
    else:
        val = round(val / 25) * 25
    return min(val, cap)


def _sample_disclosure_lag(archetype_key: str, rng: random.Random) -> int:
    arch = archetypes.ARCHETYPES[archetype_key]
    lo, hi = arch.disclosure_lag_range
    # Log-uniform in the range
    val = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    return max(1, min(60, int(round(val))))


def generate_interactions(
    investors: pd.DataFrame,
    funds: pd.DataFrame,
    seed: int,
    density_target: float = 0.20,
    today_year: int = 2026,
) -> pd.DataFrame:
    """Generate interactions for each LP, archetype-driven."""
    rng = random.Random(seed)

    rows: list[dict] = []

    # Index funds by fund_id once — subsequent lookups are O(1) and raise
    # KeyError on a miss instead of silently returning an empty slice that
    # would crash on `.iloc[0]`.
    funds_by_id = funds.set_index("fund_id", drop=False)

    # Group funds by GP for re-up lookups
    by_gp: dict[int, list[pd.Series]] = defaultdict(list)
    for _, f in funds.iterrows():
        by_gp[int(f["gp_firm_id"])].append(f)
    for gp_id in by_gp:
        by_gp[gp_id].sort(key=lambda r: int(r["fund_sequence_number"]))

    for _, lp in investors.iterrows():
        archetype_key = lp["archetype_key"]
        arch = archetypes.ARCHETYPES[archetype_key]

        # Target interaction count per LP from archetype portfolio size heuristic.
        # Active portfolio sizes per archetype (median, see quant-finance review).
        portfolio_mid = {
            "Pension_Mega": 250, "Pension_Mid": 80, "Sovereign": 300,
            "Endowment": 120, "Corporate": 35, "Insurance": 70,
            "AssetManager": 180, "FamilyOffice": 25,
        }
        target_n = int(rng.uniform(0.7, 1.3) * portfolio_mid.get(archetype_key, 60))
        target_n = min(target_n, int(len(funds) * density_target))

        # Initial bootstrap: pick 70 % of target directly. Re-ups add the
        # remaining ~30 % via GP-lineage walks. Empirically shorter lineages
        # in the synthetic GP pool (most GPs have seq<=5) undercut a pure
        # chain-length estimate, so start with a generous direct allocation.
        initial_n = max(1, int(target_n * 0.75))
        initial_funds = _weighted_choice_match(
            funds,
            arch.strategy_weights,
            arch.geo_weights,
            arch.seq_preference,
            rng,
            initial_n,
        )

        # Build positions by walking GP lineages via re-up.
        # Use a dict (Python 3.7+ insertion-ordered) instead of a set so
        # iteration order is deterministic across Python builds / hash seeds
        # (review finding M1). `fid in positions` remains O(1).
        positions: dict[int, None] = {}
        queue = list(initial_funds.itertuples(index=False))

        while queue and len(positions) < target_n:
            fund = queue.pop(0)
            fid = int(fund.fund_id)
            if fid in positions:
                continue
            positions[fid] = None

            # Re-up check: next fund in this GP's lineage
            gp_id = int(fund.gp_firm_id)
            seq = int(fund.fund_sequence_number)
            lineage = by_gp.get(gp_id, [])
            for sibling in lineage:
                if int(sibling["fund_sequence_number"]) == seq + 1:
                    if rng.random() < arch.reup_prob:
                        queue.append(sibling)
                    break

        # Emit interactions
        for fid in positions:
            fund_row = funds_by_id.loc[fid]
            vintage_year = int(fund_row["vintage_year"])
            commit = _sample_commitment(lp, fund_row, archetype_key, rng)
            outcome = outcome_model.sample_interaction_outcome(
                strategy=fund_row["strategy"],
                vintage_year=vintage_year,
                vintage_half=fund_row["vintage_half"],
                gp_pctile=float(fund_row["gp_track_record_irr_percentile"]),
                lp_skill=float(lp["lp_skill"]),
                today_year=today_year,
                rng=rng,
            )
            lag = _sample_disclosure_lag(archetype_key, rng)
            # Commitment date = vintage_year + half + some offset
            month = 3 if fund_row["vintage_half"] == "H1" else 9
            rows.append({
                "investor_id": int(lp["investor_id"]),
                "fund_id": int(fid),
                "commitment_date": f"{vintage_year}-{month:02d}-01",
                "commitment_usd_millions": commit,
                "disclosure_lag_months": lag,
                "realized_irr": outcome["realized_irr"],
                "realized_multiple": outcome["realized_multiple"],
                "current_status": outcome["status"],
            })

    return pd.DataFrame(rows)
