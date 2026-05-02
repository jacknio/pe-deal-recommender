import json
from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.merge_enrichments import (
    _apply_lp_realized_irr,
    main,
    merge_interactions_sidecars,
    merge_sidecars_into_canonical,
)


def _funds_seed():
    """Three-row funds fixture covering default, observed, and mixed cases."""
    return pd.DataFrame([
        # id=1: fully defaulted triple — enrichers should fill everything
        {"fund_id": 1, "name": "Fund A",
         "gp_firm_name": "Example Capital",
         "strategy": "Buyout", "sector": "Diversified", "geography": "US",
         "strategy_source": "default", "sector_source": "default", "geography_source": "default",
         "description_text": None},
        # id=2: observed values that should NOT be overwritten
        {"fund_id": 2, "name": "Fund B",
         "gp_firm_name": "Example Growth",
         "strategy": "Credit", "sector": "Healthcare", "geography": "Europe",
         "strategy_source": "observed", "sector_source": "observed", "geography_source": "observed",
         "description_text": "Existing description."},
        # id=3: mixed — only strategy is defaulted
        {"fund_id": 3, "name": "Fund C",
         "gp_firm_name": "Example Infrastructure",
         "strategy": "Buyout", "sector": "Energy", "geography": "North America",
         "strategy_source": "default", "sector_source": "observed", "geography_source": "observed",
         "description_text": None},
    ])


def test_brochure_enriches_only_defaulted_columns(tmp_path):
    funds = _funds_seed()
    brochure = pd.DataFrame([
        {"firm_name": "Example Capital",
         "strategies": "Buyout",
         "sectors": "Technology",
         "geographies": "North America"},
        # Conflicts with Fund B's observed values — should be logged, NOT applied
        {"firm_name": "Example Growth",
         "strategies": "Distressed",
         "sectors": "Energy",
         "geographies": "Global"},
        # Fund C: only strategy is defaulted, so only strategy should update
        {"firm_name": "Example Infrastructure",
         "strategies": "Infrastructure",
         "sectors": "Industrials",
         "geographies": "Global"},
    ])

    enrich_dir = tmp_path / "_enrich"
    enrich_dir.mkdir()
    brochure.to_csv(enrich_dir / "brochure_strategies.csv", index=False)

    merged, conflicts = merge_sidecars_into_canonical(
        funds=funds, investors=pd.DataFrame(), interactions=pd.DataFrame(),
        enrich_dir=enrich_dir,
    )

    # Fund 1: fully defaulted -> all three filled from brochure
    r1 = merged[merged["fund_id"] == 1].iloc[0]
    assert r1["strategy"] == "Buyout"
    assert r1["sector"] == "Technology"
    assert r1["geography"] == "North America"
    assert r1["strategy_source"] == "enriched"
    assert r1["sector_source"] == "enriched"
    assert r1["geography_source"] == "enriched"

    # Fund 2: observed, untouched
    r2 = merged[merged["fund_id"] == 2].iloc[0]
    assert r2["strategy"] == "Credit"
    assert r2["sector"] == "Healthcare"
    assert r2["geography"] == "Europe"
    assert r2["strategy_source"] == "observed"
    assert r2["sector_source"] == "observed"
    assert r2["geography_source"] == "observed"

    # Fund 3: strategy defaulted -> enriched; sector + geography observed -> untouched
    r3 = merged[merged["fund_id"] == 3].iloc[0]
    assert r3["strategy"] == "Infrastructure"
    assert r3["strategy_source"] == "enriched"
    assert r3["sector"] == "Energy"
    assert r3["sector_source"] == "observed"
    assert r3["geography"] == "North America"
    assert r3["geography_source"] == "observed"

    # Conflicts list must contain the three-way clash on Fund B
    assert isinstance(conflicts, list)
    fund_2_conflicts = [c for c in conflicts if c.get("fund_id") == 2]
    conflict_cols = {c["column"] for c in fund_2_conflicts}
    assert "strategy" in conflict_cols
    assert "sector" in conflict_cols
    assert "geography" in conflict_cols
    # No conflicts for Fund 1 (pure fill) or Fund 3 sector/geography (observed matches)
    assert not any(c.get("fund_id") == 1 for c in conflicts)


def test_website_fills_description_text_only_when_null(tmp_path):
    funds = _funds_seed()
    website = pd.DataFrame([
        # Fund A currently has null description -> should be filled
        {"gp_firm_name": "Example Capital",
         "fund_name_best_match": "Fund A Plus Something",
         "description": "A mid-market buyout fund focused on tech.",
         "sectors": "Technology", "geographies": "North America"},
        # Fund B already has a description -> should NOT be overwritten
        {"gp_firm_name": "Example Growth",
         "fund_name_best_match": "Fund B",
         "description": "Website-sourced description that should be ignored.",
         "sectors": "Healthcare", "geographies": "Europe"},
    ])

    enrich_dir = tmp_path / "_enrich"
    enrich_dir.mkdir()
    website.to_csv(enrich_dir / "gp_website_fund_desc.csv", index=False)

    merged, _ = merge_sidecars_into_canonical(
        funds=funds, investors=pd.DataFrame(), interactions=pd.DataFrame(),
        enrich_dir=enrich_dir,
    )

    r1 = merged[merged["fund_id"] == 1].iloc[0]
    assert isinstance(r1["description_text"], str)
    assert "buyout" in r1["description_text"].lower()

    r2 = merged[merged["fund_id"] == 2].iloc[0]
    # Fund B description NOT overwritten
    assert r2["description_text"] == "Existing description."


def test_adv_part1_populates_firm_level_columns(tmp_path):
    funds = _funds_seed()
    adv = pd.DataFrame([
        {"cik": "100", "firm_name": "Example Capital",
         "aum_usd_millions": 8500.0, "founded_year": 2005, "hq_country": "USA"},
        {"cik": "101", "firm_name": "Example Infrastructure",
         "aum_usd_millions": 12500.0, "founded_year": 2010, "hq_country": "CAN"},
    ])
    enrich_dir = tmp_path / "_enrich"
    enrich_dir.mkdir()
    adv.to_csv(enrich_dir / "sec_adv_part1.csv", index=False)

    merged, _ = merge_sidecars_into_canonical(
        funds=funds, investors=pd.DataFrame(), interactions=pd.DataFrame(),
        enrich_dir=enrich_dir,
    )

    # New firm-level columns added
    for col in ("gp_firm_aum_usd_millions", "gp_firm_founded_year", "gp_firm_hq_country"):
        assert col in merged.columns

    r1 = merged[merged["fund_id"] == 1].iloc[0]
    assert r1["gp_firm_aum_usd_millions"] == 8500.0
    assert r1["gp_firm_founded_year"] == 2005
    assert r1["gp_firm_hq_country"] == "USA"

    # Fund B's firm not in ADV -> columns remain null/NaN
    r2 = merged[merged["fund_id"] == 2].iloc[0]
    assert pd.isna(r2["gp_firm_aum_usd_millions"])


def test_known_profile_fills_defaults_when_no_brochure(tmp_path):
    """gp_known_profile.csv alone (no brochure) should fill defaulted cells."""
    funds = _funds_seed()
    known = pd.DataFrame([
        {"firm_name": "Example Capital",
         "strategies": "Growth", "sectors": "Consumer",
         "geographies": "Europe",
         "extraction_source_sha1": "ks_v1:example_capital"},
    ])
    enrich_dir = tmp_path / "_enrich"
    enrich_dir.mkdir()
    known.to_csv(enrich_dir / "gp_known_profile.csv", index=False)

    merged, conflicts = merge_sidecars_into_canonical(
        funds=funds, investors=pd.DataFrame(), interactions=pd.DataFrame(),
        enrich_dir=enrich_dir,
    )
    r1 = merged[merged["fund_id"] == 1].iloc[0]
    assert r1["strategy"] == "Growth"
    assert r1["sector"] == "Consumer"
    assert r1["geography"] == "Europe"
    assert r1["strategy_source"] == "enriched"


def test_brochure_wins_over_known_profile(tmp_path):
    """When both brochure and knowledge-seed cover the same firm, brochure
    wins because it runs first and flips source to 'enriched' — the
    knowledge-seed step only touches cells still marked 'default'."""
    funds = _funds_seed()
    brochure = pd.DataFrame([
        {"firm_name": "Example Capital",
         "strategies": "Buyout",
         "sectors": "Technology",
         "geographies": "North America"},
    ])
    known = pd.DataFrame([
        {"firm_name": "Example Capital",
         "strategies": "Growth",         # would override if it ran first
         "sectors": "Consumer",
         "geographies": "Europe",
         "extraction_source_sha1": "ks_v1:example_capital"},
    ])
    enrich_dir = tmp_path / "_enrich"
    enrich_dir.mkdir()
    brochure.to_csv(enrich_dir / "brochure_strategies.csv", index=False)
    known.to_csv(enrich_dir / "gp_known_profile.csv", index=False)

    merged, _ = merge_sidecars_into_canonical(
        funds=funds, investors=pd.DataFrame(), interactions=pd.DataFrame(),
        enrich_dir=enrich_dir,
    )
    r1 = merged[merged["fund_id"] == 1].iloc[0]
    # Brochure values stuck, knowledge-seed did NOT overwrite
    assert r1["strategy"] == "Buyout"
    assert r1["sector"] == "Technology"
    assert r1["geography"] == "North America"


def test_known_profile_conflicts_against_observed_tagged_with_source(tmp_path):
    """When knowledge-seed disagrees with an observed cell, the conflict
    entry must identify the source so callers can filter it out."""
    funds = _funds_seed()
    known = pd.DataFrame([
        {"firm_name": "Example Growth",   # Fund B, all observed
         "strategies": "Buyout",
         "sectors": "Technology",
         "geographies": "Global",
         "extraction_source_sha1": "ks_v1:example_growth"},
    ])
    enrich_dir = tmp_path / "_enrich"
    enrich_dir.mkdir()
    known.to_csv(enrich_dir / "gp_known_profile.csv", index=False)

    _, conflicts = merge_sidecars_into_canonical(
        funds=funds, investors=pd.DataFrame(), interactions=pd.DataFrame(),
        enrich_dir=enrich_dir,
    )
    fund_2_conflicts = [c for c in conflicts if c.get("fund_id") == 2]
    assert fund_2_conflicts, "expected conflicts for Fund B's observed cells"
    for c in fund_2_conflicts:
        assert c["source"] == "gp_known_profile"


def test_missing_sidecars_are_silently_skipped(tmp_path):
    """Merge must be tolerant of partial coverage — no sidecars at all."""
    funds = _funds_seed()
    enrich_dir = tmp_path / "_enrich"
    enrich_dir.mkdir()  # empty

    merged, conflicts = merge_sidecars_into_canonical(
        funds=funds, investors=pd.DataFrame(), interactions=pd.DataFrame(),
        enrich_dir=enrich_dir,
    )
    # Output == input (same shape, same values)
    assert len(merged) == len(funds)
    assert conflicts == []


# --- CLI -----------------------------------------------------------------

def _write_cli_fixture(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    _funds_seed().to_csv(data_dir / "funds.csv", index=False)
    (data_dir / "_enrich").mkdir()
    pd.DataFrame([
        {"firm_name": "Example Capital",
         "strategies": "Growth", "sectors": "Consumer",
         "geographies": "Europe",
         "extraction_source_sha1": "ks_v1:example_capital"},
    ]).to_csv(data_dir / "_enrich/gp_known_profile.csv", index=False)


def test_main_dry_run_leaves_funds_untouched(tmp_path, capsys):
    data_dir = tmp_path / "public"
    _write_cli_fixture(data_dir)
    before = (data_dir / "funds.csv").read_bytes()

    rc = main([
        "--profile", "public", "--data-root", str(tmp_path), "--dry-run",
    ])
    assert rc == 0

    after = (data_dir / "funds.csv").read_bytes()
    assert before == after, "dry-run must not mutate funds.csv"

    out = capsys.readouterr().out
    stats = json.loads(out)
    assert stats["after"]["strategy_source"]["enriched"] == 1


def test_main_write_applies_and_logs_conflicts(tmp_path):
    data_dir = tmp_path / "public"
    _write_cli_fixture(data_dir)
    # Append a row whose observed values will conflict with the enrichment
    funds = pd.read_csv(data_dir / "funds.csv")
    conflict_row = pd.DataFrame([{
        "fund_id": 99, "name": "Conflict Fund", "gp_firm_name": "Example Capital",
        "strategy": "Distressed", "sector": "Energy", "geography": "Global",
        "strategy_source": "observed", "sector_source": "observed",
        "geography_source": "observed", "description_text": None,
    }])
    funds = pd.concat([funds, conflict_row], ignore_index=True)
    funds.to_csv(data_dir / "funds.csv", index=False)

    rc = main(["--profile", "public", "--data-root", str(tmp_path)])
    assert rc == 0

    merged = pd.read_csv(data_dir / "funds.csv")
    r1 = merged[merged["fund_id"] == 1].iloc[0]
    assert r1["strategy"] == "Growth"
    assert r1["strategy_source"] == "enriched"

    conflicts_path = data_dir / "_enrich/merge_conflicts.json"
    assert conflicts_path.exists()
    conflicts = json.loads(conflicts_path.read_text())
    assert any(c["fund_id"] == 99 for c in conflicts)


def test_main_missing_funds_csv_returns_nonzero(tmp_path):
    # No data at all — main should fail cleanly, not raise
    rc = main(["--profile", "public", "--data-root", str(tmp_path)])
    assert rc == 1


# --- LP realized-IRR sidecar → interactions ---------------------------------

def _interactions_seed():
    return pd.DataFrame([
        # Row A: observed IRR/multiple already — sidecar must NOT overwrite
        {"investor_id": 0, "fund_id": 1,
         "realized_irr": 0.12, "realized_multiple": 1.5,
         "commitment_usd_millions": 100.0,
         "commitment_date": "2020-01-01", "current_status": "active"},
        # Row B: null IRR/multiple — sidecar should fill
        {"investor_id": 0, "fund_id": 2,
         "realized_irr": None, "realized_multiple": None,
         "commitment_usd_millions": 50.0,
         "commitment_date": "2021-01-01", "current_status": "active"},
    ])


class TestApplyLpRealizedIrr:
    def test_fill_null_cells(self):
        inter = _interactions_seed()
        sidecar = pd.DataFrame([
            {"investor_id": 0, "fund_id": 2, "realized_irr": 0.18,
             "realized_multiple": 2.1, "commitment_usd_millions": 50.0},
        ])
        out, conflicts = _apply_lp_realized_irr(inter, sidecar)
        row_b = out[(out["investor_id"] == 0) & (out["fund_id"] == 2)].iloc[0]
        assert row_b["realized_irr"] == 0.18
        assert row_b["realized_multiple"] == 2.1
        assert conflicts == []

    def test_observed_cells_untouched_and_logged_as_conflict(self):
        inter = _interactions_seed()
        sidecar = pd.DataFrame([
            # Fund 1 already has realized_irr=0.12 — sidecar says 0.30
            {"investor_id": 0, "fund_id": 1, "realized_irr": 0.30,
             "realized_multiple": 3.0},
        ])
        out, conflicts = _apply_lp_realized_irr(inter, sidecar)
        row_a = out[(out["investor_id"] == 0) & (out["fund_id"] == 1)].iloc[0]
        # Observed stays put
        assert row_a["realized_irr"] == 0.12
        assert row_a["realized_multiple"] == 1.5
        # Conflict logged
        assert len(conflicts) == 2
        assert all(c["source"] == "lp_realized_irr" for c in conflicts)
        cols = {c["column"] for c in conflicts}
        assert cols == {"realized_irr", "realized_multiple"}

    def test_insert_new_row_for_key_not_in_interactions(self):
        inter = _interactions_seed()
        # (investor_id=8, fund_id=99) doesn't exist in interactions
        sidecar = pd.DataFrame([
            {"investor_id": 8, "fund_id": 99, "realized_irr": 0.22,
             "realized_multiple": 1.8, "commitment_usd_millions": 75.0},
        ])
        out, conflicts = _apply_lp_realized_irr(inter, sidecar)
        assert len(out) == len(inter) + 1
        new_row = out[(out["investor_id"] == 8) & (out["fund_id"] == 99)].iloc[0]
        assert new_row["realized_irr"] == 0.22
        assert new_row["realized_multiple"] == 1.8
        assert new_row["commitment_usd_millions"] == 75.0

    def test_inserted_row_carries_defaults_for_schema_columns(self):
        """New rows should set current_status='active' + commit_date_is_synthetic=1.0
        so downstream filters that treat null as 'drop' don't discard them."""
        inter = _interactions_seed()
        sidecar = pd.DataFrame([
            {"investor_id": 8, "fund_id": 99, "realized_irr": 0.22,
             "realized_multiple": 1.8, "commitment_usd_millions": 75.0},
        ])
        out, _ = _apply_lp_realized_irr(inter, sidecar)
        new_row = out[(out["investor_id"] == 8) & (out["fund_id"] == 99)].iloc[0]
        assert new_row["current_status"] == "active"
        assert new_row["commit_date_is_synthetic"] == 1.0

    def test_median_collapse_on_multiple_sidecar_rows(self):
        """PSERS has multiple vintage snapshots per fund — aggregate via median."""
        inter = _interactions_seed()
        # Same (investor_id=0, fund_id=2) reported 3 times with drift
        sidecar = pd.DataFrame([
            {"investor_id": 0, "fund_id": 2, "realized_irr": 0.10,
             "realized_multiple": 1.2},
            {"investor_id": 0, "fund_id": 2, "realized_irr": 0.20,
             "realized_multiple": 1.5},
            {"investor_id": 0, "fund_id": 2, "realized_irr": 0.40,
             "realized_multiple": 2.0},
        ])
        out, _ = _apply_lp_realized_irr(inter, sidecar)
        row_b = out[(out["investor_id"] == 0) & (out["fund_id"] == 2)].iloc[0]
        # Median of (0.10, 0.20, 0.40) = 0.20
        assert row_b["realized_irr"] == 0.20
        assert row_b["realized_multiple"] == 1.5

    def test_empty_sidecar_is_noop(self):
        inter = _interactions_seed()
        out, conflicts = _apply_lp_realized_irr(inter, pd.DataFrame())
        assert out.equals(inter)
        assert conflicts == []

    def test_sidecar_without_required_columns_noop(self):
        inter = _interactions_seed()
        # Missing investor_id column
        bad = pd.DataFrame([{"fund_id": 1, "realized_irr": 0.5}])
        out, conflicts = _apply_lp_realized_irr(inter, bad)
        assert len(out) == len(inter)
        assert conflicts == []


class TestMergeInteractionsSidecars:
    def test_sidecar_file_present_applied(self, tmp_path: Path):
        inter = _interactions_seed()
        enrich_dir = tmp_path / "_enrich"
        enrich_dir.mkdir()
        pd.DataFrame([
            {"investor_id": 0, "fund_id": 2, "realized_irr": 0.18,
             "realized_multiple": 2.1},
        ]).to_csv(enrich_dir / "lp_realized_irr.csv", index=False)
        out, conflicts = merge_interactions_sidecars(inter, enrich_dir)
        row_b = out[(out["investor_id"] == 0) & (out["fund_id"] == 2)].iloc[0]
        assert row_b["realized_irr"] == 0.18

    def test_missing_sidecar_is_silently_skipped(self, tmp_path: Path):
        inter = _interactions_seed()
        enrich_dir = tmp_path / "_enrich"
        enrich_dir.mkdir()
        out, conflicts = merge_interactions_sidecars(inter, enrich_dir)
        assert out.equals(inter)
        assert conflicts == []
