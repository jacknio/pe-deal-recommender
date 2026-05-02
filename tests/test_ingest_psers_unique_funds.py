"""Tests for backend.data_pipeline.ingest_psers_unique_funds."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.ingest_psers_unique_funds import (
    _PSERS_INVESTOR_ID,
    _infer_categoricals,
    ingest,
)


def _funds_seed() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "fund_id": 0, "name": "KKR Fund I", "gp_firm_id": 0,
            "gp_firm_name": "KKR", "fund_sequence_number": 1,
            "vintage_year": 2020, "vintage_half": "H1",
            "target_size_usd_millions": 1000.0,
            "strategy": "Buyout", "sector": "Diversified", "geography": "US",
            "gp_track_record_irr_percentile": 0.5,
            "description_text": None, "ppm_text": None,
            "target_size_estimated": False,
            "strategy_source": "observed", "sector_source": "observed",
            "geography_source": "observed",
        },
        {
            "fund_id": 1, "name": "Blackstone Fund II", "gp_firm_id": 1,
            "gp_firm_name": "Blackstone", "fund_sequence_number": 2,
            "vintage_year": 2021, "vintage_half": "H2",
            "target_size_usd_millions": 2000.0,
            "strategy": "Buyout", "sector": "Diversified", "geography": "US",
            "gp_track_record_irr_percentile": 0.6,
            "description_text": None, "ppm_text": None,
            "target_size_estimated": False,
            "strategy_source": "observed", "sector_source": "observed",
            "geography_source": "observed",
        },
    ])


def _interactions_seed() -> pd.DataFrame:
    return pd.DataFrame([
        {"investor_id": 0, "fund_id": 0,
         "commitment_date": "2020-01-01",
         "commitment_usd_millions": 100.0,
         "disclosure_lag_months": 6.0,
         "realized_irr": 0.12, "realized_multiple": 1.5,
         "current_status": "active", "commit_date_is_synthetic": 0.0},
    ])


def _psers_seed() -> pd.DataFrame:
    return pd.DataFrame([
        # Fund 1: already in funds.csv (matches "KKR Fund I")
        {"fund_name": "KKR Fund I", "gp_firm_name": "KKR",
         "vintage_year": 2020, "commitment_usd_millions": 80.0,
         "realized_irr": 0.15, "realized_multiple": 1.7},
        # Fund 2: NEW, no IRR (should be ignored)
        {"fund_name": "Apax Digital", "gp_firm_name": "Apax",
         "vintage_year": 2019, "commitment_usd_millions": 50.0,
         "realized_irr": None, "realized_multiple": None},
        # Fund 3: NEW, with IRR (should be inserted)
        {"fund_name": "Actis Global 4, L.P.", "gp_firm_name": "Actis",
         "vintage_year": 2018, "commitment_usd_millions": 75.0,
         "realized_irr": 0.22, "realized_multiple": 1.8},
        # Fund 4: NEW, with multiple only (should be inserted)
        {"fund_name": "Aisling Capital II L.P.", "gp_firm_name": "Aisling Capital",
         "vintage_year": 2017, "commitment_usd_millions": 50.0,
         "realized_irr": None, "realized_multiple": 1.06},
        # Fund 5: Duplicate of Fund 3 (different snapshot) — should dedupe
        {"fund_name": "Actis Global 4, L.P.", "gp_firm_name": "Actis",
         "vintage_year": 2018, "commitment_usd_millions": 75.0,
         "realized_irr": 0.25, "realized_multiple": 1.9},
    ])


class TestInferCategoricals:
    def test_venture_name(self):
        s, sc, g = _infer_categoricals("Actis Venture Fund III")
        assert s == "Venture"

    def test_europe_geography(self):
        _, _, g = _infer_categoricals("Nordic European Buyout Fund")
        assert g == "Europe"

    def test_default_fallbacks(self):
        s, sc, g = _infer_categoricals("Generic Partnership IV")
        assert s == "Buyout"
        assert sc == "Diversified"
        assert g == "US"


class TestIngest:
    def _prep(self, tmp_path: Path) -> Path:
        profile_dir = tmp_path / "public"
        profile_dir.mkdir()
        _funds_seed().to_csv(profile_dir / "funds.csv", index=False)
        _interactions_seed().to_csv(profile_dir / "interactions.csv", index=False)
        return profile_dir

    def test_dry_run_writes_nothing(self, tmp_path: Path):
        profile_dir = self._prep(tmp_path)
        funds_before = (profile_dir / "funds.csv").read_bytes()

        manifest = ingest(profile_dir, _psers_seed(), dry_run=True)
        assert manifest["dry_run"] is True
        # Seed has 5 rows:
        #   1. KKR Fund I        -> already in funds (match)
        #   2. Apax Digital      -> null IRR AND null multiple -> filtered out
        #   3. Actis Global 4    -> new, with IRR
        #   4. Aisling Capital II -> new, with multiple only
        #   5. Actis Global 4    -> duplicate of row 3, dropped by dedupe
        assert manifest["new_funds_added"] == 2

        # Files untouched
        assert (profile_dir / "funds.csv").read_bytes() == funds_before
        assert not (
            profile_dir / "_enrich/psers_unique_funds_manifest.json"
        ).exists()

    def test_applies_when_not_dry_run(self, tmp_path: Path):
        profile_dir = self._prep(tmp_path)
        manifest = ingest(profile_dir, _psers_seed(), dry_run=False)

        funds_after = pd.read_csv(profile_dir / "funds.csv")
        inter_after = pd.read_csv(profile_dir / "interactions.csv")

        assert manifest["new_funds_added"] == 2
        assert manifest["already_in_funds"] == 1  # KKR Fund I matched
        assert manifest["new_interactions_added"] == 2
        assert len(funds_after) == 2 + 2  # seed 2 + 2 new
        assert len(inter_after) == 1 + 2  # seed 1 + 2 new PSERS

        # New PSERS interactions tied to investor_id=8
        new_psers = inter_after[inter_after["investor_id"] == _PSERS_INVESTOR_ID]
        assert len(new_psers) == 2
        # Actis kept first-row IRR (0.22) since drop_duplicates preserves first
        assert any(abs(r - 0.22) < 1e-6 for r in new_psers["realized_irr"].dropna())

    def test_dedupes_by_fund_name(self, tmp_path: Path):
        """Actis Global 4 appears twice in the PSERS feed — must dedupe to 1 fund."""
        profile_dir = self._prep(tmp_path)
        manifest = ingest(profile_dir, _psers_seed(), dry_run=False)
        funds_after = pd.read_csv(profile_dir / "funds.csv")
        actis = funds_after[funds_after["name"] == "Actis Global 4, L.P."]
        assert len(actis) == 1

    def test_new_gp_gets_new_firm_id(self, tmp_path: Path):
        profile_dir = self._prep(tmp_path)
        before_max = _funds_seed()["gp_firm_id"].max()
        ingest(profile_dir, _psers_seed(), dry_run=False)
        funds_after = pd.read_csv(profile_dir / "funds.csv")
        # Actis + Aisling are new GPs, should get fresh gp_firm_ids > before_max
        actis_gpid = funds_after.loc[
            funds_after["name"] == "Actis Global 4, L.P.", "gp_firm_id"
        ].iloc[0]
        aisling_gpid = funds_after.loc[
            funds_after["name"] == "Aisling Capital II L.P.", "gp_firm_id"
        ].iloc[0]
        assert actis_gpid > before_max
        assert aisling_gpid > before_max
        assert actis_gpid != aisling_gpid

    def test_no_irr_dropped(self, tmp_path: Path):
        """PSERS rows with null IRR AND null multiple should never be inserted."""
        profile_dir = self._prep(tmp_path)
        ingest(profile_dir, _psers_seed(), dry_run=False)
        funds_after = pd.read_csv(profile_dir / "funds.csv")
        # Apax Digital has no IRR/multiple — must NOT be in funds
        assert "Apax Digital" not in funds_after["name"].values

    def test_manifest_written(self, tmp_path: Path):
        profile_dir = self._prep(tmp_path)
        ingest(profile_dir, _psers_seed(), dry_run=False)
        manifest_path = profile_dir / "_enrich/psers_unique_funds_manifest.json"
        assert manifest_path.exists()
        m = json.loads(manifest_path.read_text())
        assert m["source"] == "psers_unique_funds"
        assert m["dry_run"] is False

    def test_categoricals_default_on_new_rows(self, tmp_path: Path):
        profile_dir = self._prep(tmp_path)
        ingest(profile_dir, _psers_seed(), dry_run=False)
        funds_after = pd.read_csv(profile_dir / "funds.csv")
        new = funds_after[funds_after["fund_id"] >= 2]  # seed fund_ids were 0,1
        assert all(new["strategy_source"] == "default")
        assert all(new["sector_source"] == "default")
        assert all(new["geography_source"] == "default")

    def test_inserted_interactions_carry_defaults(self, tmp_path: Path):
        profile_dir = self._prep(tmp_path)
        ingest(profile_dir, _psers_seed(), dry_run=False)
        inter = pd.read_csv(profile_dir / "interactions.csv")
        new_psers = inter[inter["investor_id"] == _PSERS_INVESTOR_ID]
        assert all(new_psers["current_status"] == "active")
        assert all(new_psers["commit_date_is_synthetic"] == 1.0)
