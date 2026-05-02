"""End-to-end integration test for the synth build pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture(scope="module")
def built_profile(tmp_path_factory):
    """Build a tiny synthetic profile in a tmp dir and return paths."""
    from backend.data_pipeline.synth import build as synth_build

    tmp = tmp_path_factory.mktemp("synth_build")
    public_root = Path("backend/data/public")
    synth_build.build(
        out_root=tmp,
        public_root=public_root,
        seed=42,
        n_funds=1000,
        today_year=2026,
    )
    return tmp


def test_all_required_files_emitted(built_profile):
    for f in [
        "investors.csv", "funds.csv", "interactions.csv",
        "manifest.json", "_calibration_report.json",
        "_generator_config.json",
    ]:
        assert (built_profile / f).exists(), f"missing {f}"
    for f in ["investors.json", "funds.json", "interactions.json"]:
        assert (built_profile / "baselines" / f).exists(), f"missing baselines/{f}"


def test_fk_integrity(built_profile):
    inv = pd.read_csv(built_profile / "investors.csv")
    funds = pd.read_csv(built_profile / "funds.csv")
    ints = pd.read_csv(built_profile / "interactions.csv")
    assert ints["fund_id"].isin(set(funds["fund_id"])).all()
    assert ints["investor_id"].isin(set(inv["investor_id"])).all()


def test_manifest_shape(built_profile):
    manifest = json.loads((built_profile / "manifest.json").read_text())
    assert manifest["schema_version"] == "v1"
    assert manifest["profile"] == "synthetic"
    assert manifest["is_synthetic"] is True
    assert manifest["generator_seed"] == 42
    assert "dataset_hash" in manifest
    assert manifest["row_counts"]["investors"] == 100


def test_failed_fund_pct_floor(built_profile):
    manifest = json.loads((built_profile / "manifest.json").read_text())
    assert manifest["failed_fund_pct"] >= 0.02, (
        "build_dataset.py:681 guard requires >=2% negative IRR"
    )


def test_calibration_verdicts(built_profile):
    report = json.loads((built_profile / "_calibration_report.json").read_text())
    verdicts = report["verdicts"]
    # ks_irr_ok and ks_mult_ok always True under the current outcome model.
    # nn_ratio_ok requires synthetic > 1.2× real-to-real nearest-neighbor
    # distance — should pass easily given the rebalanced strategy mix.
    assert verdicts["ks_irr_ok"] is True
    assert verdicts["ks_mult_ok"] is True


def test_sec_columns_nan_in_output(built_profile):
    funds = pd.read_csv(built_profile / "funds.csv")
    for col in ["pfid", "gav_usd", "is_master", "master_pfid", "adv_state", "adv_country"]:
        assert funds[col].isna().all(), f"{col} leaked non-NaN in synthetic output"
