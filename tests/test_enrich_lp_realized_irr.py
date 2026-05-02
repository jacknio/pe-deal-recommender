import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from backend.data_pipeline.enrich_lp_realized_irr import (
    normalize_parser_outputs,
    match_fund_id,
)


def test_match_fund_id_exact():
    funds = pd.DataFrame([
        {"fund_id": 1, "name": "Apollo Investment Fund VIII, L.P."},
        {"fund_id": 2, "name": "Blackstone Capital Partners VII"},
    ])
    assert match_fund_id("Apollo Investment Fund VIII, L.P.", funds) == 1


def test_match_fund_id_case_insensitive():
    funds = pd.DataFrame([
        {"fund_id": 1, "name": "Apollo Investment Fund VIII, L.P."},
    ])
    assert match_fund_id("apollo investment fund viii, l.p.", funds) == 1


def test_match_fund_id_prefix():
    funds = pd.DataFrame([
        {"fund_id": 1, "name": "Blackstone Capital Partners VII, L.P."},
    ])
    assert match_fund_id("Blackstone Capital Partners VII", funds) == 1


def test_match_fund_id_none_on_no_match():
    funds = pd.DataFrame([
        {"fund_id": 1, "name": "Apollo Investment Fund VIII"},
    ])
    assert match_fund_id("Completely Different Fund", funds) is None


def test_normalize_produces_sidecar_and_manifest(tmp_path):
    investors = pd.DataFrame([
        {"investor_id": 100, "name": "PSERS"},
        {"investor_id": 200, "name": "NYSCRF"},
    ])
    funds = pd.DataFrame([
        {"fund_id": 1, "name": "Apollo Investment Fund VIII, L.P."},
        {"fund_id": 2, "name": "Blackstone Capital Partners VII"},
    ])

    # Fake parser outputs: one from PSERS (has IRR), one from NYSCRF (no IRR)
    psers_df = pd.DataFrame([
        {"fund_name": "Apollo Investment Fund VIII, L.P.",
         "gp_firm_name": "Apollo", "vintage_year": 2013,
         "commitment_usd_millions": 100.0,
         "realized_irr": 0.15, "realized_multiple": 1.8},
    ])
    nyscrf_df = pd.DataFrame([
        {"fund_name": "Blackstone Capital Partners VII",
         "gp_firm_name": "Blackstone", "vintage_year": 2016,
         "commitment_usd_millions": 50.0,
         "realized_irr": None, "realized_multiple": None},
    ])
    cppib_df = pd.DataFrame([])  # empty, stub
    wsib_df = pd.DataFrame([])
    oregon_df = pd.DataFrame([])
    omers_df = pd.DataFrame([])

    out_dir = tmp_path / "_enrich"
    out_dir.mkdir()

    manifest = normalize_parser_outputs(
        parser_outputs={
            "PSERS": psers_df,
            "NYSCRF": nyscrf_df,
            "CPPIB": cppib_df,
            "WSIB": wsib_df,
            "Oregon PERF": oregon_df,
            "OMERS": omers_df,
        },
        investors=investors,
        funds=funds,
        out_dir=out_dir,
    )

    # Only the PSERS row has realized_irr — only it should appear in the CSV
    csv = pd.read_csv(out_dir / "lp_realized_irr.csv")
    assert len(csv) == 1
    row = csv.iloc[0]
    assert row["investor_id"] == 100
    assert row["fund_id"] == 1
    assert row["realized_irr"] == 0.15
    assert row["source_parser"] == "PSERS"

    manifest_data = json.loads((out_dir / "lp_realized_irr_manifest.json").read_text())
    assert manifest_data["source"] == "lp_realized_irr"
    assert manifest_data["row_count"] == 1
    # filter_population = all parser rows = 2 (PSERS + NYSCRF)
    assert manifest_data["filter_population_size"] == 2
