"""Unit tests for backend.data_pipeline.clean_public_profile."""
from __future__ import annotations

import pandas as pd
import pytest

from backend.data_pipeline import clean_public_profile as cpp


def _make_fixtures():
    investors = pd.DataFrame([
        {"investor_id": 0, "name": "GoodLP", "type": "Pension", "country": "USA",
         "region": "North America", "risk_profile": "Moderate",
         "aum_usd_millions": 10000.0, "typical_bite_min": 10.0,
         "typical_bite_max": 100.0, "data_quality": "full", "ips_text": ""},
        {"investor_id": 12, "name": "Aware Super", "type": "Pension", "country": "AUS",
         "region": "Asia-Pacific", "risk_profile": "Moderate",
         "aum_usd_millions": 0.0, "typical_bite_min": 0.0,
         "typical_bite_max": 0.0, "data_quality": "thin", "ips_text": ""},
    ])
    funds = pd.DataFrame([
        # Keep: good fund
        {"fund_id": 100, "name": "GoodGP I", "gp_firm_id": 1,
         "gp_firm_name": "GoodGP", "fund_sequence_number": 1,
         "vintage_year": 2015, "vintage_half": "H1",
         "target_size_usd_millions": 500.0, "strategy": "Buyout",
         "sector": "Diversified", "geography": "US",
         "gp_track_record_irr_percentile": 0.7,
         "description_text": "", "ppm_text": None,
         "strategy_source": "enriched", "sector_source": "enriched",
         "geography_source": "enriched",
         "pfid": None, "gav_usd": None, "is_master": None,
         "master_pfid": None, "adv_state": None, "adv_country": None,
         "target_size_estimated": False},
        # Drop: whole-GP row (name == gp_firm_name)
        {"fund_id": 200, "name": "Actis", "gp_firm_id": 2,
         "gp_firm_name": "Actis", "fund_sequence_number": 1,
         "vintage_year": 2018, "vintage_half": "H1",
         "target_size_usd_millions": 0.0, "strategy": "Buyout",
         "sector": "Diversified", "geography": "US",
         "gp_track_record_irr_percentile": 0.5,
         "description_text": "", "ppm_text": None,
         "strategy_source": "default", "sector_source": "default",
         "geography_source": "default",
         "pfid": None, "gav_usd": None, "is_master": None,
         "master_pfid": None, "adv_state": None, "adv_country": None,
         "target_size_estimated": False},
        # Drop: vintage=0
        {"fund_id": 300, "name": "BadVintage I", "gp_firm_id": 3,
         "gp_firm_name": "BadGP", "fund_sequence_number": 1,
         "vintage_year": 0, "vintage_half": "H1",
         "target_size_usd_millions": 200.0, "strategy": "Buyout",
         "sector": "Diversified", "geography": "US",
         "gp_track_record_irr_percentile": 0.5,
         "description_text": "", "ppm_text": None,
         "strategy_source": "default", "sector_source": "default",
         "geography_source": "default",
         "pfid": None, "gav_usd": None, "is_master": None,
         "master_pfid": None, "adv_state": None, "adv_country": None,
         "target_size_estimated": False},
        # Drop: asset-class stub
        {"fund_id": 3428, "name": "UNLISTED EQUITY", "gp_firm_id": 4,
         "gp_firm_name": "UNLISTED", "fund_sequence_number": 1,
         "vintage_year": 0, "vintage_half": "H1",
         "target_size_usd_millions": 0.0, "strategy": "Buyout",
         "sector": "Diversified", "geography": "US",
         "gp_track_record_irr_percentile": 0.5,
         "description_text": "", "ppm_text": None,
         "strategy_source": "default", "sector_source": "default",
         "geography_source": "default",
         "pfid": None, "gav_usd": None, "is_master": None,
         "master_pfid": None, "adv_state": None, "adv_country": None,
         "target_size_estimated": False},
    ])
    interactions = pd.DataFrame([
        # Keep
        {"investor_id": 0, "fund_id": 100, "commitment_date": "2015-01-01",
         "commitment_usd_millions": 50.0, "disclosure_lag_months": 12,
         "realized_irr": 0.15, "realized_multiple": 1.8,
         "current_status": "Active"},
        # Drop R1: Aware Super interaction
        {"investor_id": 12, "fund_id": 3428, "commitment_date": "0-01-01",
         "commitment_usd_millions": None, "disclosure_lag_months": 12,
         "realized_irr": None, "realized_multiple": None,
         "current_status": "Active"},
        # Drop (orphan): pointed at whole-GP row
        {"investor_id": 0, "fund_id": 200, "commitment_date": "2018-01-01",
         "commitment_usd_millions": 30.0, "disclosure_lag_months": 12,
         "realized_irr": 0.12, "realized_multiple": 1.5,
         "current_status": "Active"},
    ])
    return investors, funds, interactions


def test_r1_quarantines_aware_super_interactions():
    inv, f, i = _make_fixtures()
    new_inv, new_f, new_i, summary = cpp.clean(inv, f, i)
    assert summary["r1"]["aware_super_interactions_dropped"] == 1
    assert summary["r1"]["stub_funds_dropped"] == 1
    assert (new_i["investor_id"] != 12).all()


def test_r4_drops_whole_gp_and_vintage_zero():
    inv, f, i = _make_fixtures()
    _, new_f, _, summary = cpp.clean(inv, f, i)
    # Note: asset-class stub was removed in R1 before R4 runs,
    # so the vintage_year==0 overlap is calculated against the r1-filtered frame.
    assert summary["r4"]["whole_gp_rows"] == 1
    assert summary["r4"]["vintage_zero_rows"] == 1
    # New dataset should keep only "GoodGP I" (fund_id 100)
    assert set(new_f["fund_id"]) == {100}


def test_r5_drops_orphan_interactions():
    inv, f, i = _make_fixtures()
    _, new_f, new_i, summary = cpp.clean(inv, f, i)
    # Orphan interaction to fund_id 200 (dropped whole-GP) must be removed
    assert 200 not in set(new_i["fund_id"])
    assert summary["r5"]["orphan_interactions_dropped"] >= 1


def test_after_counts_match_outputs():
    inv, f, i = _make_fixtures()
    new_inv, new_f, new_i, summary = cpp.clean(inv, f, i)
    assert summary["after"]["funds"] == len(new_f)
    assert summary["after"]["interactions"] == len(new_i)


def test_fk_integrity_after_clean():
    inv, f, i = _make_fixtures()
    new_inv, new_f, new_i, summary = cpp.clean(inv, f, i)
    assert new_i["fund_id"].isin(set(new_f["fund_id"])).all()
    assert new_i["investor_id"].isin(set(new_inv["investor_id"])).all()
