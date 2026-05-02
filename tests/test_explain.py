"""Tests for the explain-group aggregation + /api/explain-groups endpoint."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from fastapi.testclient import TestClient

from backend.explain import aggregate_to_groups, bucket_feature, load_explain_groups
from web.app import app


def test_load_explain_groups_has_expected_keys():
    groups = load_explain_groups()
    for required in (
        "sector_match", "vintage_match", "size_fit",
        "gp_quality", "lp_history_similarity", "geography_match", "other",
    ):
        assert required in groups


def test_bucket_feature_falls_back_to_other():
    groups = {"size_fit": ["bite_ratio"], "other": ["*"]}
    assert bucket_feature("bite_ratio", groups) == "size_fit"
    assert bucket_feature("fun_feature_42", groups) == "other"


def test_aggregate_to_groups_sums_by_group():
    groups = {
        "size_fit": ["bite_ratio", "bite_ratio_z"],
        "gp_quality": ["gp_track_record_irr_percentile"],
        "other": ["*"],
    }
    feats = np.array([[0.1, 0.2, 0.3, 0.4]])
    names = ["bite_ratio", "bite_ratio_z", "gp_track_record_irr_percentile", "unknown"]
    out = aggregate_to_groups(feats, names, groups)
    assert len(out) == 1
    row = out[0]
    assert abs(row["size_fit"] - 0.3) < 1e-9       # 0.1 + 0.2
    assert abs(row["gp_quality"] - 0.3) < 1e-9     # 0.3
    assert abs(row["other"] - 0.4) < 1e-9          # unknown falls to "other"


def test_explain_groups_endpoint():
    with TestClient(app) as client:
        resp = client.get("/api/explain-groups")
        assert resp.status_code == 200
        body = resp.json()
        assert "groups" in body
        assert "size_fit" in body["groups"]
        entry = body["groups"]["size_fit"]
        assert "label" in entry and "color" in entry
        assert entry["color"].startswith("#")
