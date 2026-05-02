from fastapi.testclient import TestClient

from web.app import app


def test_root_serves_index_html():
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "PE Deal Recommender" in response.text


def test_investors_endpoint_returns_list():
    with TestClient(app) as client:
        response = client.get("/api/investors?limit=5")
        assert response.status_code == 200
        body = response.json()
        assert isinstance(body, list)
        assert len(body) <= 5
        if body:
            assert "investorId" in body[0]


def test_recommend_returns_expected_shape():
    with TestClient(app) as client:
        response = client.post(
            "/api/recommend",
            json={"investor_id": 0, "k": 3, "retrieval_k": 10},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["investor_id"] == 0
    assert isinstance(body["investor_name"], str)
    assert isinstance(body["recommended_deals"], list)
    assert len(body["recommended_deals"]) == 3
    assert body["retrieval_count"] >= 3
    deal = body["recommended_deals"][0]
    assert {"deal_id", "name", "score", "feature_contributions"} <= set(deal.keys())
    contribs = deal["feature_contributions"]
    for group in ("sector_match", "vintage_match", "size_fit",
                  "gp_quality", "lp_history_similarity", "geography_match", "other"):
        assert group in contribs


def test_fund_name_returns_name_for_known_id():
    from backend.profile_manager import ProfileManager
    from pathlib import Path
    pm = ProfileManager(
        data_root=Path("backend/data"),
        models_root=Path("backend/models"),
    )
    _, rec = pm.current()
    if not hasattr(rec, "fund_name"):
        import pytest; pytest.skip("legacy recommender without Contract v1 fund_name")
    fund_id = int(rec.funds["fund_id"].iloc[0])
    name = rec.fund_name(fund_id)
    assert isinstance(name, str) and len(name) > 0


def test_fund_name_returns_empty_for_unknown_id():
    from backend.profile_manager import ProfileManager
    from pathlib import Path
    pm = ProfileManager(
        data_root=Path("backend/data"),
        models_root=Path("backend/models"),
    )
    _, rec = pm.current()
    if not hasattr(rec, "fund_name"):
        import pytest; pytest.skip("legacy recommender without Contract v1 fund_name")
    assert rec.fund_name(-99999) == ""


def test_gp_mode_reasons_no_predictive_language():
    from fastapi.testclient import TestClient
    from web.app import app
    with TestClient(app) as client:
        deals = client.get("/api/deals").json()
        if not deals:
            import pytest; pytest.skip("no deals in active profile")
        fund_id_key = "dealId" if "dealId" in deals[0] else "fund_id"
        fund_id = deals[0][fund_id_key]
        response = client.post(
            "/api/recommend-lps-for-fund",
            json={"fund_id": fund_id, "k": 5},
        )
    if response.status_code == 404:
        import pytest; pytest.skip("GP Mode endpoint not wired yet (Task 1.4)")
    assert response.status_code == 200
    banned = ("will ", "likely", "should ", "predict", "expect to ")
    for lp in response.json()["recommended_lps"]:
        for reason in lp.get("reasons", []):
            lower = reason.lower()
            for word in banned:
                assert word not in lower, f"reason contains banned phrase '{word}': {reason}"


def test_recommend_lps_for_fund_returns_expected_shape():
    from fastapi.testclient import TestClient
    from web.app import app
    with TestClient(app) as client:
        deals = client.get("/api/deals").json()
        if not deals:
            import pytest; pytest.skip("no deals in active profile")
        fund_id_key = "dealId" if "dealId" in deals[0] else "fund_id"
        fund_id = deals[0][fund_id_key]
        response = client.post(
            "/api/recommend-lps-for-fund",
            json={"fund_id": fund_id, "k": 3, "retrieval_k": 10},
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert "recommended_lps" in body
    assert body["inference_direction"] == "gp_view_inferential"
    assert body["fund_id"] == fund_id
    assert isinstance(body["recommended_lps"], list)
    if body["recommended_lps"]:
        lp = body["recommended_lps"][0]
        for key in ("investor_id", "kind", "name", "score", "reasons",
                    "feature_contributions", "score_breakdown", "investor"):
            assert key in lp, f"missing key: {key}"
        assert lp["kind"] == "lp"


def test_recommend_includes_confidence_fields():
    from fastapi.testclient import TestClient
    from web.app import app
    with TestClient(app) as client:
        investors = client.get("/api/investors").json()
        if not investors:
            import pytest; pytest.skip("no investors in active profile")
        inv_id_key = "investorId" if "investorId" in investors[0] else "investor_id"
        inv_id = investors[0][inv_id_key]
        response = client.post(
            "/api/recommend",
            json={"investor_id": inv_id, "k": 3},
        )
    assert response.status_code == 200, response.text
    body = response.json()
    deals_key = "recommended_deals" if "recommended_deals" in body else "deals"
    for deal in body[deals_key]:
        assert "confidence" in deal
        assert "confidence_class" in deal
        assert deal["confidence_class"] in ("high", "medium", "exploratory", "unknown")


def test_deviations_endpoint():
    from fastapi.testclient import TestClient
    from web.app import app
    with TestClient(app) as client:
        response = client.get("/api/deviations")
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["deviations"], list)
    assert body["count"] >= 8  # D1-D8 committed as of 2026-04-21
    ids = {d["id"] for d in body["deviations"]}
    assert "D1" in ids
    assert "D6" in ids
    for d in body["deviations"]:
        assert "id" in d and "title" in d and "body" in d


def test_data_quality_distribution():
    from fastapi.testclient import TestClient
    from web.app import app
    with TestClient(app) as client:
        response = client.get("/api/data-quality-distribution")
    assert response.status_code == 200
    body = response.json()
    assert "distribution" in body and isinstance(body["distribution"], dict)
    assert "total" in body and isinstance(body["total"], int)


def test_validation_page_serves():
    from fastapi.testclient import TestClient
    from web.app import app
    with TestClient(app) as client:
        response = client.get("/validation")
    assert response.status_code == 200
    text = response.text
    assert "Validation Package" in text or "validation-package" in text.lower()
    assert "/api/metrics" in text
    assert "/api/deviations" in text
