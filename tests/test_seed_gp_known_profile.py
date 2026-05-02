"""Tests for backend.data_pipeline.seed_gp_known_profile."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.data_pipeline._enrich_schemas import BrochureExtraction
from backend.data_pipeline.seed_gp_known_profile import PROFILES, _key, _slug, build


class TestSlug:
    def test_simple(self):
        assert _slug("Warburg Pincus") == "warburg_pincus"

    def test_ampersand(self):
        assert _slug("Cressey & Company") == "cressey_company"

    def test_hyphen(self):
        assert _slug("Accel-KKR") == "accel_kkr"

    def test_strip_trailing_underscore(self):
        assert _slug("  Oaktree  ") == "oaktree"


class TestKey:
    def test_prefix(self):
        k = _key("Bain Capital")
        assert k.startswith("ks_v1:")
        assert k == "ks_v1:bain_capital"

    def test_distinguishable_from_sha1(self):
        # Real sha1 hashes are 40 hex chars; ks_v1: keys are not.
        assert ":" in _key("KKR")


class TestProfilesSchema:
    """Every curated profile must validate against BrochureExtraction."""

    @pytest.mark.parametrize("profile", PROFILES, ids=lambda p: p["name"])
    def test_profile_validates(self, profile):
        payload = {k: v for k, v in profile.items() if k != "name"}
        obj = BrochureExtraction.model_validate(payload)
        assert obj.strategies == payload["strategies"]

    def test_no_duplicate_firms(self):
        names = [p["name"] for p in PROFILES]
        assert len(names) == len(set(names)), "duplicate firm names in PROFILES"

    def test_at_least_30_profiles(self):
        # Enforce a floor so accidental truncation is caught.
        assert len(PROFILES) >= 30


class TestBuild:
    def test_build_writes_three_files(self, tmp_path: Path):
        manifest = build(tmp_path)
        assert (tmp_path / "gp_known_profile.cache.json").exists()
        assert (tmp_path / "gp_known_profile.csv").exists()
        assert (tmp_path / "gp_known_profile_manifest.json").exists()
        assert manifest["row_count"] == len(PROFILES)
        assert manifest["failures"] == 0

    def test_cache_keys_are_ks_prefixed(self, tmp_path: Path):
        build(tmp_path)
        cache = json.loads((tmp_path / "gp_known_profile.cache.json").read_text())
        for key in cache:
            assert key.startswith("ks_v1:"), f"key {key!r} missing ks_v1: prefix"

    def test_cache_values_schema_valid(self, tmp_path: Path):
        build(tmp_path)
        cache = json.loads((tmp_path / "gp_known_profile.cache.json").read_text())
        for key, val in cache.items():
            BrochureExtraction.model_validate(val)  # raises on drift

    def test_manifest_declares_knowledge_source(self, tmp_path: Path):
        manifest = build(tmp_path)
        # Provenance must be explicit so downstream consumers don't mistake
        # these rows for brochure-authoritative extractions.
        assert manifest["source_kind"] == "knowledge_seed_v1"
        assert "brochure" not in manifest["source"]
