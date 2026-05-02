from pathlib import Path

from backend.data_pipeline.enrich_adv_brochures import (
    extract_brochure_text,
    section_8_and_item_4,
)


FIXTURE = Path(__file__).parent / "fixtures" / "brochure_sample.txt"


def test_section_8_and_item_4_extracts_both():
    full_text = FIXTURE.read_text(encoding="utf-8")
    snippet = section_8_and_item_4(full_text)
    assert len(snippet) > 100
    assert len(snippet) <= 5000
    # Must contain at least one word from each captured section
    assert "Advisory Business" in snippet or "Example Capital" in snippet
    assert "Methods of Analysis" in snippet or "buyout" in snippet.lower()
    # Must NOT contain items that should be outside the captured range
    assert "Fees and Compensation" not in snippet
    assert "Disciplinary Information" not in snippet


def test_section_8_and_item_4_returns_empty_when_both_missing():
    snippet = section_8_and_item_4("Random text with no item markers anywhere.")
    assert snippet == ""


def test_section_8_and_item_4_truncates_to_5000_chars():
    # Construct a pathological brochure with a very long Item 4 section
    long_body = "X" * 10000
    full_text = f"Item 4. Advisory Business\n{long_body}\nItem 5. Fees\n..."
    snippet = section_8_and_item_4(full_text)
    assert len(snippet) <= 5000


import json
from unittest.mock import patch

import pandas as pd

from backend.data_pipeline.enrich_adv_brochures import (
    build_prompt, run_extraction,
)


def test_build_prompt_includes_all_items():
    prompt = build_prompt([
        ("abc123", "Sample text A"),
        ("def456", "Sample text B"),
    ])
    assert "abc123" in prompt
    assert "def456" in prompt
    assert "Sample text A" in prompt
    assert "Sample text B" in prompt
    # Schema-field mentions — the prompt MUST instruct the subagent to
    # emit the right shape, or orchestration will fail validation.
    assert "strategies" in prompt
    assert "sectors" in prompt
    assert "geographies" in prompt
    assert "target_fund_size" in prompt
    # Closed-vocabulary enforcement (at least one enum word per category)
    assert "Buyout" in prompt
    assert "Technology" in prompt
    assert "North America" in prompt


def test_run_extraction_against_canned_response(tmp_path):
    fixture = json.loads(
        (Path(__file__).parent / "fixtures" / "subagent_brochure_response.json").read_text()
    )
    cache = tmp_path / "brochure_strategies.cache.json"
    out_dir = tmp_path / "_enrich"
    out_dir.mkdir()

    with patch(
        "backend.data_pipeline._subagent_orchestrator._spawn_subagent",
        return_value=json.dumps(fixture),
    ):
        manifest = run_extraction(
            items=[
                ("abc123", "Sample text A", "CIK1", "Firm Alpha"),
                ("def456", "Sample text B", "CIK2", "Firm Beta"),
            ],
            cache_path=cache,
            out_dir=out_dir,
        )

    assert manifest["source"] == "brochure_strategies"
    assert manifest["row_count"] == 2
    assert manifest["filter_population_size"] == 2
    assert manifest["coverage_pct"] == 100.0

    csv_path = out_dir / "brochure_strategies.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    assert len(df) == 2
    assert set(df["firm_name"]) == {"Firm Alpha", "Firm Beta"}
    # Structured fields preserved (strategies is a semicolon-joined list)
    alpha_row = df[df["firm_name"] == "Firm Alpha"].iloc[0]
    assert "Buyout" in str(alpha_row["strategies"])
    assert "Technology" in str(alpha_row["sectors"])
    assert "Healthcare" in str(alpha_row["sectors"])
    assert alpha_row["target_fund_size_min_usd_millions"] == 1000

    manifest_path = out_dir / "brochure_strategies_manifest.json"
    manifest_on_disk = json.loads(manifest_path.read_text())
    assert manifest_on_disk["source"] == "brochure_strategies"


def test_build_prompt_includes_each_item_by_hash():
    prompt = build_prompt([("abc123", "Sample text A"), ("def456", "Sample text B")])
    assert "abc123" in prompt
    assert "def456" in prompt
    assert "Sample text A" in prompt
    assert "Sample text B" in prompt
    assert "strategies" in prompt
    assert "sectors" in prompt
    assert "geographies" in prompt
    # Prompt must instruct JSON-only output
    assert "JSON" in prompt or "json" in prompt


def test_build_prompt_closed_vocab_mentioned():
    prompt = build_prompt([("h", "t")])
    # At least one canonical strategy, sector, and geography must be named
    assert "Buyout" in prompt
    assert "Technology" in prompt
    assert "North America" in prompt


def test_run_extraction_caches_prior_run(tmp_path):
    """Second call with the same items and an already-populated cache must
    skip the subagent entirely."""
    fixture_path = Path(__file__).parent / "fixtures" / "subagent_brochure_response.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    hashes = list(fixture.keys())

    cache = tmp_path / "brochure_strategies.cache.json"
    out_dir = tmp_path / "_enrich"
    out_dir.mkdir()
    # Pre-populate the cache so extract_in_batches hits on both hashes
    cache.write_text(json.dumps({
        hashes[0]: fixture[hashes[0]],
        hashes[1]: fixture[hashes[1]],
    }))

    items = [
        (hashes[0], "text A", "CIK-A", "Firm Alpha"),
        (hashes[1], "text B", "CIK-B", "Firm Beta"),
    ]

    spawn_calls = []

    def fail_if_called(prompt: str) -> str:
        spawn_calls.append(prompt)
        raise AssertionError("subagent should not have been spawned on full cache hit")

    with patch(
        "backend.data_pipeline._subagent_orchestrator._spawn_subagent",
        side_effect=fail_if_called,
    ):
        manifest = run_extraction(
            items=items,
            cache_path=cache,
            out_dir=out_dir,
        )

    assert manifest["row_count"] == 2
    assert spawn_calls == [], "cache-hit path must bypass subagent spawn"

    df = pd.read_csv(out_dir / "brochure_strategies.csv")
    assert len(df) == 2
    assert set(df["firm_name"]) == {"Firm Alpha", "Firm Beta"}
    assert set(df["cik"]) == {"CIK-A", "CIK-B"}
    for col in ("strategies", "sectors", "geographies",
                "target_fund_size_min_usd_millions",
                "target_fund_size_max_usd_millions",
                "extraction_source_sha1"):
        assert col in df.columns, f"missing column {col}"
