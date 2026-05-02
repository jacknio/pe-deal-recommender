import json
from pathlib import Path
from unittest.mock import patch

from pydantic import BaseModel, ConfigDict

from backend.data_pipeline._subagent_orchestrator import extract_in_batches, sha1


class SimpleSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int


def _prompt_builder(items):
    return "Extract value for each:\n" + "\n".join(
        f"--- {h} ---\n{t}" for h, t in items
    )


def test_sha1_is_content_only():
    a = sha1("hello")
    b = sha1("hello")
    c = sha1("world")
    assert a == b
    assert a != c
    # Content-hash invariant: no path or metadata mixed in
    assert len(a) == 40


def test_cache_hit_skips_subagent(tmp_path):
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"hash_a": {"value": 42}}))

    result = extract_in_batches(
        items=[("hash_a", "text_a")],
        prompt_builder=_prompt_builder,
        schema=SimpleSchema,
        cache_path=cache,
        batch_size=1,
        max_concurrency=1,
    )
    assert result == {"hash_a": {"value": 42}}


def test_cache_miss_spawns_subagent_and_validates(tmp_path):
    cache = tmp_path / "cache.json"

    fake_subagent_json = {"hash_a": {"value": 1}, "hash_b": {"value": 2}}

    def fake_spawn(prompt: str) -> str:
        return json.dumps(fake_subagent_json)

    with patch(
        "backend.data_pipeline._subagent_orchestrator._spawn_subagent",
        side_effect=fake_spawn,
    ):
        result = extract_in_batches(
            items=[("hash_a", "a"), ("hash_b", "b")],
            prompt_builder=_prompt_builder,
            schema=SimpleSchema,
            cache_path=cache,
            batch_size=50,
            max_concurrency=1,
        )
    assert result == {"hash_a": {"value": 1}, "hash_b": {"value": 2}}
    cached = json.loads(cache.read_text())
    assert cached == result


def test_schema_violation_logs_and_drops(tmp_path):
    cache = tmp_path / "cache.json"
    bad_json = {"hash_a": {"value": "not-an-int"}}

    def fake_spawn(prompt: str) -> str:
        return json.dumps(bad_json)

    with patch(
        "backend.data_pipeline._subagent_orchestrator._spawn_subagent",
        side_effect=fake_spawn,
    ):
        result = extract_in_batches(
            items=[("hash_a", "a")],
            prompt_builder=_prompt_builder,
            schema=SimpleSchema,
            cache_path=cache,
            batch_size=1,
            max_concurrency=1,
            failures_log=tmp_path / "failures.log",
        )
    assert "hash_a" not in result
    assert (tmp_path / "failures.log").exists()


def test_extra_field_in_response_rejected(tmp_path):
    """Subagent hallucinates an extra field; schema forbids it."""
    cache = tmp_path / "cache.json"
    bad_json = {"hash_a": {"value": 1, "extra": "nope"}}

    def fake_spawn(prompt: str) -> str:
        return json.dumps(bad_json)

    with patch(
        "backend.data_pipeline._subagent_orchestrator._spawn_subagent",
        side_effect=fake_spawn,
    ):
        result = extract_in_batches(
            items=[("hash_a", "a")],
            prompt_builder=_prompt_builder,
            schema=SimpleSchema,
            cache_path=cache,
            batch_size=1,
            max_concurrency=1,
            failures_log=tmp_path / "failures.log",
        )
    assert "hash_a" not in result
