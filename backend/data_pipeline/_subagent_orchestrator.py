"""Shared subagent orchestrator for Tier-2 enrichers.

Pattern: caller provides (items, prompt_builder, schema, cache_path).
Orchestrator handles cache hits, batching, concurrent subagent spawns,
schema validation, retry, failure logging.

The actual subagent spawn is abstracted to `_spawn_subagent(prompt)` so
tests can monkeypatch it. At runtime, _spawn_subagent delegates to Claude
Haiku via the Anthropic SDK (wired in Task 9 — this module currently
raises NotImplementedError when called unmocked).
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
from pathlib import Path
from typing import Callable

import pydantic


log = logging.getLogger(__name__)


def sha1(text: str) -> str:
    """Invariant (per spec 3.1): the ONLY input to cache-key hashing is the
    text bytes. No paths, no URLs, no metadata. This keeps cache keys stable
    across clones and prevents filesystem layout from leaking into committed
    git artifacts."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def extract_in_batches(
    items: list[tuple[str, str]],
    prompt_builder: Callable[[list[tuple[str, str]]], str],
    schema: type[pydantic.BaseModel],
    cache_path: Path,
    batch_size: int = 50,
    max_concurrency: int = 4,
    max_retries: int = 2,
    failures_log: Path | None = None,
) -> dict[str, dict]:
    """Extract structured output for each item via subagent batches.

    Args:
      items: list of (sha1_hash, text). The hash identifies the content;
             the orchestrator trusts the caller's hash and never recomputes.
      prompt_builder: called per batch; returns a prompt string instructing
                      the subagent to emit JSON keyed by hash.
      schema: pydantic model used to validate each item's output dict.
      cache_path: on-disk JSON cache, hit-first. Writes are incremental so
                  a cancelled run loses at most one batch.
      batch_size: items per subagent call.
      max_concurrency: parallel subagent calls.
      max_retries: per-item retry budget.
      failures_log: optional path to append validation-failure records.

    Returns:
      {hash: validated_dict} for all items that succeeded.
    """
    cache = _load_cache(cache_path)
    results: dict[str, dict] = {h: cache[h] for h, _ in items if h in cache}
    misses = [(h, t) for h, t in items if h not in cache]
    if not misses:
        return results

    batches = [misses[i:i + batch_size] for i in range(0, len(misses), batch_size)]
    failed: list[tuple[str, str]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrency) as ex:
        future_to_batch = {
            ex.submit(_run_batch, batch, prompt_builder, schema): batch
            for batch in batches
        }
        for future in concurrent.futures.as_completed(future_to_batch):
            batch = future_to_batch[future]
            try:
                ok, errors = future.result()
            except Exception as exc:
                log.warning("subagent batch crashed: %s", exc)
                failed.extend(batch)
                continue
            cache.update(ok)
            results.update(ok)
            failed.extend(errors)
            _save_cache(cache_path, cache)

    # Retry failures up to (max_retries - 1) more times, singly.
    for retry_idx in range(max_retries - 1):
        if not failed:
            break
        still_failed: list[tuple[str, str]] = []
        for item in failed:
            try:
                ok, errors = _run_batch([item], prompt_builder, schema)
            except Exception as exc:
                log.warning("retry %s: item %s crashed: %s", retry_idx, item[0], exc)
                still_failed.append(item)
                continue
            cache.update(ok)
            results.update(ok)
            still_failed.extend(errors)
        _save_cache(cache_path, cache)
        failed = still_failed

    if failed and failures_log is not None:
        failures_log.parent.mkdir(parents=True, exist_ok=True)
        with open(failures_log, "a", encoding="utf-8") as fh:
            for h, t in failed:
                fh.write(json.dumps({"hash": h, "text_preview": t[:200]}) + "\n")

    return results


def _run_batch(
    batch: list[tuple[str, str]],
    prompt_builder: Callable,
    schema: type[pydantic.BaseModel],
) -> tuple[dict[str, dict], list[tuple[str, str]]]:
    """Run one batch. Returns ({hash: validated_dict}, [failed_items])."""
    prompt = prompt_builder(batch)
    raw = _spawn_subagent(prompt)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}, list(batch)

    ok: dict[str, dict] = {}
    errors: list[tuple[str, str]] = []
    by_hash = dict(batch)
    for h, entry in parsed.items():
        if h not in by_hash:
            continue
        try:
            validated = schema.model_validate(entry)
            ok[h] = validated.model_dump()
        except pydantic.ValidationError:
            errors.append((h, by_hash[h]))
    for h, t in batch:
        if h not in ok and not any(eh == h for eh, _ in errors):
            errors.append((h, t))
    return ok, errors


def _spawn_subagent(prompt: str) -> str:
    """Call the LLM and return raw text. Wired to Claude Haiku via the
    Anthropic SDK in Task 9. Tests monkeypatch this function."""
    raise NotImplementedError(
        "production _spawn_subagent not yet wired (done in Task 9). "
        "Tests must monkeypatch this function."
    )


def _load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _save_cache(path: Path, cache: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
