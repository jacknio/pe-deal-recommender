"""Micro-benchmark for ContractV1Recommender.recommend (D14, D19).

Times `recommend()` (LP mode) and `recommend_lps_for_fund()` (GP mode)
across the active profile. Runs with the full precompute cache enabled
(default D19 path) and disabled (`PE_DISABLE_SCORE_CACHE=1`, Tier A
uncached path) in separate subprocesses so the initial cold scoring cost
is not conflated with the per-request steady state.

Output: stdout table with p50/p99/mean per path + the ratio.

Usage: python scripts/bench_recommend.py [--n-warmup N] [--n-measure N]
       [--gp-sample N]
"""
from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


def _run_inline(
    n_warmup: int, n_measure: int, gp_sample: int = 20,
) -> dict:
    """Run inside the current Python process. Returns per-LP + GP stats."""
    from backend.profile_manager import ProfileManager

    data_root = Path("backend/data")
    models_root = Path("backend/models")
    pm = ProfileManager(data_root=data_root, models_root=models_root)
    profile_name, rec = pm.current()

    lp_ids = rec.investors["investor_id"].astype(int).tolist()
    fund_ids = rec.funds["fund_id"].astype(int).tolist()
    cache_info = rec.cache_status() if hasattr(rec, "cache_status") else {}

    # Warmup (first call can pay lazy-init costs).
    for lp_id in lp_ids[: max(1, n_warmup)]:
        rec.recommend(int(lp_id), k=10, retrieval_k=10, exclude=set())

    # ---- LP mode benchmark ----
    lp_latencies_ms: list[float] = []
    for _ in range(n_measure):
        for lp_id in lp_ids:
            t0 = time.perf_counter()
            rec.recommend(int(lp_id), k=10, retrieval_k=10, exclude=set())
            lp_latencies_ms.append((time.perf_counter() - t0) * 1000)
    lp_latencies_ms.sort()

    # ---- GP mode benchmark ----
    # Sample a subset of funds to keep runtime reasonable.
    import random
    rng = random.Random(42)
    gp_fund_sample = rng.sample(fund_ids, min(gp_sample, len(fund_ids)))

    # GP warmup
    for fid in gp_fund_sample[:max(1, n_warmup)]:
        rec.recommend_lps_for_fund(int(fid), k=10, retrieval_k=10, exclude=set())

    gp_latencies_ms: list[float] = []
    for _ in range(n_measure):
        for fid in gp_fund_sample:
            t0 = time.perf_counter()
            rec.recommend_lps_for_fund(int(fid), k=10, retrieval_k=10, exclude=set())
            gp_latencies_ms.append((time.perf_counter() - t0) * 1000)
    gp_latencies_ms.sort()

    def _stats(latencies: list[float]) -> dict:
        if not latencies:
            return {k: float("nan") for k in ("p50_ms", "p99_ms", "mean_ms", "min_ms", "max_ms")}
        return {
            "p50_ms": statistics.median(latencies),
            "p99_ms": latencies[int(len(latencies) * 0.99)] if len(latencies) >= 100 else latencies[-1],
            "mean_ms": statistics.mean(latencies),
            "min_ms": min(latencies),
            "max_ms": max(latencies),
        }

    return {
        "profile": profile_name,
        "n_lps": len(lp_ids),
        "n_funds": len(fund_ids),
        "gp_sample": len(gp_fund_sample),
        "n_measure_rounds": n_measure,
        "cache": cache_info,
        "lp_mode": _stats(lp_latencies_ms),
        "gp_mode": _stats(gp_latencies_ms),
    }


def _run_subprocess(
    env_extra: dict[str, str], n_warmup: int, n_measure: int,
    gp_sample: int = 20,
) -> dict:
    env = os.environ.copy()
    env.update(env_extra)
    # Disable Windows stdout buffering so the JSON prints promptly.
    env.setdefault("PYTHONUNBUFFERED", "1")
    cmd = [
        sys.executable, "-c",
        f"import json, sys; "
        f"sys.path.insert(0, '.'); "
        f"from scripts.bench_recommend import _run_inline; "
        f"print('__RESULT__' + json.dumps(_run_inline({n_warmup}, {n_measure}, {gp_sample})))"
    ]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    for line in result.stdout.splitlines():
        if line.startswith("__RESULT__"):
            import json
            return json.loads(line[len("__RESULT__"):])
    raise RuntimeError(
        f"bench subprocess did not emit result line. "
        f"stdout:\n{result.stdout[-1500:]}\nstderr:\n{result.stderr[-1500:]}"
    )


def _print_stats(label: str, stats: dict) -> None:
    print(f"  {label}: p50={stats['p50_ms']:.2f}ms  p99={stats['p99_ms']:.2f}ms  "
          f"mean={stats['mean_ms']:.2f}ms  min={stats['min_ms']:.2f}ms  "
          f"max={stats['max_ms']:.2f}ms")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-warmup", type=int, default=2)
    ap.add_argument("--n-measure", type=int, default=5,
                    help="Measure rounds (each round recommends for every LP/fund in the sample)")
    ap.add_argument("--gp-sample", type=int, default=20,
                    help="Number of funds to sample for GP-mode benchmark")
    args = ap.parse_args()

    print("=" * 60)
    print("Running with FULL PRECOMPUTE cache (D19 fast path)...")
    print("=" * 60)
    cached = _run_subprocess({}, args.n_warmup, args.n_measure, args.gp_sample)
    print(f"  cache: {cached['cache'].get('cache_type', 'unknown')}")
    _print_stats("LP mode ", cached["lp_mode"])
    _print_stats("GP mode ", cached["gp_mode"])

    print()
    print("=" * 60)
    print("Running with cache DISABLED (Tier A uncached path)...")
    print("=" * 60)
    uncached = _run_subprocess(
        {"PE_DISABLE_SCORE_CACHE": "1"}, args.n_warmup, args.n_measure,
        args.gp_sample,
    )
    print(f"  cache: {uncached['cache'].get('cache_type', uncached['cache'].get('disabled_reason', 'unknown'))}")
    _print_stats("LP mode ", uncached["lp_mode"])
    _print_stats("GP mode ", uncached["gp_mode"])

    print()
    print("=" * 60)
    print("Speedup summary (p50)")
    print("=" * 60)
    lp_cached = cached["lp_mode"]["p50_ms"]
    lp_uncached = uncached["lp_mode"]["p50_ms"]
    gp_cached = cached["gp_mode"]["p50_ms"]
    gp_uncached = uncached["gp_mode"]["p50_ms"]
    if lp_cached > 0:
        print(f"  LP mode: {lp_uncached / lp_cached:.1f}x  "
              f"({lp_uncached:.2f}ms -> {lp_cached:.2f}ms)")
    if gp_cached > 0:
        print(f"  GP mode: {gp_uncached / gp_cached:.1f}x  "
              f"({gp_uncached:.2f}ms -> {gp_cached:.2f}ms)")


if __name__ == "__main__":
    main()
