"""Pre-demo canary — exercises every endpoint the UI hits, in order.

Runs in-process against the FastAPI app (no uvicorn required) so it's fast
enough to be wired into CI. Prints one PASS/FAIL line per check + a total
timing report at the end.

Usage:
    python scripts/demo_rehearsal.py
    # exit code: 0 if all pass, 1 otherwise
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path


# Make the repo root importable so `from web.app import app` works when
# this script is run from anywhere.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from web.app import app  # noqa: E402


_passed: list[tuple[str, float]] = []
_failed: list[tuple[str, str]] = []


def _check(label: str, cond: bool, *, detail: str = "") -> bool:
    if cond:
        print(f"  PASS  {label}")
        return True
    print(f"  FAIL  {label}  {detail}")
    _failed.append((label, detail))
    return False


def _timed(label: str, fn):
    t0 = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - t0
    _passed.append((label, elapsed * 1000))
    print(f"[{elapsed*1000:6.1f}ms] {label}")
    return result


def run() -> int:
    with TestClient(app) as client:
        print("=== /api/profiles ===")
        profiles = _timed("GET /api/profiles", lambda: client.get("/api/profiles").json())
        names = {p["name"] for p in profiles}
        _check("at least one profile exposed", len(names) > 0, detail=str(names))
        active = next((p for p in profiles if p.get("active")), None)
        _check("one profile marked active", active is not None)

        print("\n=== /api/explain-groups ===")
        groups = _timed("GET /api/explain-groups", lambda: client.get("/api/explain-groups").json())
        g = groups.get("groups", {})
        _check("sector_match group present", "sector_match" in g)
        _check("other group present (catch-all)", "other" in g)
        _check("colors are hex", all(v.get("color", "").startswith("#") for v in g.values()))

        print("\n=== /api/investors ===")
        investors = _timed("GET /api/investors", lambda: client.get("/api/investors?limit=20").json())
        _check("returns non-empty list", isinstance(investors, list) and len(investors) > 0)
        first_id = int(investors[0].get("investorId", 0)) if investors else 0

        print("\n=== /api/recommend (active profile) ===")
        reco = _timed("POST /api/recommend k=5",
                      lambda: client.post("/api/recommend",
                                          json={"investor_id": first_id, "k": 5, "retrieval_k": 50}).json())
        _check("has recommended_deals", "recommended_deals" in reco)
        deals = reco.get("recommended_deals", [])
        _check("got exactly k=5 deals back", len(deals) == 5)
        _check("each deal has a score", all("score" in d for d in deals))
        _check("each deal has explain buckets",
               all("feature_contributions" in d and len(d["feature_contributions"]) >= 5 for d in deals))
        _check("profile echoed back in response", "profile" in reco, detail=str(reco.get("profile")))

        print("\n=== /api/profile switch round-trip ===")
        target = next((n for n in names if n != active.get("name")), None) if active else None
        if target:
            switched = _timed(f"POST /api/profile -> {target}",
                              lambda: client.post("/api/profile", json={"profile": target}).json())
            _check(f"switched to {target}", switched.get("active") == target)

            # Verify recommend works on the other profile too
            reco2 = _timed("POST /api/recommend (after switch)",
                           lambda: client.post("/api/recommend",
                                               json={"investor_id": first_id, "k": 3, "retrieval_k": 30}).json())
            _check("recommend works on second profile",
                   isinstance(reco2.get("recommended_deals"), list))

            # Switch back so the next run is idempotent
            client.post("/api/profile", json={"profile": active.get("name")})
        else:
            print("  SKIP  only one profile available — no switch test")

        print("\n=== /api/model-card ===")
        card = _timed("GET /api/model-card", lambda: client.get("/api/model-card").json())
        _check("model-card has has_model flag", "has_model" in card)
        if card.get("has_model"):
            _check("feature_columns listed", isinstance(card.get("feature_columns"), list))
            _check("metrics block present", "metrics" in card)

        print("\n=== /api/drift ===")
        drift = _timed("GET /api/drift", lambda: client.get("/api/drift").json())
        _check("drift returns profile key", "profile" in drift)
        # Either we got a real report (checked>0) or the "no baselines" error path
        _check("drift report has checked or error", "checked" in drift or "error" in drift)

    # Timing summary
    print("\n=== Timing summary ===")
    total_ms = sum(ms for _, ms in _passed)
    for label, ms in sorted(_passed, key=lambda x: -x[1])[:10]:
        print(f"  {ms:7.1f}ms  {label}")
    print(f"  -------")
    print(f"  {total_ms:7.1f}ms  total ({len(_passed)} timed calls)")

    print(f"\n{len(_failed)} failures" if _failed else "\nAll checks passed.")
    return 1 if _failed else 0


if __name__ == "__main__":
    sys.exit(run())
