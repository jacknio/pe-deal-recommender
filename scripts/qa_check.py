"""Full QA pass against the running uvicorn instance.

Usage:
    # Terminal 1:
    uvicorn web.app:app --host 127.0.0.1 --port 5000
    # Terminal 2:
    python scripts/qa_check.py

Prints a PASS/FAIL line per check and exits non-zero if any failed.
Windows-safe: forces UTF-8 stdout so the box-drawing characters render.
"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
import urllib.error

# Windows cp1252 can't encode the box-drawing chars; force UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

BASE = "http://127.0.0.1:5000"
results: list[tuple[str, str, str]] = []  # (category, case, outcome)


def _http(method: str, path: str, body: dict | None = None) -> tuple[int, dict | str]:
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except Exception:
            return e.code, "<non-json error body>"
    except Exception as e:
        return -1, f"<exception: {e!r}>"


def check(cat: str, case: str, passed: bool, detail: str = "") -> None:
    outcome = "PASS" if passed else "FAIL"
    results.append((cat, case, f"{outcome}  {detail}".strip()))


# ── A. Static / root / 404 ──
status, body = _http("GET", "/")
check("Root", "GET / returns HTML 200", status == 200 and "PE Deal Recommender" in (body if isinstance(body, str) else ""), f"status={status}")

status, _ = _http("GET", "/static/app.js")
check("Static", "GET /static/app.js", status == 200, f"status={status}")

status, _ = _http("GET", "/static/style.css")
check("Static", "GET /static/style.css", status == 200, f"status={status}")

status, _ = _http("GET", "/static/index.html")
check("Static", "GET /static/index.html", status == 200, f"status={status}")

status, _ = _http("GET", "/nonexistent-route")
check("404", "GET /nonexistent-route → 404", status == 404, f"status={status}")

status, _ = _http("GET", "/api/health")
check("404", "GET /api/health (removed) → 404", status == 404, f"status={status}")


# ── B. /api/investors ──
status, body = _http("GET", "/api/investors")
check("Investors", "default returns list", status == 200 and isinstance(body, list) and len(body) > 0, f"len={len(body) if isinstance(body, list) else '?'}")
check("Investors", "first has decoded categoricals", isinstance(body, list) and all(k in body[0] for k in ("investorId", "type", "preferred_region", "risk_profile")), "")

status, body = _http("GET", "/api/investors?limit=5")
check("Investors", "limit=5 caps result", isinstance(body, list) and len(body) == 5, f"len={len(body)}")

status, body = _http("GET", "/api/investors?search=Infrastructure")
infra_only = isinstance(body, list) and all(x.get("type") == "Infrastructure" for x in body)
check("Investors", "search=Infrastructure → all infra", infra_only and len(body) > 0, f"len={len(body)}")

status, body = _http("GET", "/api/investors?search=zyx_nomatch")
check("Investors", "search no-match → empty list", isinstance(body, list) and len(body) == 0, f"len={len(body)}")


# ── C. /api/deals ──
status, body = _http("GET", "/api/deals")
check("Deals", "no filter → full list", isinstance(body, list) and len(body) == 1000, f"len={len(body) if isinstance(body, list) else '?'}")

status, body = _http("GET", "/api/deals?deal_ids=0,1,2")
ids = [d["dealId"] for d in body] if isinstance(body, list) else []
check("Deals", "deal_ids=0,1,2 → those 3", ids == [0, 1, 2], f"got={ids}")

status, body = _http("GET", "/api/deals?deal_ids=9999,10000")
check("Deals", "nonexistent ids → empty list", isinstance(body, list) and len(body) == 0, "")


# ── D. /api/recommend happy path ──
status, body = _http("POST", "/api/recommend", {"investor_id": 0, "k": 3, "retrieval_k": 10})
deals = body.get("recommended_deals", []) if isinstance(body, dict) else []
check("Recommend", "happy path investor=0 k=3", status == 200 and len(deals) == 3, f"len={len(deals)}")

contract_keys = {"investor_id", "investor_name", "recommended_deals", "model_versions", "retrieval_count"}
check("Recommend", "response has all Contract-D keys", isinstance(body, dict) and contract_keys <= set(body.keys()), "")

deal_keys_needed = {"deal_id", "name", "gp_name", "sector", "stage", "region",
                    "deal_size", "revenue_multiple", "growth_rate", "market_size",
                    "team_experience", "score", "feature_contributions"}
check("Recommend", "each deal has all Contract-D fields", all(deal_keys_needed <= set(d.keys()) for d in deals), "")

explain_keys = {"sector_match", "vintage_match", "size_fit", "gp_quality",
                "lp_history_similarity", "geography_match", "other"}
check("Recommend", "feature_contributions has 7 groups", all(explain_keys <= set(d.get("feature_contributions", {}).keys()) for d in deals), "")

# Decoder fix verification
sectors_are_strings = all(isinstance(d["sector"], str) and not d["sector"].replace(".0", "").replace("-", "").isdigit() for d in deals)
check("Recommend", "sector decoded to named string (fix ca8f51d)", sectors_are_strings, f"got sectors={[d['sector'] for d in deals]}")
stages_are_strings = all(isinstance(d["stage"], str) and not d["stage"].replace(".0", "").replace("-", "").isdigit() for d in deals)
check("Recommend", "stage decoded to named string (fix ca8f51d)", stages_are_strings, f"got stages={[d['stage'] for d in deals]}")
regions_are_strings = all(isinstance(d["region"], str) and not d["region"].replace(".0", "").replace("-", "").isdigit() for d in deals)
check("Recommend", "region decoded to named string (fix ca8f51d)", regions_are_strings, f"got regions={[d['region'] for d in deals]}")

# Scores descending
scores = [d["score"] for d in deals]
check("Recommend", "scores returned in descending order", scores == sorted(scores, reverse=True), f"scores={scores}")


# ── E. Determinism + distinct-investor ──
_, r1 = _http("POST", "/api/recommend", {"investor_id": 5, "k": 3, "retrieval_k": 10})
_, r2 = _http("POST", "/api/recommend", {"investor_id": 5, "k": 3, "retrieval_k": 10})
ids_a = [d["deal_id"] for d in r1["recommended_deals"]]
ids_b = [d["deal_id"] for d in r2["recommended_deals"]]
check("Determinism", "same investor, two calls → same ranking", ids_a == ids_b, "")

_, r3 = _http("POST", "/api/recommend", {"investor_id": 10, "k": 3, "retrieval_k": 10})
ids_c = [d["deal_id"] for d in r3["recommended_deals"]]
check("Determinism", "different investor → different ranking", ids_a != ids_c, "")


# ── F. Edge cases ──
_, body = _http("POST", "/api/recommend", {"investor_id": 0, "k": 1, "retrieval_k": 10})
check("Edge", "k=1", len(body["recommended_deals"]) == 1, "")

_, body = _http("POST", "/api/recommend", {"investor_id": 0, "k": 0, "retrieval_k": 10})
check("Edge", "k=0 → empty deals", len(body["recommended_deals"]) == 0, f"retrieval_count={body['retrieval_count']}")

_, body = _http("POST", "/api/recommend", {"investor_id": 0, "k": 2000, "retrieval_k": 5000})
check("Edge", "k>total → clamps to 1000", len(body["recommended_deals"]) == 1000, f"len={len(body['recommended_deals'])}")

_, body = _http("POST", "/api/recommend", {"investor_id": 999, "k": 3, "retrieval_k": 10})
# Nonexistent investor → heuristic can't score without the investor's features, so returns empty
name = body.get("investor_name", "<missing>")
deals_count = len(body.get("recommended_deals", []))
check("Edge", "nonexistent investor → investor_name=empty (no match)", name == "", f"name={name!r}, deals={deals_count}")
check("Edge", "nonexistent investor → empty deals (no features to score)", deals_count == 0, f"deals={deals_count}")


# ── G. Exclude deal IDs ──
_, body_base = _http("POST", "/api/recommend", {"investor_id": 7, "k": 3, "retrieval_k": 10})
top3 = [d["deal_id"] for d in body_base["recommended_deals"]]
_, body_excl = _http("POST", "/api/recommend", {"investor_id": 7, "k": 3, "retrieval_k": 10, "exclude_deal_ids": top3})
excl_ids = [d["deal_id"] for d in body_excl["recommended_deals"]]
check("Exclude", "excluded deals NOT in response", not (set(top3) & set(excl_ids)), f"top3={top3}, after_excl={excl_ids}")


# ── H. Malformed bodies ──
status, _ = _http("POST", "/api/recommend", {})
check("Malformed", "empty body → 422", status == 422, f"status={status}")

status, _ = _http("POST", "/api/recommend", {"k": 3})
check("Malformed", "missing investor_id → 422", status == 422, f"status={status}")

status, _ = _http("POST", "/api/recommend", {"investor_id": "abc", "k": 3, "retrieval_k": 10})
check("Malformed", "non-int investor_id → 422", status == 422, f"status={status}")


# ── I. Metrics + training-summary ──
status, body = _http("GET", "/api/metrics")
check("Metrics", "/api/metrics returns 3 pipelines", status == 200 and all(k in body for k in ("two_tower", "deep_ranking", "two_stage")), "")
for pipe in ("two_tower", "deep_ranking", "two_stage"):
    pipe_keys = {"hit@10", "ndcg@10", "mrr", "recall@10", "precision@10"}
    check("Metrics", f"{pipe} has all 5 metric keys", pipe_keys == set(body[pipe].keys()), "")

status, body = _http("GET", "/api/training-summary")
check("TrainSummary", "returns two_tower + deep_ranking blocks", status == 200 and "two_tower" in body and "deep_ranking" in body, "")


# ── J. Concurrency smoke (20 concurrent recs, various investors) ──
import concurrent.futures
def _one(inv_id):
    s, b = _http("POST", "/api/recommend", {"investor_id": inv_id, "k": 5, "retrieval_k": 20})
    return s == 200 and len(b.get("recommended_deals", [])) == 5

with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
    results_par = list(pool.map(_one, range(20)))
check("Concurrency", "20 parallel /api/recommend all succeed", all(results_par), f"ok={sum(results_par)}/20")


# ── K1. Profile manager endpoints ──
status, body = _http("GET", "/api/profiles")
check("Profiles", "/api/profiles returns list", status == 200 and isinstance(body, list) and len(body) > 0,
      f"status={status}, n={len(body) if isinstance(body, list) else '?'}")
active = next((p for p in body if p.get("active")), None) if isinstance(body, list) else None
check("Profiles", "exactly one marked active", active is not None,
      f"active={(active or {}).get('name')}")

# Round-trip: switch away + back
if isinstance(body, list) and active and len(body) > 1:
    other = next(p["name"] for p in body if p["name"] != active["name"])
    status, resp = _http("POST", "/api/profile", {"profile": other})
    check("Profiles", f"POST switch to {other}", status == 200 and resp.get("active") == other,
          f"resp={resp}")
    # Switch back so subsequent checks see the original active
    _http("POST", "/api/profile", {"profile": active["name"]})

status, body = _http("POST", "/api/profile", {"profile": "does-not-exist"})
check("Profiles", "switching to unknown profile → 404", status == 404, f"status={status}")


# ── K2. Explain groups + model card + drift ──
status, body = _http("GET", "/api/explain-groups")
groups = body.get("groups", {}) if isinstance(body, dict) else {}
check("Explain", "/api/explain-groups returns 7 buckets", status == 200 and len(groups) >= 7, f"n={len(groups)}")
check("Explain", "each group has label + hex color",
      all("label" in v and str(v.get("color", "")).startswith("#") for v in groups.values()),
      "")

status, body = _http("GET", "/api/model-card")
check("ModelCard", "/api/model-card has has_model key",
      status == 200 and isinstance(body, dict) and "has_model" in body, f"status={status}")

status, body = _http("GET", "/api/drift")
check("Drift", "/api/drift returns profile key",
      status == 200 and isinstance(body, dict) and "profile" in body, f"status={status}")


# ── K. Git state ──
def _git(cmd):
    return subprocess.run(["git"] + cmd, capture_output=True, text=True).stdout.strip()

branch = _git(["branch", "--show-current"])
check("Git", "on master", branch == "master", f"branch={branch}")
dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
# qa_check.py itself is new, so we expect 1 line
dirty_lines = [l for l in dirty.splitlines() if "qa_check.py" not in l]
check("Git", "tree clean (except this QA script)", len(dirty_lines) == 0, f"extra_dirty={dirty_lines}")

# ── Print report ──
print("\n" + "="*72)
print("QA REPORT")
print("="*72)
current_cat = None
passed_total = failed_total = 0
for cat, case, outcome in results:
    if cat != current_cat:
        print(f"\n── {cat} ──")
        current_cat = cat
    mark = "✓" if outcome.startswith("PASS") else "✗"
    print(f"  {mark} {case:<55} {outcome[5:] if outcome.startswith('PASS ') else outcome}")
    if outcome.startswith("PASS"):
        passed_total += 1
    else:
        failed_total += 1

print("\n" + "="*72)
print(f"TOTAL: {passed_total} passed, {failed_total} failed")
print("="*72)
sys.exit(0 if failed_total == 0 else 1)
