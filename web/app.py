"""
Standalone web server (BFF) for the PE Deal Recommender UI.

Serves the single-page frontend and exposes recommendation APIs.
Reads investor/deal CSVs directly — no model dependencies required.

Run:
    uvicorn web.app:app --port 5000 --reload
    # then open http://localhost:5000
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.inference import Recommender
from backend.profile_manager import ProfileManager

BASE_DIR = Path(__file__).resolve().parent.parent


def _first_existing_dir(*candidates: Path) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


RECSYS_DIR = _first_existing_dir(
    BASE_DIR / "backend",
    BASE_DIR / "PrivateEquity_RecSys-main",  # backward compatible
    BASE_DIR,
)

DATA_DIR = _first_existing_dir(BASE_DIR / "data", RECSYS_DIR / "data")
MODELS_DIR = _first_existing_dir(BASE_DIR / "models", RECSYS_DIR / "models")
STATIC_DIR = Path(__file__).parent / "static"

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.profile_manager = ProfileManager(
        data_root=DATA_DIR, models_root=MODELS_DIR,
    )
    # Keep legacy .recommender attribute pointing at the active one for any
    # old code paths that reference it directly.
    _, active = app.state.profile_manager.current()
    app.state.recommender = active
    yield


app = FastAPI(
    title="PE Deal Recommender UI",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)

# ── Data (loaded once at first request) ───────────────────────────────────────

_investors_df: pd.DataFrame | None = None
_deals_df: pd.DataFrame | None = None

INVESTOR_TYPE_MAP = {
    0: "Equity",
    1: "Debt",
    2: "Infrastructure",
}

REGION_MAP = {
    0: "North America",
    1: "Europe",
    2: "Asia",
    3: "Other",
}

RISK_MAP = {
    0: "Conservative",
    1: "Moderate",
    2: "Aggressive",
}

SECTOR_MAP = {
    0: "Technology",
    1: "Healthcare",
    2: "Finance",
    3: "Energy",
    4: "Consumer",
}

STAGE_MAP = {
    0: "Seed",
    1: "Series A",
    2: "Series B",
    3: "Growth",
    4: "Late",
}


def _require_csv(path: Path) -> Path:
    if not path.exists():
        raise HTTPException(
            status_code=500,
            detail=(
                f"Missing data file: {path}. "
                "Generate data first (run data_generation.ipynb)."
            ),
        )
    return path


def _read_data_csv(candidates: tuple[str, ...]) -> pd.DataFrame:
    """Load the first existing CSV from `candidates`, raising HTTPException if none found."""
    for name in candidates:
        path = DATA_DIR / name
        if path.exists():
            return pd.read_csv(path)
    raise HTTPException(
        status_code=500,
        detail=f"None of {candidates} found in {DATA_DIR}. Generate data first (run data_generation.ipynb).",
    )


def _map_label(value: Any, mapping: dict[int, str]) -> str:
    if pd.isna(value):
        return ""

    if isinstance(value, str):
        text = value.strip()
        if text == "":
            return ""
        if text.isdigit():
            return mapping.get(int(text), text)
        return text

    if isinstance(value, (int, np.integer)):
        return mapping.get(int(value), str(int(value)))

    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        value_int = int(value)
        return mapping.get(value_int, str(value_int))

    return str(value)


def _normalize_investors_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "investorId" not in out.columns:
        out["investorId"] = out.index

    out["type"] = out["type"].map(lambda v: _map_label(v, INVESTOR_TYPE_MAP))

    if "preferred_region" not in out.columns:
        if "region" in out.columns:
            out["preferred_region"] = out["region"].map(lambda v: _map_label(v, REGION_MAP))
        else:
            out["preferred_region"] = ""
    else:
        out["preferred_region"] = out["preferred_region"].map(
            lambda v: _map_label(v, REGION_MAP)
        )

    if "risk_profile" not in out.columns:
        if "risk" in out.columns:
            out["risk_profile"] = out["risk"].map(lambda v: _map_label(v, RISK_MAP))
        else:
            out["risk_profile"] = ""
    else:
        out["risk_profile"] = out["risk_profile"].map(lambda v: _map_label(v, RISK_MAP))

    return out


def _normalize_deals_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "dealId" not in out.columns:
        out["dealId"] = out.index

    if "sector" in out.columns:
        out["sector"] = out["sector"].map(lambda v: _map_label(v, SECTOR_MAP))
    if "stage" in out.columns:
        out["stage"] = out["stage"].map(lambda v: _map_label(v, STAGE_MAP))
    if "region" in out.columns:
        out["region"] = out["region"].map(lambda v: _map_label(v, REGION_MAP))

    return out


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _empty_training_summary(profile: str) -> dict[str, Any]:
    return {
        "profile": profile,
        "trained_at": None,
        "tt_text": {
            "n_instances": 0,
            "best_val_loss": None,
            "median_val_auc": None,
            "epochs_per_instance": None,
        },
        "lgbm": {
            "val_ndcg_at_10": None,
            "n_train": None,
            "n_val": None,
            "features": [],
        },
        "ablation_baselines": {},
    }


def investors_df(raw: bool = False) -> pd.DataFrame:
    global _investors_df
    if _investors_df is None:
        _investors_df = _read_data_csv(("investors.csv", "investor_features.csv"))
    if raw:
        return _investors_df
    return _normalize_investors_df(_investors_df)


def deals_df(raw: bool = False) -> pd.DataFrame:
    global _deals_df
    if _deals_df is None:
        _deals_df = _read_data_csv(("deals.csv", "deal_features.csv"))
    if raw:
        return _deals_df
    return _normalize_deals_df(_deals_df)


# ── API routes ────────────────────────────────────────────────────────────────

def _json_safe_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a DataFrame to records with NaN/inf replaced by None so
    FastAPI's strict JSON encoder doesn't choke."""
    return df.replace({np.nan: None, np.inf: None, -np.inf: None}).to_dict(orient="records")


def _active_investors_df() -> pd.DataFrame:
    """Active-profile investors, normalized to the UI's expected column names.

    For Profile Contract v1 (new) recommenders, the DataFrame lives on
    `rec.investors` with `investor_id` / `region` / `risk_profile`.
    For the legacy recommender, fall back to the cached CSV-driven normalization
    so existing callers keep working unchanged.
    """
    _, rec = app.state.profile_manager.current()
    if hasattr(rec, "investors") and "investor_id" in getattr(rec, "investors", pd.DataFrame()).columns:
        df = rec.investors.copy()
        df["investorId"] = df["investor_id"]
        df["preferred_region"] = df.get("region", "")
        df["min_investment"] = df.get("typical_bite_min", 0.0)
        df["max_investment"] = df.get("typical_bite_max", 0.0)
        return df
    return investors_df()


def _active_deals_df() -> pd.DataFrame:
    """Active-profile funds/deals, normalized to UI expected columns."""
    _, rec = app.state.profile_manager.current()
    if hasattr(rec, "funds"):
        df = rec.funds.copy()
        df["dealId"] = df["fund_id"]
        df["deal_size"] = df.get("target_size_usd_millions", 0.0)
        df["sector"] = df.get("sector", "")
        df["region"] = df.get("geography", "")
        df["stage"] = df.get("strategy", "")
        return df
    return deals_df()


@app.get("/api/investors")
def list_investors(search: str = "", limit: int = 200):
    """Return all investors, optionally filtered by a search string."""
    df = _active_investors_df()
    search = search.strip().lower()
    if search:
        mask = (
            df["investorId"].astype(str).str.contains(search, case=False, na=False)
            | df.get("type", pd.Series([""]*len(df))).astype(str).str.contains(search, case=False, na=False)
            | df.get("preferred_region", pd.Series([""]*len(df))).astype(str).str.contains(search, case=False, na=False)
            | df.get("risk_profile", pd.Series([""]*len(df))).astype(str).str.contains(search, case=False, na=False)
        )
        df = df[mask]
    records = _json_safe_records(df.head(limit))
    # Round floats for cleaner display
    for r in records:
        if "min_investment" in r:
            r["min_investment"] = round(_safe_float(r["min_investment"], 0.0), 1)
        if "max_investment" in r:
            r["max_investment"] = round(_safe_float(r["max_investment"], 0.0), 1)
    return JSONResponse(records)


import re as _re

# Garbage-fund filter — strips scraper noise (real-estate addresses, table
# totals, prose fragments, bare suffix tokens) from the GP Mode fund browser.
# Keep conservative; false-positives hide legit funds.
_FUND_NOISE_EXACT = {
    "llc", "lp", "l.p", "l.p.", "llp", "inc", "inc.",
    "advisors", "management", "capital", "holdings", "partners",
    "ltd", "fund", "committed", "asset class", "climate total",
    "food & agri total", "housing & enabling investments total",
    "indigenous (direct) total", "indigenous (indirect) total",
    "property", "infrastructure", "alternatives",
    "unlisted equity", "unlisted property", "unlisted infrastructure",
    "unlisted alternatives", "listed property", "listed infrastructure",
    "net assets", "shareholders' funds",
}
_FUND_NOISE_CONTAINS = (
    "at the time of termination",
    "account value at the time",
    "gains of $",
    "partners and recognized realized",
    "reflected in realized gains",
    "in the current fiscal year",
    "retirement funds can invest",
    "appropriate private equity investment",
    "returns superior to traditional",
    "opportunities, provided it is not prohibited",
    "wsib's policies or by law",
    "investment types are generally divided",
    "direct investment vehicles. to meet",
    "return and plan objectives",
    "equity portfolio has diversified",
    "companies in a variety of growth",
    "cross-section of",
    "industries and geographic regions",
    "objectives and goals of the private",
    "equity investment program are to",
    "produce a well-diversified",
    "portfolio that will enhance the total",
    "return of the retirement",
    "ultimately pay benefits to",
    "participants and beneficiaries",
    "meeting actuarial requirements",
    "diversify away from traditional",
    "employ consistent strategies",
    "contain sufficient flexibility",
    "advantage of opportunities available",
    "the private equity or debt",
    "achieve a superior total return",
    "compared to traditional asset classes",
    "exceed the return of the msci",
    "imi with u.s. gross",
    "inclusion in the ctf",
    "benchmark will be lagged",
    "calendar quarter in line",
    "strategic capabilities investment",
    "work closely with partner funds",
    "robust change methodology",
    "policy development in relation",
    "collective investment vehicles do not hold",
    "creditors: amounts falling due",
    "due within one year due after",
    "current assets debtors",
    "also sold publicly traded",
    "received as distributions from",
    "and growth equity.",
    "time of termination was",
    "value at the time of termination",
)
_FUND_NOISE_ADDRESS = _re.compile(
    r"^\d+[\s,\-].*(Street|Avenue|Ave\.?|Road|Rd\.?|Lane|Way|Circle|Drive|"
    r"Dr\.?|Boulevard|Blvd\.?|Plaza|Center|Parkway|Main|Crescent|Broadway|"
    r", NY)\b",
    _re.IGNORECASE,
)


def _is_fund_noise(name: str) -> bool:
    """Heuristic filter for GP Mode sidebar. Excludes obvious non-fund
    strings that leak through the scrapers (real-estate property rows,
    table totals, prose fragments, bare suffix tokens)."""
    if not isinstance(name, str):
        return True
    n = name.strip()
    if len(n) < 6:
        return True
    lower = n.lower()
    if lower in _FUND_NOISE_EXACT:
        return True
    for needle in _FUND_NOISE_CONTAINS:
        if needle in lower:
            return True
    if _FUND_NOISE_ADDRESS.match(n):
        return True
    return False


@app.get("/api/deals")
def list_deals(deal_ids: str = "", include_noise: bool = False):
    """Return deal metadata for a comma-separated list of IDs.

    Applies a noise filter by default that hides scraper-leaked non-fund
    rows (addresses, table totals, IPS prose fragments, bare LLC/LP tokens)
    from the GP Mode sidebar. Pass ``include_noise=true`` to bypass.
    """
    df = _active_deals_df()
    if deal_ids:
        ids = [int(x) for x in deal_ids.split(",") if x.strip().isdigit()]
        df = df[df["dealId"].isin(ids)]
    if not include_noise and "name" in df.columns:
        df = df[~df["name"].map(_is_fund_noise)]
    records = _json_safe_records(df)
    for r in records:
        if "deal_size" in r:
            r["deal_size"] = round(_safe_float(r["deal_size"], 0.0), 1)
        if "revenue_multiple" in r:
            r["revenue_multiple"] = round(_safe_float(r["revenue_multiple"], 0.0), 2)
        if "growth_rate" in r:
            r["growth_rate"] = round(_safe_float(r["growth_rate"], 0.0), 3)
        if "market_size" in r:
            r["market_size"] = round(_safe_float(r["market_size"], 0.0), 0)
        if "team_experience" in r:
            r["team_experience"] = round(_safe_float(r["team_experience"], 0.0), 2)
    return JSONResponse(records)


class RecommendRequest(BaseModel):
    investor_id: int
    k: int = Field(default=10, ge=1, le=100)
    retrieval_k: int = Field(default=100, ge=1, le=2500)
    exclude_deal_ids: Optional[List[int]] = None


class RecommendLpsRequest(BaseModel):
    fund_id: int
    k: int = Field(default=10, ge=1, le=100)
    retrieval_k: int = Field(default=100, ge=1, le=2500)
    exclude_investor_ids: Optional[List[int]] = None


@app.post("/api/recommend")
async def recommend(req: RecommendRequest):
    profile_name, rec = app.state.profile_manager.current()
    investor_name = rec.investor_name(req.investor_id)
    if not investor_name:
        raise HTTPException(
            status_code=404,
            detail=f"Investor {req.investor_id} not found in profile '{profile_name}'",
        )
    exclude = set(req.exclude_deal_ids or [])
    deals, retrieved = rec.recommend(
        investor_id=req.investor_id,
        k=int(req.k),
        retrieval_k=int(req.retrieval_k),
        exclude=exclude,
    )
    return JSONResponse({
        "investor_id": req.investor_id,
        "investor_name": investor_name,
        "recommended_deals": deals,
        "model_versions": rec.model_versions,
        "retrieval_count": retrieved,
        "profile": profile_name,
    })


@app.post("/api/recommend-lps-for-fund")
async def recommend_lps_for_fund(req: RecommendLpsRequest):
    profile_name, rec = app.state.profile_manager.current()
    if not hasattr(rec, "recommend_lps_for_fund"):
        raise HTTPException(
            status_code=400,
            detail="GP Mode requires a Contract v1 profile",
        )
    fund_name = rec.fund_name(req.fund_id)
    if not fund_name:
        raise HTTPException(
            status_code=404,
            detail=f"Fund {req.fund_id} not found in profile '{profile_name}'",
        )
    exclude = set(req.exclude_investor_ids or [])
    lps, retrieved = rec.recommend_lps_for_fund(
        fund_id=req.fund_id,
        k=int(req.k),
        retrieval_k=int(req.retrieval_k),
        exclude=exclude,
    )
    return JSONResponse({
        "fund_id": req.fund_id,
        "fund_name": fund_name,
        "recommended_lps": lps,
        "model_versions": rec.model_versions,
        "retrieval_count": retrieved,
        "profile": profile_name,
        "inference_direction": "gp_view_inferential",
    })


class SwitchProfileRequest(BaseModel):
    profile: str


_EXPLAIN_GROUPS_PATH = BASE_DIR / "configs" / "explain_groups.yaml"


@app.get("/api/drift")
def drift_report(profile: str | None = None, threshold: float = 0.25):
    """PSI-based drift check for the given profile (defaults to active).

    Compares current CSVs to the baselines stamped at dataset build time.
    Useful for CI/regression — a drifted profile usually means the dataset
    hash has moved in a direction the model wasn't retrained for.
    """
    from backend.monitoring.drift import check_drift
    if profile is None:
        profile, _ = app.state.profile_manager.current()
    return JSONResponse(check_drift(profile, threshold))


@app.get("/api/model-card")
def model_card(profile: str | None = None):
    """Return the lgbm_meta.json for a profile (feature list, metrics,
    training metadata). Empty body when no LGBM model exists."""
    if profile is None:
        profile, _ = app.state.profile_manager.current()
    meta_path = MODELS_DIR / profile / "lgbm_meta.json"
    if not meta_path.exists():
        return JSONResponse({"profile": profile, "has_model": False})
    return JSONResponse({
        "profile": profile,
        "has_model": True,
        **json.loads(meta_path.read_text()),
    })


@app.get("/api/explain-groups")
def explain_groups():
    """Return the explain-group config (labels + colors) so the UI renders
    contributions with the single source of truth from
    `configs/explain_groups.yaml`.
    """
    if not _EXPLAIN_GROUPS_PATH.exists():
        return JSONResponse({"groups": {}})
    import yaml
    data = yaml.safe_load(_EXPLAIN_GROUPS_PATH.read_text()) or {}
    groups = data.get("explain_groups", {})
    out = {
        name: {
            "label": name.replace("_", " ").title(),
            "color": cfg.get("color", "#94a3b8"),
        }
        for name, cfg in groups.items()
    }
    return JSONResponse({"groups": out})


@app.get("/api/profiles")
def list_profiles():
    """List available data profiles + which one is currently active."""
    return JSONResponse(app.state.profile_manager.available())


@app.post("/api/profile")
def switch_profile(req: SwitchProfileRequest):
    """Atomically swap the active data profile."""
    try:
        result = app.state.profile_manager.switch(req.profile)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"profile build failed: {exc}")
    # Also refresh the legacy attribute that older code paths may reference.
    _, active = app.state.profile_manager.current()
    app.state.recommender = active
    # Reset cached CSV frames so the /api/investors + /api/deals endpoints
    # pick up the newly active profile's data.
    global _investors_df, _deals_df
    _investors_df = None
    _deals_df = None
    return JSONResponse(result)


@app.get("/api/metrics")
def get_metrics():
    """Return the ablation table for the active profile.

    Surfaces the ablation block from `backend/models/<profile>/ablation.json`.
    """
    profile_name, _ = app.state.profile_manager.current()
    payload: dict[str, Any] = {"profile": profile_name}
    ablation_path = MODELS_DIR / profile_name / "ablation.json"
    if ablation_path.exists():
        try:
            payload["ablation"] = json.loads(ablation_path.read_text())
        except Exception:
            payload["ablation"] = None
    else:
        payload["ablation"] = None
    return JSONResponse(payload)


@app.get("/api/cache-status")
def cache_status():
    """Score-cache diagnostic snapshot (Tier B / D14).

    Exposes whether the per-LP score cache is populated for the active
    recommender, how large it is, and why it's disabled if it's not.
    Useful for operators to confirm `/api/recommend` is on the fast path
    after a profile switch, and to size-check the in-memory footprint.
    """
    _, rec = app.state.profile_manager.current()
    if rec is None or not hasattr(rec, "cache_status"):
        return JSONResponse({
            "enabled": False,
            "reason": "active recommender has no cache (legacy profile)",
        })
    return JSONResponse(rec.cache_status())


@app.get("/api/training-summary")
def get_training_summary():
    """Return the training-summary rollup produced by `backend.train.summarize`.

    The new shape carries aggregate tt_text + lgbm metrics with relative
    paths only; the legacy synthetic-pipeline shape (n_investors/n_deals/
    two_tower_best_ckpt/...) was retired on 2026-04-23 (D11).
    """
    profile_name, _ = app.state.profile_manager.current()
    path = MODELS_DIR / "training_summary.json"
    if not path.exists():
        return JSONResponse(_empty_training_summary(profile_name))
    try:
        raw = json.loads(path.read_text())
    except Exception:
        return JSONResponse(_empty_training_summary(profile_name))
    if "tt_text" not in raw and "lgbm" not in raw:
        return JSONResponse(_empty_training_summary(profile_name))
    return JSONResponse(raw)


@app.get("/api/data-quality-distribution")
def data_quality_distribution():
    """Distribution of data_quality tier across active profile investors."""
    df = _active_investors_df()
    profile_name, _ = app.state.profile_manager.current()
    if "data_quality" not in df.columns:
        return JSONResponse({
            "profile": profile_name,
            "distribution": {},
            "total": int(len(df)),
            "note": "data_quality column not present in this profile",
        })
    dist = df["data_quality"].fillna("unknown").value_counts().to_dict()
    return JSONResponse({
        "profile": profile_name,
        "distribution": {str(k): int(v) for k, v in dist.items()},
        "total": int(len(df)),
    })


@app.get("/validation")
def validation_page():
    return FileResponse(str(STATIC_DIR / "validation.html"))


# ── Static files ──────────────────────────────────────────────────────────────

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def root():
    return FileResponse(str(STATIC_DIR / "index.html"))
