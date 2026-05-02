# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repo Layout

This is a two-stage private-equity recommender with two cooperating parts:

- `backend/` — PyTorch Lightning models, datasets, evaluation utilities, and Jupyter notebooks for the full data → train → evaluate pipeline. Produces CSVs in `backend/data/` and artifacts in `backend/models/`.
- `web/` — FastAPI BFF (`web/app.py`) plus a static single-page UI in `web/static/`. Reads the generated CSVs directly and proxies recommendation calls to an external Ray Serve process.

The directory name contains a space (`pe distribution`). Quote the path when used in shell commands.

## Setup & Common Commands

Install both requirement sets into a single venv (the web app imports nothing from `backend/`, but notebooks share pandas/numpy with it):

```bash
python3 -m venv .venv
source .venv/bin/activate                 # Windows bash: source .venv/Scripts/activate
pip install -r backend/requirements.txt
pip install -r web/requirements.txt
```

Run the web UI (from the repo root, i.e. the directory containing `backend/` and `web/`):

```bash
# one-time: pre-fetch bge-large if the text_emb.pkl cache is stale/missing,
# so `uvicorn` can't silently hang on a 1.3 GB HF download during lifespan.
python scripts/prewarm.py
uvicorn web.app:app --host 127.0.0.1 --port 5000 --reload
```

Run the ML pipeline (notebooks must be executed from inside `backend/` — they use relative paths like `'data/...'` and write to `'models/...'`):

1. `backend/data_generation.ipynb` → writes `backend/data/{investor_features,deal_features,enhanced_interactions}.csv`
2. `backend/model_training.ipynb` → writes `backend/models/checkpoints/*.ckpt`, `training_summary.json`, `feature_encoder.pkl`
3. `backend/model_evaluation.ipynb` — RETIRED 2026-04-23 (D11). The canonical scorer evaluation is now `python -m backend.ablation --profile public`, and the training rollup is `python -m backend.train.summarize --profile public`.

Tests via `pytest -q` (67 pass, 4 skipped as of 2026-04-20). No linter/formatter wired.

## Architecture

The repo carries two generations of the recommender side-by-side:

- **Legacy / `synthetic` profile**: `backend/models.py` two-stage (Two-Tower retrieval + PairwiseDeepRankingModel re-rank). Kept as the fallback profile for backward compatibility with the original Day-1 demo.
- **Profile Contract v1 / `public` profile**: `backend/scorers/` + `backend/train/` + `backend/recommender_v1.py`. This is the live production track — 30-instance bge-large TwoTower-text is the sole scoring weight after D12's blend-search on the widened public pool (`_LGBM_WEIGHT=0`, `_TT_TEXT_WEIGHT=1`, `_HEURISTIC_WEIGHT=0` in `backend/scorers/ensemble.py`). LGBM lambdarank and heuristic rubric are retained as 0-weight members so `explain_pairs` / `model_versions` still surface them and future blend-searches can experiment without re-instantiating. Serves `public` today, `private` when a non-public dataset is dropped in.

### Legacy two-stage pipeline (`synthetic` profile) — RETIRED 2026-04-23 (D11)

`backend/models.py` still contains the legacy `TwoTowerModel` +
`PairwiseDeepRankingModel` definitions for the synthetic profile, but:
- `backend/evaluation.py` is now an ImportError stub.
- `backend/models/evaluation_results.json` is archived under `.legacy/`.
- `backend/model_evaluation.ipynb` will fail at its first import.
- `/api/metrics` no longer surfaces a `two_tower_metrics` / `deep_ranking_metrics` / `two_stage_metrics` block — only the ablation table.

Canonical evaluation surface is now `backend/ablation.py` (see D11 for
rationale). Retraining the synthetic pipeline would require
regenerating the synthetic dataset via `backend/data_generation.ipynb`
and is not on the roadmap.

### Contract v1 production pipeline (`public` profile)

- **`backend/scorers/`** — Scorer Protocol in `base.py`; concrete implementations:
  - `lgbm.py::LgbmScorer` — LightGBM lambdarank model trained by `backend/train/train_lgbm.py`. Artifacts under `backend/models/<profile>/{lgbm.txt, lgbm_meta.json, lgbm_artifacts.pkl}`.
  - `two_tower_text.py::TwoTowerTextScorer` — bge-large-en-v1.5 frozen backbone + 64-dim projection + 128/64 MLP towers. Trained by `backend/train/train_tt.py`. Each (seed, fold) artifact under `backend/models/<profile>/tt_text/seed{S}_fold{F}/{artifact.pt, isotonic.pkl, card.json}`; the `current` file lists active members.
  - `ensemble.py::EnsembleScorer` — 0.7 LGBM + 0.3 TT calibrated blend. `TwoTowerMeanEnsemble` averages the 30 TT instances into one virtual scorer.
  - `heuristic_v1.py::HeuristicV1Scorer` — pure-Python fallback when no trained models exist.
- **`backend/profile_manager.py`** — atomic swap between profiles. `ProfileManager.switch(name)` rebuilds the recommender under a lock; readers call `.current()`.
- **`backend/recommender_v1.py::ContractV1Recommender`** — wraps the active scorer + LP/fund data, emits `/api/recommend` response shape including `reasons` (natural-language), `score_breakdown` (per-ensemble-member raw × weight), and `feature_contributions` (7 groups per `configs/explain_groups.yaml`). **Full precompute cache (D19)**: at startup, `_build_full_cache()` precomputes all response payloads for LP mode (top-100 funds per LP) and GP mode (all LPs per fund). Every API call becomes a dict lookup + exclude filter + confidence rebucket (~0.1ms). Disable with `PE_DISABLE_SCORE_CACHE=1` to fall back to uncached Tier A path.
- **`backend/data_pipeline/`** — per-pension scrapers + `build_dataset.py` (writes `backend/data/<profile>/{investors,funds,interactions}.csv` + `manifest.json`) + `enrich_funds.py` (extracts strategy/sector/geography/sequence from names and synthesizes target-size from LP commitments — see deviation D4).

### Web app + API endpoints

`web/app.py` is the FastAPI BFF. Lifespan builds a `ProfileManager` that defaults to `public` (or `synthetic` if `public/` is absent). Endpoints:

- `POST /api/recommend` — active-profile recommendation, returns `{kind, deal_id, name, score, score_breakdown, reasons, feature_contributions, fund, ...}`.
- `GET /api/profiles` + `POST /api/profile` — list + atomic swap.
- `GET /api/explain-groups` — single-source-of-truth bucket labels + colors from `configs/explain_groups.yaml`.
- `GET /api/drift` — PSI drift vs. `backend/data/<profile>/baselines/`.
- `GET /api/model-card` — fed from `lgbm_meta.json`.
- `GET /api/metrics` — returns `{profile, ablation}` for the active profile (legacy synthetic-pipeline block retired 2026-04-23 — D11).
- `GET /api/investors`, `GET /api/deals`, `GET /api/training-summary` — legacy-compatible passthroughs.

**There is no Ray Serve in this repo anymore.** The older deploy wiring was removed; the BFF uses in-process recommenders via the profile manager. If you see legacy references to a Ray Serve client, they're stale — delete.

### CSV schema (Profile Contract v1)

`public` / `private` profiles use **string categoricals, not integer codes**:

- `investors.csv`: `investor_id, name, type, region, risk_profile, aum_usd_millions, typical_bite_min, typical_bite_max, ips_text`
- `funds.csv`: `fund_id, name, gp_firm_id, gp_firm_name, fund_sequence_number, vintage_year, vintage_half, target_size_usd_millions, strategy, sector, geography, gp_track_record_irr_percentile, description_text, ppm_text` (+ `target_size_estimated` after enrichment)
- `interactions.csv`: `investor_id, fund_id, commitment_date, commitment_usd_millions, disclosure_lag_months, realized_irr, realized_multiple, current_status`

The `synthetic` profile keeps the legacy integer-coded schema (`investorId`/`dealId`/etc.); `web/app.py` has `_active_investors_df` / `_active_deals_df` helpers that adapt whichever profile is live.

### Running the model pipeline (Contract v1)

From repo root:

```bash
# Data
python -m backend.data_pipeline.build_dataset --profile public
python -m backend.data_pipeline.enrich_funds backend/data/public/funds.csv \
    --interactions backend/data/public/interactions.csv

# LGBM (primary scorer) — ~2 seconds
python -m backend.train.train_lgbm --profile public

# TT-text ensemble (secondary) — ~5 minutes on a 4070 Ti
python -m backend.train.train_tt --profile public \
    --seeds 42 137 314 271 619 --folds 6 --epochs 20

# Phase 10 ablation (writes backend/models/public/ablation.json)
python -m backend.ablation --profile public

# Serve
uvicorn web.app:app --host 127.0.0.1 --port 5000
```

### Path discovery

`web/app.py::_first_existing_dir` resolves `RECSYS_DIR`, `DATA_DIR`, `MODELS_DIR`. Keep `backend/data/` and `backend/models/` intact.

### Known cross-cutting quirks

- `training_summary.json` is now produced by `backend/train/summarize.py`, which rolls up `tt_text/seed*_fold*/card.json` + `lgbm_meta.json` + `ablation.json` into a profile-scoped summary with relative paths only (D11).
- `/api/metrics` returns only the ablation block on the active profile (D11 retired the legacy `two_tower_metrics` / `deep_ranking_metrics` / `two_stage_metrics` shape).
- Browser caches `app.js` aggressively. Bump the `?v=` query param on `<script src="/static/app.js">` (in `web/static/index.html`) whenever JS changes, or force a hard reload.
- Raw scraped PDFs live under `backend/data/_raw/<pension>/` and are `.gitignore`-d. Re-acquiring them uses Claude-in-Chrome JS blob downloads for pensions behind Cloudflare (NYSCRF, WSIB, Florida SBA).
- Spec deviations are tracked in `docs/superpowers/specs/deviations.md`. Always add a D{n} entry when shipping a knowing divergence.
