# PE Fund Recommender — Dual-Sided (LP Mode + GP Mode)

A production-grade private-equity fund recommender.

## One-line pitch

A dual-sided PE fund recommender — LP Mode for captive LP users, GP Mode for GP-advisor users — with honest cold-start evaluation, calibrated ensemble uncertainty, and a path to productization on richer internal data.

## Headline numbers (2026-04-21 ablation)

| Scorer | Warm NDCG@10 | Cold NDCG@10 | Hit@10 | MRR |
|---|---|---|---|---|
| random_baseline | 0.213 | 0.143 | 0.60 | 0.313 |
| lgbm_lambdarank | 0.215 | 0.187 | 0.40 | 0.231 |
| tt_text_ensemble | 0.228 | 0.211 | 0.40 | 0.241 |
| heuristic_v1 | 0.357 | **0.266** | **1.00** | 0.451 |
| **ensemble_blend_active** | **0.400** | 0.233 | **1.00** | **0.556** |

**The active blend** (0.3 LGBM + 0.1 TT-text + 0.6 heuristic_v1.1) was found via blend-search on 2026-04-21. It lifts warm NDCG@10 by **+77% relative** over the original 0.7/0.3 blend and retains 91% of pure-heuristic cold performance. See `deviations.md` §D9.

## Quick start

```bash
# one-time setup
python3 -m venv .venv
source .venv/bin/activate                 # Windows bash: source .venv/Scripts/activate
pip install -r backend/requirements.txt
pip install -r web/requirements.txt

# run the web app
uvicorn web.app:app --host 127.0.0.1 --port 5000 --reload
```

Open `http://127.0.0.1:5000`:
- **LP Mode** (default): select an investor → top-10 fund recommendations
- **GP Mode** (topbar toggle): select a fund → top-8 LP recommendations with inference-direction banner
- `/validation` — compliance-review-style single-page render of all 7 artifact panels

## Deploy on Render Free

This repo includes a `render.yaml` Blueprint and a Dockerfile tuned for Render's Free web service tier.

- Service type: Web Service
- Runtime: Docker
- Plan: Free
- Health check path: `/api/profiles`
- Entrypoint: `web.render_app:app`

The Render entrypoint disables the startup score precompute and TT-text ensemble loading so the public demo can boot on a small free instance. It still serves the same UI and uses the shipped LGBM + heuristic scoring path.

To deploy, push this repo to GitHub, then in Render choose **New > Blueprint** and select this repository. Render reads `render.yaml` and creates the free Docker-backed web service.

## Repo layout

```
backend/
  data_pipeline/          # scrapers + dataset builder (40+ pensions across US/CA/EU/APAC/UK)
  scorers/                # Scorer Protocol + LGBM + TwoTowerText + Heuristic + Ensemble
  train/                  # training entry points (train_lgbm.py, train_tt.py)
  monitoring/drift.py     # PSI-based drift check
  ablation.py             # Phase-10 warm + cold-start ablation
  blend_search.py         # weight-search over ensemble configurations (NEW, 2026-04-21)
  recommender_v1.py       # Contract v1 recommender (LP + GP Mode)
  profile_manager.py      # atomic profile swap
  models/public/          # trained artifacts (LGBM, TT-text 30-instance ensemble, ablation, blend_search)
  data/public/            # 8 LPs × 2102 funds × 2593 commitments
web/
  app.py                  # FastAPI BFF; 18 endpoints
  static/                 # vanilla-JS SPA + /validation compliance page
configs/
  explain_groups.yaml     # SSOT for UI explain-panel labels/colors
  confidence_thresholds.yaml
tests/                    # 384 passing, 4 skipped
```

## The dual-sided API

- `POST /api/recommend` — LP Mode: given `investor_id`, return top-K fund recommendations.
- `POST /api/recommend-lps-for-fund` — GP Mode: given `fund_id`, return top-K LP recommendations. Response carries `inference_direction: "gp_view_inferential"` (deviation D7 — symmetric scoring, inferentially valid but not empirically GP-side-trained).
- `GET /api/metrics` — model card + warm + cold ablation.
- `GET /api/drift` — PSI-based drift check.
- `GET /api/explain-groups` — explain-panel groups (single source of truth).
- `GET /api/deviations` — parsed `deviations.md` (D1–D9).
- `GET /api/data-quality-distribution` — investor tier distribution.
- `GET /api/model-card` — lgbm_meta.json passthrough.
- `GET /api/training-summary` — training metadata.
- `GET /validation` — single-page compliance-review render of every artifact.

## Deviations log

`docs/superpowers/specs/deviations.md` — every intentional divergence from the design spec, with revert path. D1–D9 as of 2026-04-21.

Most recent (D9, 2026-04-21): default ensemble reweighted from `0.7 LGBM + 0.3 TT` to `0.3 LGBM + 0.1 TT + 0.6 heuristic_v1.1` after blend-search; heuristic_v1.1 adds a `gp_relationship` signal (prior LP→GP-firm commitment count) so real LPs with GP history rank above thin-tier LPs in GP Mode. `backend/models/public/blend_search.json` has the full evidence.

## Running the ML pipeline

```bash
# build the dataset (scrapers → investors.csv / funds.csv / interactions.csv)
python -m backend.data_pipeline.build_dataset --profile public
python -m backend.data_pipeline.enrich_funds backend/data/public/funds.csv \
    --interactions backend/data/public/interactions.csv

# train LGBM (~2 seconds on CPU)
python -m backend.train.train_lgbm --profile public

# train TT-text ensemble (~5 minutes on a 4070 Ti; 30 instances)
python -m backend.train.train_tt --profile public \
    --seeds 42 137 314 271 619 --folds 6 --epochs 20

# ablation (warm + cold folds)
python -m backend.ablation --profile public

# blend-search (weight-search over ensemble configurations, no retraining)
python -m backend.blend_search --profile public

# serve
uvicorn web.app:app --host 127.0.0.1 --port 5000
```

## Testing

```bash
pytest -q
```
