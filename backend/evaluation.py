"""Legacy two-stage evaluation module — RETIRED on 2026-04-23.

See `docs/superpowers/specs/deviations.md` D11 for rationale. All functions
that previously lived here — `evaluate_metrics_implicit`,
`evaluate_two_stage_pipeline`, `evaluate_hit_ratio`, `score_all_deals_for_investor`,
`load_trained_models` — operated on the synthetic integer-coded
`backend/data/` schema (50 investors × 1000 deals) and the legacy
`TwoTowerModel` + `PairwiseDeepRankingModel` checkpoints. They were never
retrained on the production `public` profile; the metrics they emitted
(`backend/models/evaluation_results.json`, now archived under
`backend/models/.legacy/`) were misleading by the time they were still in
the UI.

The canonical evaluation surface is now `backend/ablation.py`, which
compares every scorer (random, most_popular, cosine_text, heuristic_v1,
lgbm_lambdarank, tt_text_mean_ensemble, ensemble_blend_active) on the
widened public-profile fund pool with non-saturating metrics
(NDCG@100, MAP@100, Recall@100, lift-over-random).

`backend/model_evaluation.ipynb` is similarly retired. Re-running it will
fail at the import below, which is the intended signal.
"""
raise ImportError(
    "backend.evaluation is retired (D11, 2026-04-23). Use backend.ablation "
    "for the canonical scorer evaluation surface."
)
