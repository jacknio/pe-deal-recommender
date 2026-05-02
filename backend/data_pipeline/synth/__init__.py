"""Statistical-bootstrap synthetic profile generator.

Entry point: `python -m backend.data_pipeline.synth.build --profile synthetic`.

Sub-modules:
    archetypes          8 LP archetype definitions + samplers
    names               curated fictional LP + GP name banks
    fit_distributions   fits marginals on cleaned gold tier
    outcome_model       IRR/multiple/status + vintage delta + j-curve
    fund_generator      generates funds (GP-series naming, sequences, sizes)
    interaction_generator  generates interactions with re-up dynamics
    templates           fund description + IPS text templates
    calibration         KS / chi-squared / MI / NN-distance report
    build               CLI driver
"""
