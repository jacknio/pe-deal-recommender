"""Reproducibility regression: two runs with seed=42 produce byte-identical CSVs."""
from __future__ import annotations

from pathlib import Path

import pytest


def test_synth_build_byte_identical_twice(tmp_path_factory):
    from backend.data_pipeline.synth import build as synth_build

    tmp_a = tmp_path_factory.mktemp("synth_run_a")
    tmp_b = tmp_path_factory.mktemp("synth_run_b")
    public_root = Path("backend/data/public")

    for out in (tmp_a, tmp_b):
        synth_build.build(
            out_root=out,
            public_root=public_root,
            seed=42,
            n_funds=500,
            today_year=2026,
        )

    for name in ("investors.csv", "funds.csv", "interactions.csv"):
        a_bytes = (tmp_a / name).read_bytes()
        b_bytes = (tmp_b / name).read_bytes()
        assert a_bytes == b_bytes, f"{name} differs between two seeded runs"
