"""Tests for the S2.4b curve figure's data preparation.

One bug here produced a figure I then described wrongly: curves from three
per-seed runs were concatenated and grouped by ``system_id`` alone, so a
system scored under two seeds carried 402 rows instead of 201. Sorted by
``x1`` the two seeds interleave, and matplotlib draws a zigzag between them --
which reads exactly like the high-frequency oscillation the figure exists to
show. Nothing caught it because nothing checked the shape of what was plotted.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _report_module():
    """Import ``experiments/archive/s24b_report.py``, which is a script, not a package."""
    path = REPO_ROOT / "experiments" / "archive" / "s24b_report.py"
    spec = importlib.util.spec_from_file_location("s24b_report", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["s24b_report"] = module
    spec.loader.exec_module(module)
    return module


def _curves(system_id: str, seeds: tuple[int, ...], methods=("tabpfn", "tabicl")):
    """Saved-curve rows for one system under one or more seeds."""
    grid = np.linspace(0.005, 0.995, 201)
    rows = []
    for seed in seeds:
        for method in methods:
            rows.append(
                pd.DataFrame(
                    {
                        "method": method,
                        "seed": seed,
                        "split": "d1_thermoml",
                        "system_id": system_id,
                        "model_name": "experiment",
                        "T_K": 330.0,
                        "x1": grid,
                        # Seed-dependent, so interleaving would be visible.
                        "ln_gamma1": 0.5 * grid + 0.1 * seed,
                        "ln_gamma2": 0.5 * (1.0 - grid),
                        "context_x1": np.nan,
                        "context_y": np.nan,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def test_one_seed_per_panel() -> None:
    """A system scored under two seeds must yield one curve, not two overlaid.

    This is the regression. Against the old `_curve_entries`, which grouped by
    `system_id` alone, the entry carried 402 points per method.
    """
    pytest.importorskip("pyarrow")
    module = _report_module()
    system_id = "d1::A|B"
    curves = _curves(system_id, seeds=(0, 1))

    picked = module.stratified_curve_systems(curves)
    if picked.empty:
        # The real GE/RT table drives selection; drive it directly instead.
        picked = pd.DataFrame(
            [{"system_id": system_id, "seed": 0, "ge_over_rt": 0.1, "band": "near ideal"}]
        )
    entries = module._curve_entries(curves, picked)

    assert len(entries) == 1
    entry = entries[0]
    assert len(entry["grid"]) == 201
    for method, values in entry["predictions"].items():
        assert len(values) == len(entry["grid"]), f"{method} has overlaid seeds"
    # The lower seed is the one kept, so the offset is seed 0's.
    assert entry["predictions"]["tabpfn"][0] == pytest.approx(0.5 * 0.005)


def test_strata_span_the_non_ideality_range() -> None:
    """Panels must not all come from one end of the GE/RT ranking."""
    pytest.importorskip("pyarrow")
    module = _report_module()
    if not (REPO_ROOT / "data/splits/d1_thermoml.parquet").exists():
        pytest.skip("D1 split not built")

    ge = module.measured_ge_over_rt()
    ranked = ge.sort_values()
    # Six real systems: the two most negative, two nearest zero, two most positive.
    system_ids = list(ranked.index[:2]) + list(
        ranked.abs().nsmallest(2).index
    ) + list(ranked.index[-2:])
    curves = pd.concat([_curves(s, seeds=(0,)) for s in system_ids], ignore_index=True)

    picked = module.stratified_curve_systems(curves)
    assert set(picked["band"]) == {"negative deviation", "near ideal", "positive deviation"}
    assert picked["system_id"].is_unique
    assert picked["ge_over_rt"].iloc[0] < picked["ge_over_rt"].iloc[-1]
