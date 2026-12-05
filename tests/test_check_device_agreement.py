"""The device comparison: is a CPU/GPU difference larger than the seed scatter?"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "check_device_agreement", REPO / "experiments" / "check_device_agreement.py"
)
CHECK = importlib.util.module_from_spec(_spec)
sys.modules["check_device_agreement"] = CHECK
_spec.loader.exec_module(CHECK)


def _run(root, name, *, jitter=0.0, shift=0.0, seeds=(0, 1, 2), seed_spread=0.05,
         device="cpu", disjoint_seeds=False):
    """A run directory whose predictions move `seed_spread` between seeds.

    `disjoint_seeds` gives each seed its own systems, as a cross-system task
    does: no query row is then scored by more than one seed.
    """
    import json

    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for seed in seeds:
        for i in range(30):
            base = 0.5 + 0.01 * i + seed_spread * seed
            sid = f"s{seed}_{i}" if disjoint_seeds else f"s{i}"
            rows.append({
                "split": "d1", "task": "xsys_pair_k2", "method": "tabicl",
                "seed": seed, "system_id": sid, "query_index": i,
                "y_true": 0.5 + 0.01 * i,
                "pred_mean": base + shift + jitter * rng.standard_normal(),
                "pred_std": 0.2, "pred_lo90": base - 0.3, "pred_hi90": base + 0.3,
                "log_prob": -0.5,
            })
    pd.DataFrame(rows).to_parquet(d / "predictions.parquet", index=False)
    (d / "config.json").write_text(json.dumps(
        {"methods": [{"name": "tabicl", "device": device}]}))
    return name


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(CHECK, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(CHECK, "TABLE_DIR", tmp_path / "tables")
    return tmp_path


def _pred_mean(table):
    return table[table["column"] == "pred_mean"].iloc[0]


def test_identical_runs_agree(runs):
    _run(runs, "a", device="cpu")
    _run(runs, "b", device="cuda")
    t = CHECK.compare("a", "b")
    assert t["identical"].all()
    assert not t["material"].any()
    assert list(t["device_a"])[0] == "cpu" and list(t["device_b"])[0] == "cuda"


def test_a_difference_below_the_seed_scatter_is_not_material(runs):
    """Float noise between devices must not read as a finding."""
    _run(runs, "a")
    _run(runs, "b", jitter=1e-6, device="cuda")
    row = _pred_mean(CHECK.compare("a", "b"))
    assert row["row_max_abs_diff"] > 0
    assert not row["material"]


def test_a_difference_at_the_seed_scatter_is_material(runs):
    """The yardstick is the noise the project already reads everything against."""
    _run(runs, "a")
    _run(runs, "b", jitter=0.0, shift=0.4, device="cuda")
    row = _pred_mean(CHECK.compare("a", "b"))
    assert row["material"]
    assert row["shift_over_scatter"] >= CHECK.MATERIAL_RATIO


def test_the_statistic_is_read_per_seed_not_per_row(runs):
    """Each seed holds out its own partition, so no row is scored by them all.

    The first version pivoted row-wise, found nothing in common, and reported
    agreement off an all-NaN yardstick.
    """
    _run(runs, "a", disjoint_seeds=True)
    _run(runs, "b", disjoint_seeds=True, device="cuda")
    t = CHECK.compare("a", "b")
    assert t["judged"].all(), "a disjoint partition must still be judgeable"
    assert np.isfinite(t["seed_scatter"]).all()


def test_runs_that_scored_different_rows_are_refused(runs):
    _run(runs, "a")
    _run(runs, "b")
    p = runs / "b" / "predictions.parquet"
    f = pd.read_parquet(p)
    f["system_id"] = f["system_id"] + "_other"
    f.to_parquet(p, index=False)
    with pytest.raises(SystemExit, match="share no rows"):
        CHECK.compare("a", "b")


def test_the_seed_scatter_needs_more_than_one_seed(runs):
    _run(runs, "a", seeds=(0,))
    _run(runs, "b", seeds=(0,), device="cuda")
    t = CHECK.compare("a", "b")
    assert t["seed_scatter"].isna().all()
    assert not t["material"].any()  # unknown is not a finding
