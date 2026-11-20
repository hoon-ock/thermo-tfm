"""The inference grid loader: the boundary between measurement and analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from thermotfm.reports import grid


def _write_cell(root, dataset, rule, n, ks, seeds=(0, 1)):
    d = root / grid.run_name(dataset, rule, n)
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    suffix = "" if rule == "spread" else f"_{rule}"
    for k in ks:
        for seed in seeds:
            for i in range(4):
                rows.append({
                    "task": f"xsys_pair_k{k}{suffix}" if k else "xsys_pair_k0",
                    "method": "tabicl", "seed": seed, "system_id": f"s{i}",
                    "y_true": float(i), "pred_mean": float(i) + 0.1,
                })
    pd.DataFrame(rows).to_parquet(d / "predictions.parquet", index=False)


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.setattr(grid, "EVAL_DIR", tmp_path)
    for rule in grid.RULES:
        ks = (0, 2) if rule == "spread" else (2,)
        for n in (50, 200):
            _write_cell(tmp_path, "d2", rule, n, ks)
    return tmp_path


def test_available_reports_every_cell_and_which_are_on_disk(tiny):
    a = grid.available(datasets=("d2",), sizes=(50, 200, 1000))
    assert len(a) == 3 * 3
    assert a[a["n_context"].isin((50, 200))]["present"].all()
    assert not a[a["n_context"] == 1000]["present"].any()


def test_a_partial_grid_is_refused_rather_than_drawn(tiny):
    with pytest.raises(FileNotFoundError, match="partial grid"):
        grid.load_grid(datasets=("d2",), sizes=(50, 200, 1000))


def test_the_axes_become_columns(tiny):
    g = grid.load_grid(datasets=("d2",), sizes=(50, 200))
    for col in ("dataset", "rule", "n_context", "k", "rule_applies"):
        assert col in g.columns
    assert set(g["rule"]) == set(grid.RULES)
    assert set(g["n_context"]) == {50, 200}
    assert set(g["k"]) == {0, 2}


def test_the_rule_free_rung_reaches_every_rule_and_is_marked(tiny):
    """k = 0 is run once; sharing it must be visible in the data, not implied."""
    g = grid.load_grid(datasets=("d2",), sizes=(50, 200))
    k0 = g[g["k"] == 0]
    assert set(k0["rule"]) == set(grid.RULES)
    assert not k0["rule_applies"].any()
    assert g[g["k"] == 2]["rule_applies"].all()
    # Shared, not re-measured: identical predictions under every rule.
    by_rule = {r: h.sort_values("system_id")["pred_mean"].to_numpy()
               for r, h in k0[k0["n_context"] == 50].groupby("rule")}
    ref = by_rule[grid.RULE_FREE_SOURCE]
    assert all(np.array_equal(v, ref) for v in by_rule.values())


def test_sharing_can_be_turned_off(tiny):
    g = grid.load_grid(datasets=("d2",), sizes=(50,), share_rule_free_k=False)
    assert set(g[g["k"] == 0]["rule"]) == {grid.RULE_FREE_SOURCE}


def test_cells_summarises_what_the_grid_holds(tiny):
    c = grid.cells(grid.load_grid(datasets=("d2",), sizes=(50, 200)))
    assert set(c.columns) >= {"dataset", "rule", "k", "n_context", "n_systems",
                              "n_seeds", "rule_applies"}
    assert (c["n_seeds"] == 2).all()
    assert len(c) == 3 * 2 * 2  # rules x sizes x rungs present per rule


def test_a_missing_cell_can_be_skipped_when_asked(tiny):
    g = grid.load_grid(datasets=("d2",), sizes=(50, 200, 1000), require=False)
    assert set(g["n_context"]) == {50, 200}
