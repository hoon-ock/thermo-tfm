"""The inference grid loader: the boundary between measurement and analysis."""

from __future__ import annotations

import pandas as pd
import pytest

from thermotfm.reports import grid


def _write_cell(root, dataset, n, ks=(0, 2), seeds=(0, 1), *, curves=True,
                methods=("tabicl",)):
    d = root / grid.run_name(dataset, n)
    d.mkdir(parents=True, exist_ok=True)
    rows = [
        {"task": f"xsys_pair_k{k}", "method": method, "seed": seed,
         "system_id": f"s{i}", "y_true": float(i), "pred_mean": float(i) + 0.1}
        for k in ks for seed in seeds for i in range(4) for method in methods
    ]
    pd.DataFrame(rows).to_parquet(d / "predictions.parquet", index=False)
    if curves:
        pd.DataFrame(
            [{"method": method, "seed": 0, "k": k, "system_id": f"s{i}",
              "x1": 0.5, "ln_gamma": 0.3}
             for k in ks for i in range(4) for method in methods]
        ).to_parquet(d / "curves.parquet", index=False)


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.setattr(grid, "EVAL_DIR", tmp_path)
    for n in (50, 200):
        _write_cell(tmp_path, "d1", n)
    return tmp_path


def test_a_run_is_named_for_its_dataset_and_context_size():
    assert grid.run_name("d1", 1000) == "d1_spread_n1000"


def test_available_reports_every_cell_and_which_are_on_disk(tiny):
    a = grid.available(datasets=("d1",), sizes=(50, 200, 1000))
    assert len(a) == 3
    assert a[a["n_context"].isin((50, 200))]["present"].all()
    assert not a[a["n_context"] == 1000]["present"].any()


def test_a_partial_grid_is_refused_rather_than_drawn(tiny):
    with pytest.raises(FileNotFoundError):
        grid.load_grid(datasets=("d1",), sizes=(50, 200, 1000))


def test_a_missing_cell_can_be_skipped_when_asked(tiny):
    g = grid.load_grid(datasets=("d1",), sizes=(50, 200, 1000), require=False)
    assert set(g["n_context"]) == {50, 200}


def test_the_axes_become_columns(tiny):
    g = grid.load_grid(datasets=("d1",), sizes=(50, 200))
    for col in ("dataset", "n_context", "k"):
        assert col in g.columns
    assert set(g["n_context"]) == {50, 200}
    assert set(g["k"]) == {0, 2}


def test_curves_come_back_with_the_same_axes(tiny):
    c = grid.load_curves(datasets=("d1",), sizes=(50, 200))
    assert set(c["n_context"]) == {50, 200} and set(c["k"]) == {0, 2}


def test_a_method_outside_the_paper_is_dropped_at_the_boundary(tmp_path, monkeypatch):
    """A saved run can hold methods the comparison no longer includes.

    They are filtered where the run is read, so no report has to remember to.
    """
    monkeypatch.setattr(grid, "EVAL_DIR", tmp_path)
    _write_cell(tmp_path, "d1", 50, methods=("tabicl", "constant", "fb_three"))
    assert set(grid.load_grid(datasets=("d1",), sizes=(50,))["method"]) == {"tabicl"}
    assert set(grid.load_curves(datasets=("d1",), sizes=(50,))["method"]) == {"tabicl"}


def test_cells_summarises_what_the_grid_holds(tiny):
    c = grid.cells(grid.load_grid(datasets=("d1",), sizes=(50, 200)))
    assert set(c.columns) >= {"dataset", "k", "n_context", "n_systems", "n_seeds"}
    assert (c["n_seeds"] == 2).all()
    assert len(c) == 2 * 2  # sizes x rungs


def test_a_run_outside_the_grid_is_addressed_by_name(tiny):
    d = tiny / "variant_thermo_d1_n1000"
    d.mkdir()
    pd.DataFrame(
        [{"task": "xsys_pair_k2", "method": "tabicl_s34", "seed": 0,
          "system_id": "s0", "y_true": 0.0, "pred_mean": 0.1}]
    ).to_parquet(d / "predictions.parquet", index=False)
    got = grid.satellite("variant_thermo_d1_n1000")
    assert set(got["k"]) == {2} and set(got["run"]) == {"variant_thermo_d1_n1000"}
    with pytest.raises(FileNotFoundError):
        grid.satellite("variant_general_d1_n1000")
