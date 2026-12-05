"""The boundary the analysis reads: one tidy frame per artifact kind."""

import pandas as pd
import pytest

from thermotfm.reports import grid


def _cell(root, dataset, rule, n, *, ks=(0, 2), curves=True, consistency=True):
    """A cell on disk, with the columns the prediction step writes."""
    d = root / grid.run_name(dataset, rule, n)
    d.mkdir(parents=True)
    rows = [{"method": "tabicl", "seed": s, "system_id": f"{dataset}_sys{i}",
             "task": f"xsys_pair_k{k}" + ("" if rule == "spread" else f"_{rule}"),
             "y_true": 0.1 * i, "pred_mean": 0.1 * i + 0.01}
            for k in ks for s in (0, 1) for i in range(3)]
    pd.DataFrame(rows).to_parquet(d / "predictions.parquet", index=False)
    if curves:
        pd.DataFrame([{"method": "tabicl", "seed": 0, "k": k, "axis": "x",
                       "system_id": f"{dataset}_sys{i}", "x1": 0.5,
                       "ln_gamma1": 0.3}
                      for k in ks for i in range(3)]).to_parquet(
            d / "curves.parquet", index=False)
    if consistency:
        pd.DataFrame([{"method": "tabicl", "seed": 0, "k": k,
                       "system_id": f"{dataset}_sys{i}",
                       "gibbs_duhem_mean": 0.02}
                      for k in ks for i in range(3)]).to_parquet(
            d / "consistency.parquet", index=False)
    (d / "config.json").write_text("{}")
    return d


@pytest.fixture
def one_dataset(tmp_path, monkeypatch):
    """D1 at two sizes and two rules, the drawn rule carrying no curves."""
    monkeypatch.setattr(grid, "EVAL_DIR", tmp_path)
    for n in (50, 1000):
        _cell(tmp_path, "d1", "spread", n, ks=(0, 2))
        _cell(tmp_path, "d1", "random", n, ks=(2,), curves=False,
              consistency=False)
    return tmp_path


def test_every_kind_comes_back_with_the_grid_axes_attached(one_dataset):
    for load, kind in ((grid.load_grid, "predictions"),
                       (grid.load_curves, "curves"),
                       (grid.load_consistency, "consistency")):
        got = load(datasets=("d1",), rules=("spread", "random"),
                   sizes=(50, 1000), require=False)
        assert len(got), kind
        for col in ("dataset", "rule", "n_context", "k", "rule_applies"):
            assert col in got.columns, f"{kind} is missing {col}"
        assert set(got["n_context"]) == {50, 1000}, kind


def test_the_rung_no_rule_can_act_on_is_shared_and_labelled(one_dataset):
    """k = 0 is run once, under spread, and marked where it is borrowed.

    Re-running it per rule would buy numbers identical by construction;
    borrowing it silently would let a reader take it for a measurement the
    rule was part of.
    """
    got = grid.load_curves(datasets=("d1",), rules=("spread", "random"),
                           sizes=(50,), require=False)
    free = got[got["k"] == 0]
    assert set(free["rule"]) == {"spread", "random"}
    assert not free["rule_applies"].any()
    assert got[got["k"] == 2]["rule_applies"].all()

    alone = grid.load_curves(datasets=("d1",), rules=("spread", "random"),
                             sizes=(50,), require=False,
                             share_rule_free_k=False)
    assert set(alone[alone["k"] == 0]["rule"]) == {"spread"}


def test_a_hole_in_the_grid_stops_the_read(one_dataset):
    """A partial grid draws a curve nobody measured, so it raises instead."""
    with pytest.raises(FileNotFoundError, match="absent"):
        grid.load_grid(datasets=("d1",), rules=("spread",),
                       sizes=(50, 200, 1000))
    with pytest.raises(FileNotFoundError, match="no curves.parquet"):
        grid.load_curves(datasets=("d1",), rules=("random",), sizes=(50,))


def test_a_run_outside_the_grid_is_addressed_by_name(one_dataset, tmp_path):
    _cell(tmp_path, "ood", "d1", 0, ks=(0, 2))
    got = grid.satellite(grid.run_name("ood", "d1", 0))
    assert set(got["k"]) == {0, 2} and set(got["run"]) == {"ood_d1_n0"}
    with pytest.raises(FileNotFoundError, match="predict.sbatch"):
        grid.satellite("variant_thermo_d1_n1000")
