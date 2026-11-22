"""Guards for S3.6b, the consistency-against-k ladder.

Each test pins a failure this report exists to prevent, not a behaviour it
happens to have:

* a ladder whose rungs score different systems would measure the partition
  rather than k -- S3.6 measured that confound at 0.045 MAE and refuses on it;
* a collapsed prediction satisfies three of the five consistency metrics
  exactly, which is the trap S3.3 fell into when its two flat arms took the
  best Gibbs-Duhem residual in the table;
* a change inside the seed scatter is not a change;
* a run filed under one k that actually evaluated another would be silently
  wrong, and the file name is not evidence.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _report_module():
    path = REPO / "experiments" / "report_consistency.py"
    spec = importlib.util.spec_from_file_location("report_consistency", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["report_consistency"] = module
    spec.loader.exec_module(module)
    return module


S36B = _report_module()


def _cons(entries):
    """`entries` is (method, k, seed, system, gd, osc)."""
    return pd.DataFrame(
        [
            {
                "method": m, "k": k, "seed": s, "system_id": sid,
                "gd_residual_norm": gd, "gd_integral_mismatch": gd / 2,
                "pure_limit_max": 0.008, "roughness_norm": 11.0,
                "slope_oscillation": osc,
            }
            for m, k, s, sid, gd, osc in entries
        ]
    )


def test_pairing_accepts_a_ladder_whose_rungs_share_their_systems():
    cons = _cons(
        [("tabicl", k, 0, sid, 0.15, 2.0) for k in (0, 2, 5) for sid in ("a", "b", "c")]
    )
    row = S36B.pairing(cons).iloc[0]
    assert row["ladder_identical"]
    assert row["n_shared_across_ks"] == 3


def test_pairing_catches_rungs_that_scored_different_systems():
    """The failure `min_rows` exists to prevent, made concrete."""
    cons = pd.concat(
        [
            _cons([("tabicl", 0, 0, sid, 0.15, 2.0) for sid in ("a", "b", "c")]),
            _cons([("tabicl", 5, 0, sid, 0.15, 2.0) for sid in ("a", "b", "d")]),
        ]
    )
    row = S36B.pairing(cons).iloc[0]
    assert not row["ladder_identical"]
    assert row["n_shared_across_ks"] == 2


def _grid_cell(root, rule, entries, curves=None):
    """A grid cell on disk, carrying `k` and the seed as columns."""
    d = root / f"{S36B.DATASET}_{rule}_n{S36B.N_CONTEXT}"
    d.mkdir(parents=True)
    _cons(entries).to_parquet(d / "consistency.parquet")
    if curves is not None:
        curves.to_parquet(d / "curves.parquet")
    (d / "config.json").write_text("{}")
    return d


def test_the_report_refuses_a_ladder_that_is_not_paired(tmp_path, monkeypatch):
    """Refuse, do not warn: a plausible-looking wrong curve is the worst output."""
    from thermotfm.reports import grid as grid_io

    eval_dir = tmp_path / "eval"
    entries = [("tabicl", k, 0, sid, 0.15, 2.0)
               for k, systems in ((0, ("a", "b")), (2, ("a", "c")), (5, ("a", "c")))
               for sid in systems]
    _grid_cell(eval_dir, "spread", entries)
    monkeypatch.setattr(grid_io, "EVAL_DIR", eval_dir)
    monkeypatch.setattr(S36B, "TABLE_DIR", tmp_path / "tables")
    monkeypatch.setattr(S36B, "SEEDS", (0,))
    monkeypatch.setattr(S36B, "SOURCES", {"base": ("grid", "spread")})
    with pytest.raises(SystemExit, match="not paired"):
        S36B.main([])


def test_load_rejects_a_source_missing_a_rung(tmp_path, monkeypatch):
    """A run has to carry the ladder it is filed under.

    The rung used to live in the directory name and the check compared it
    against `config.json`. Now `k` is a column, so the question is whether
    every rung is actually present -- a source that ran three of the ladder's
    rungs would otherwise contribute a mean over fewer seeds than the row
    beside it, looking the same.
    """
    from thermotfm.reports import grid as grid_io

    eval_dir = tmp_path / "eval"
    _grid_cell(eval_dir, "spread",
               [("tabicl", 0, 0, "a", 0.15, 2.0), ("tabicl", 2, 0, "a", 0.15, 2.0)])
    monkeypatch.setattr(grid_io, "EVAL_DIR", eval_dir)
    monkeypatch.setattr(S36B, "SEEDS", (0,))
    monkeypatch.setattr(S36B, "SOURCES", {"base": ("grid", "spread")})
    with pytest.raises(SystemExit, match="missing rungs \\[5\\]"):
        S36B.load()


def _curves(entries):
    """`entries` is (method, k, system, span) -- a two-point curve of that span."""
    rows = []
    for m, k, sid, span in entries:
        for x, g in ((0.1, 0.0), (0.9, span)):
            rows.append(
                {"method": m, "k": k, "seed": 0, "system_id": sid,
                 "x1": x, "ln_gamma1": g, "ln_gamma2": -g}
            )
    return pd.DataFrame(rows)


def test_collapse_flags_a_flat_method_and_spares_a_live_one():
    curves = _curves(
        [("constant", 0, "a", 0.0), ("flat", 0, "a", 0.02), ("tabicl", 0, "a", 0.8)]
    )
    out = S36B.collapse(curves, reference_span=1.0).set_index("method")
    assert out.loc["flat", "collapsed"], "2% of the data's range says nothing"
    assert not out.loc["tabicl", "collapsed"]
    assert out.loc["tabicl", "over_data"] == pytest.approx(0.8)


def test_the_collapse_guard_can_actually_fire():
    """The first version could not, and said 'nothing collapsed' regardless.

    It compared each span to ten times `constant`'s, and `constant`'s span is
    exactly zero -- so the criterion was `span < 0`, false for every method
    including a dead one. A guard that cannot fire is worse than no guard: it
    reports reassurance it never checked.
    """
    dead = _curves([("constant", 0, "a", 0.0), ("dead", 0, "a", 0.0)])
    out = S36B.collapse(dead, reference_span=1.0).set_index("method")
    assert out.loc["dead", "collapsed"], (
        "a curve with no range at all must be flagged; if this passes trivially "
        "the criterion is not measuring anything"
    )


def test_the_collapse_denominator_is_the_data_and_not_the_floor():
    """Same curves, different reference: the verdict must follow the reference."""
    curves = _curves([("constant", 0, "a", 0.0), ("m", 0, "a", 0.5)])
    assert not S36B.collapse(curves, reference_span=1.0).set_index("method").loc[
        "m", "collapsed"
    ]
    assert S36B.collapse(curves, reference_span=20.0).set_index("method").loc[
        "m", "collapsed"
    ], "0.5 against a data range of 20 is 2.5%, which is flat"


def test_a_change_inside_the_seed_scatter_is_not_a_change():
    curve = pd.DataFrame(
        [
            {"method": "m", "k": 0, "gd_residual_norm_mean": 0.150,
             "gd_residual_norm_std": 0.040, "inside_ceiling_mean": 0.6,
             "inside_ceiling_std": 0.05},
            {"method": "m", "k": 5, "gd_residual_norm_mean": 0.140,
             "gd_residual_norm_std": 0.040, "inside_ceiling_mean": 0.9,
             "inside_ceiling_std": 0.05},
        ]
    )
    for m in S36B.METRICS:
        for suffix in ("_mean", "_std"):
            col = f"{m}{suffix}"
            if col not in curve:
                curve[col] = 0.0
    row = S36B.response(curve).iloc[0]
    assert row["gd_residual_norm_delta"] == pytest.approx(-0.010)
    assert not row["gd_residual_norm_clears_seed_scatter"], "0.010 against a 0.040 std"
    assert row["inside_ceiling_clears_seed_scatter"], "0.30 against a 0.05 std"


def test_every_source_this_report_reads_is_one_the_prediction_step_writes():
    """The report's sources and the prediction job must not drift apart.

    Checked by running the job's own cell list rather than by matching its
    text: the list is built in shell, and a pattern that merely looks right
    would keep passing after the layout moved.
    """
    import subprocess

    body = (REPO / "scripts" / "predict.sbatch").read_text()
    setup = body[body.index("DATASETS=("):body.index("check_array_size")]
    out = subprocess.run(
        ["bash", "-c", setup + '\nprintf "%s\\n" "${CELLS[@]}"'],
        capture_output=True, text=True, check=True)
    written = {line.split("|")[1] for line in out.stdout.splitlines() if line}

    for pass_name, (kind, key) in S36B.SOURCES.items():
        name = (f"{S36B.DATASET}_{key}_n{S36B.N_CONTEXT}" if kind == "grid"
                else key)
        assert name in written, \
            f"{pass_name} reads {name}, which the prediction job does not write"


def test_min_rows_exceeds_every_rung_in_the_configs():
    """A floor at or below k admits systems that cannot supply the shots."""
    import yaml

    for name in (f"{S36B.DATASET}_spread", f"variant_{S36B.DATASET}"):
        cfg = yaml.safe_load((REPO / "configs" / "eval" / f"{name}.yaml").read_text())
        if cfg.get("cross_system_context") is None:
            # Inherits it from its base; the base is checked in its own turn.
            continue
        min_rows = cfg["cross_system_context"]["min_rows"]
        assert min_rows > max(S36B.KS), f"{name}: min_rows {min_rows} <= k {max(S36B.KS)}"
        assert cfg["dense_grid"]["n_curve_systems"] >= cfg["max_systems_consistency"], (
            f"{name}: curves kept for fewer systems than are scored, which is "
            "what left the bubble point read off 8"
        )
