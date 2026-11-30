"""Tests for the worked-example figures.

The demonstration **re-solves** the curves rather than reading designs back
from the scored table, so nothing structural stops it drifting away from the
result it is supposed to illustrate. One guard catches that
(:func:`check_against_table`) and these tests exercise it in both directions,
because a check that cannot fail is not a check.

The curve-solving itself is covered in `test_process.py`; what is tested here
is the bookkeeping around it, which is where the two near-misses in this
script were: component names that are not unique keys, and an agreement check
keyed on the wrong column.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _demo_module():
    path = REPO_ROOT / "archive" / "process_v1" / "experiments" / "report_process_demo.py"
    spec = importlib.util.spec_from_file_location("report_process_demo", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["report_process_demo"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def demo():
    return _demo_module()


def _drawn(r_min: float = 1.25) -> pd.DataFrame:
    return pd.DataFrame([
        {"system_id": "sys::a|b", "panel": "c", "method": "tabpfn", "k": 1,
         "r_min": r_min},
        {"system_id": "sys::a|b", "panel": "c", "method": "reference", "k": 0,
         "r_min": 9.9},
        {"system_id": "sys::a|b", "panel": "d", "method": "tabpfn", "k": 1,
         "abs_rel_r_min": 0.04},
    ])


def _scored(r_min: float = 1.25) -> pd.DataFrame:
    return pd.DataFrame([
        {"system_id": "sys::a|b", "method": "tabpfn", "k": 1,
         "placement": "spread", "seed": 0, "draw": 0, "path": "tfm_direct",
         "r_min": r_min},
        # A second system whose name collides on nothing but would be picked up
        # by a check keyed on the method alone.
        {"system_id": "sys::c|d", "method": "tabpfn", "k": 1,
         "placement": "spread", "seed": 0, "draw": 0, "path": "tfm_direct",
         "r_min": 99.0},
        # The refit path shares every other key and must not be matched.
        {"system_id": "sys::a|b", "method": "tabpfn", "k": 1,
         "placement": "spread", "seed": 0, "draw": 0, "path": "tfm_refit",
         "r_min": 7.0},
    ])


def test_agreement_passes_when_the_figure_matches_the_table(demo, capsys):
    demo.check_against_table(_drawn(), _scored(), placement="spread", seed=0,
                             draw=0)
    assert "worst |difference| 0.0e+00" in capsys.readouterr().out


def test_agreement_fails_when_the_figure_drifts(demo):
    with pytest.raises(SystemExit, match="not the same computation"):
        demo.check_against_table(_drawn(r_min=1.26), _scored(), placement="spread",
                                 seed=0, draw=0)


def test_agreement_fails_when_the_table_has_no_such_design(demo):
    with pytest.raises(SystemExit, match="no such row"):
        demo.check_against_table(_drawn(), _scored(), placement="onesided_low",
                                 seed=0, draw=0)


def test_only_the_construction_panel_is_checked(demo):
    """Panel (d) carries aggregates, not designs, and has no ``r_min`` column."""
    drawn = _drawn()
    drawn.loc[drawn["panel"].eq("d"), "r_min"] = float("nan")
    demo.check_against_table(drawn, _scored(), placement="spread", seed=0, draw=0)


def test_the_reference_curve_is_not_looked_for_in_the_method_table(demo):
    """``reference`` is the measured answer; the scorer has no row for it."""
    assert not (_scored()["method"] == "reference").any()
    demo.check_against_table(_drawn(), _scored(), placement="spread", seed=0,
                             draw=0)


def test_demo_systems_are_named_not_ranked(demo):
    """Both worked examples are fixed in the source, so neither is cherry-picked."""
    assert demo.DEMO_SYSTEMS == (
        ("styrene", "ethylbenzene"),
        ("methyl acetate", "methanol"),
    )


def test_every_drawn_curve_has_a_colour_and_a_label(demo):
    for method, k, colour, style, width in demo.CURVES:
        assert colour.startswith("#") and width > 0 and style
        assert demo.label_for(method, k)
    assert demo.label_for("reference", 0) == "reference (measured)"
    # The display name, not the key: panel (d) and the aggregate figures draw
    # the same methods, and a reader moving between them should meet one name.
    assert demo.label_for("tabpfn", 2) == "TabPFN k=2"


def test_shot_compositions_reads_the_matching_draw_only(demo):
    log = pd.DataFrame([
        {"k": 1, "placement": "spread", "seed": 0, "draw": 0, "shot_x1": "0.5"},
        {"k": 1, "placement": "spread", "seed": 0, "draw": 1, "shot_x1": "0.2,0.8"},
        {"k": 0, "placement": "spread", "seed": 0, "draw": 0, "shot_x1": float("nan")},
    ])
    assert demo.shot_compositions(log, k=1, placement="spread", seed=0,
                                  draw=0) == [0.5]
    assert demo.shot_compositions(log, k=1, placement="spread", seed=0,
                                  draw=1) == [0.2, 0.8]
    assert demo.shot_compositions(log, k=0, placement="spread", seed=0,
                                  draw=0) == []
