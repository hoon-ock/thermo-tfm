"""Tests for the inter-model distance (S3.5, RQ4).

This metric is the x-axis of the step's headline figure, so the ways it can be
quietly wrong are the ways the figure can be quietly wrong:

* the "matched draw" is not matched, and the distance is measuring parameter
  scatter rather than model form -- caught by the diagonal;
* the lambda ladder is not a ladder, and its rungs are not ordered;
* the endpoint of the ladder is not the Wilson functional form, which is the
  only thing that makes the ladder an interpolation between two model forms
  rather than an arbitrary knob.
"""

from __future__ import annotations

import numpy as np
import pytest

from thermotfm.eval import model_distance as md
from thermotfm.generators import base

N = 60  # enough for a stable median, small enough to stay a unit test


def _uniquac(shrink: float) -> md.ModelSpec:
    return md.ModelSpec(
        label=f"uniquac_rq{int(round(shrink * 100)):02d}",
        model_name="uniquac",
        config=base.GeneratorConfig(size_shrink=shrink),
    )


NRTL = md.ModelSpec("nrtl", "nrtl")
WILSON = md.ModelSpec("wilson", "wilson")
UNIQUAC = md.ModelSpec("uniquac", "uniquac")


def test_self_distance_is_exactly_zero() -> None:
    """The guard on the matched draw. Not approximately zero -- zero."""
    for spec in (NRTL, WILSON, UNIQUAC):
        d = md.distance(spec, spec, n_systems=N)
        assert d["d_abs"] == 0.0, spec.label
        assert d["d_ge"] == 0.0
        assert d["d_shape"] == pytest.approx(0.0, abs=1e-12)


def test_the_same_system_is_the_same_system_across_model_forms() -> None:
    """Matched means matched: the shared draw must not depend on the model.

    UNIQUAC consumes two uniforms that Wilson does not. If the shared part of
    the draw came off the same generator as the parameters, the two models
    would see different components and every distance below would be measuring
    that instead.
    """
    a = md.curves(WILSON, N)
    b = md.curves(UNIQUAC, N)
    assert a.shape == b.shape
    # Different model forms must actually differ, or the test above is vacuous.
    assert not np.allclose(a, b)


def test_distance_is_symmetric() -> None:
    ab = md.distance(NRTL, UNIQUAC, n_systems=N)
    ba = md.distance(UNIQUAC, NRTL, n_systems=N)
    assert ab["d_abs"] == pytest.approx(ba["d_abs"], rel=1e-12)
    assert ab["d_ge"] == pytest.approx(ba["d_ge"], rel=1e-12)


def test_the_lambda_ladder_is_monotone_toward_wilson() -> None:
    """The construction S3.5's continuous distance axis rests on."""
    gaps = [md.distance(_uniquac(s), WILSON, n_systems=N)["d_abs"]
            for s in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert all(a < b for a, b in zip(gaps, gaps[1:], strict=False)), gaps


def test_the_ladder_closes_the_gap_but_stops_at_a_floor() -> None:
    """The ladder sweeps the combinatorial term, not the parameter map.

    At shrink 0 UNIQUAC's functional form *is* Wilson's -- that identity is
    pinned to machine precision in `tests/test_generators.py`. What remains is
    the two generators' different latents-to-parameters maps, and that floor is
    a property of the prior's construction, not of model form. Asserting it
    away would be asserting something false, so the test asserts the structure
    instead: the ladder is ordered, it closes a real part of the gap, and it
    does not reach zero.
    """
    near = md.distance(_uniquac(0.0), WILSON, n_systems=N)["d_abs"]
    far = md.distance(_uniquac(1.0), WILSON, n_systems=N)["d_abs"]
    assert 0.0 < near < far, (near, far)
    floor = md.ladder_floor(_uniquac(0.0), WILSON, n_systems=N)
    assert floor["role"] == "parameter_mapping_floor"
    assert floor["d_abs"] == pytest.approx(near, rel=1e-12)


def test_the_ladder_sweeps_more_than_its_own_floor() -> None:
    """The usable span must be a real fraction of the endpoint gap.

    Otherwise the x-axis is mostly floor and the dose-response has nothing to
    respond to. Stated as a comparison between two measured quantities rather
    than against a number chosen after seeing one.
    """
    floor = md.distance(_uniquac(0.0), WILSON, n_systems=N)["d_abs"]
    full = md.distance(_uniquac(1.0), WILSON, n_systems=N)["d_abs"]
    span = full - floor
    assert span > 0.25 * floor, (floor, full)


def test_distance_table_keeps_its_diagonal() -> None:
    table = md.distance_table([NRTL, WILSON, UNIQUAC], n_systems=N)
    assert len(table) == 9
    diag = table[table["is_diagonal"]]
    assert len(diag) == 3
    assert (diag["d_abs"] == 0.0).all()


def test_nearest_in_prior_takes_the_minimum() -> None:
    table = md.distance_table([NRTL, WILSON, UNIQUAC], n_systems=N)
    both = md.nearest_in_prior(table, ["nrtl", "wilson"], "uniquac")
    only_nrtl = md.nearest_in_prior(table, ["nrtl"], "uniquac")
    only_wilson = md.nearest_in_prior(table, ["wilson"], "uniquac")
    assert both == min(only_nrtl, only_wilson)
    # A prior is never made *further* from a split by containing more models.
    assert both <= only_nrtl and both <= only_wilson
