"""Tests for the two reductions the viability report rests on.

What can go wrong here is the *statistic*, not the arithmetic, so the fixtures
are built so that a wrong reduction gives a visibly different answer rather
than a slightly different one. Three failure modes are guarded by name:

* **a pooled median dressed as a per-system one** -- the substitution
  CLAUDE.md records three of this project's errors from;
* **a band taken across mixtures and called shot luck** -- the two answer
  different questions and must not be averaged together;
* **a purity or duty read off a column that produced no distillate**, which
  reports ``x_D = 1.000`` on a stream of no flow and would score a total
  failure as a success.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from thermotfm.process import aggregate, mesh, spec

KEYS = ["method"]


def _frame(rows: list[dict]) -> pd.DataFrame:
    """Rows already expanded, with the columns the reductions need."""
    frame = pd.DataFrame(rows)
    if "draw_requested" not in frame:
        frame["draw_requested"] = frame.get("draw", 0)
    return frame


# --- expand_draws ---------------------------------------------------------- #


def test_expand_draws_restores_the_weight_deduplication_removed() -> None:
    frame = pd.DataFrame({
        "system_id": ["a", "a"],
        "draws_represented": ["0,1,2", "3"],
        "value": [1.0, 9.0],
    })
    out = aggregate.expand_draws(frame)
    assert len(out) == 4
    assert sorted(out["draw_requested"]) == [0, 1, 2, 3]
    # The stored rows would give a median of 5.0; the requested draws give 1.0,
    # because three of the four landed on the same measurements.
    assert out["value"].median() == pytest.approx(1.0)


def test_expand_draws_refuses_a_table_without_the_weights() -> None:
    with pytest.raises(KeyError, match="draws_represented"):
        aggregate.expand_draws(pd.DataFrame({"system_id": ["a"], "value": [1.0]}))


# --- the order of the two reductions --------------------------------------- #


def test_central_is_a_median_over_systems_not_over_rows() -> None:
    """Nine designs of an easy system must not outvote one of a hard one.

    This is the exact shape of the error the `_per_system` docstring in the
    archived report records: 0.01 nine times and 0.91 once pools to 0.01,
    while the median over the two systems is 0.46.
    """
    rows = [{"method": "m", "system_id": "easy", "draw": d, "seed": 0,
             "value": 0.01} for d in range(9)]
    rows.append({"method": "m", "system_id": "hard", "draw": 0, "seed": 0,
                 "value": 0.91})
    out = aggregate.central(_frame(rows), KEYS, "value")
    assert out.loc[0, "value"] == pytest.approx(0.46)
    assert out.loc[0, "n_systems"] == 2


# --- the shot-luck band ---------------------------------------------------- #


def test_shot_band_measures_spread_inside_a_system_not_between_systems() -> None:
    """Two systems far apart, each perfectly repeatable, is a band of zero.

    A band taken over the pooled rows would read 1.0 here and call a diverse
    set of mixtures a risky method.
    """
    rows = [
        {"method": "m", "system_id": s, "seed": seed, "draw": draw, "value": v}
        for s, v in (("low", 0.0), ("high", 1.0))
        for seed in (0, 1) for draw in (0, 1)
    ]
    out = aggregate.shot_band(_frame(rows), KEYS, "value")
    assert out.loc[0, "value_shot_band"] == pytest.approx(0.0)
    assert out.loc[0, "n_systems_band"] == 2


def test_shot_band_is_the_median_of_the_within_system_widths() -> None:
    """One volatile system and one steady one give the median of the two widths."""
    rows = []
    for draw, v in enumerate((0.0, 0.0, 1.0, 1.0)):
        rows.append({"method": "m", "system_id": "volatile", "seed": 0,
                     "draw": draw, "value": v})
        rows.append({"method": "m", "system_id": "steady", "seed": 0,
                     "draw": draw, "value": 0.5})
    out = aggregate.shot_band(_frame(rows), KEYS, "value")
    volatile_width = np.quantile([0.0, 0.0, 1.0, 1.0], aggregate.HIGH) \
        - np.quantile([0.0, 0.0, 1.0, 1.0], aggregate.LOW)
    assert out.loc[0, "value_shot_band"] == pytest.approx(volatile_width / 2.0)


def test_a_method_that_reads_no_measurement_has_a_band_of_exactly_zero() -> None:
    """UNIFAC's answer does not depend on which points were taken, and must read so."""
    rows = [{"method": "unifac", "system_id": s, "seed": seed, "draw": draw,
             "value": 0.09}
            for s in ("a", "b") for seed in (0, 1, 2) for draw in range(5)]
    out = aggregate.shot_band(_frame(rows), KEYS, "value")
    assert out.loc[0, "value_shot_band"] == 0.0


def test_balanced_drops_a_system_missing_from_some_replicates() -> None:
    """A system present in one of four replicates has no band, only a count."""
    rows = [{"method": "m", "system_id": "full", "seed": seed, "draw": draw,
             "value": 0.1}
            for seed in (0, 1) for draw in (0, 1)]
    rows.append({"method": "m", "system_id": "partial", "seed": 0, "draw": 0,
                 "value": 0.9})
    kept = aggregate.balanced(_frame(rows), KEYS)
    assert set(kept["system_id"]) == {"full"}
    # The central value keeps both; only the band is restricted.
    assert aggregate.central(_frame(rows), KEYS, "value").loc[0, "n_systems"] == 2


# --- the absolute standard ------------------------------------------------- #


def test_pass_rate_uses_a_per_system_tolerance_when_given_a_column() -> None:
    """The reference's own spread differs by orders of magnitude across the set."""
    rows = _frame([
        {"method": "m", "system_id": "tight", "seed": 0, "draw": 0,
         "value": 0.05, "tol": 0.01},
        {"method": "m", "system_id": "loose", "seed": 0, "draw": 0,
         "value": 0.05, "tol": 0.10},
    ])
    out = aggregate.pass_rate(rows, KEYS, "value", "tol", name="pass")
    assert out.loc[0, "pass"] == pytest.approx(0.5)
    assert out.loc[0, "pass_n"] == 2


def test_pass_rate_is_two_sided() -> None:
    """Overshooting the reference by more than its resolution is not a pass."""
    rows = _frame([
        {"method": "m", "system_id": "a", "seed": 0, "draw": 0, "value": -0.5},
        {"method": "m", "system_id": "b", "seed": 0, "draw": 0, "value": 0.0},
    ])
    out = aggregate.pass_rate(rows, KEYS, "value", 0.1, name="pass")
    assert out.loc[0, "pass"] == pytest.approx(0.5)


# --- duty is reflux in other units ----------------------------------------- #


def test_duty_ratio_is_one_when_the_design_matches_the_reference() -> None:
    r = pd.Series([0.5, 3.7, 9.0])
    ratio = aggregate.duty_ratio_from_reflux(r, r, spec.REFLUX_FACTOR)
    assert ratio.to_numpy() == pytest.approx(np.ones(3))


def test_duty_compresses_the_reflux_error() -> None:
    """The point of carrying both: a large relative reflux error is a smaller
    relative duty error, because the ``+1`` in ``(R + 1) D`` does not scale."""
    ratio = aggregate.duty_ratio_from_reflux(
        pd.Series([2.0]), pd.Series([1.0]), spec.REFLUX_FACTOR)
    assert float(ratio.iloc[0]) - 1.0 < 1.0  # reflux doubled, duty did not


def test_resolution_scales_the_bootstrap_spread_into_both_units() -> None:
    designs = pd.DataFrame({
        "system_id": ["a", "a", "b"],
        "ref_r_min": [1.0, 1.0, 4.0],
        "boot_r_min_sd": [0.02, 0.02, 0.02],
    })
    out = aggregate.resolution(designs, spec.REFLUX_FACTOR, 0.0105).set_index(
        "system_id")
    assert len(out) == 2
    # The same absolute spread is a looser relative band on the larger R_min.
    assert out.loc["a", "rel_r_min_resolution"] == pytest.approx(0.02)
    assert out.loc["b", "rel_r_min_resolution"] == pytest.approx(0.005)
    # And a tighter duty band, because the reference duty is larger.
    assert out.loc["a", "duty_resolution"] > out.loc["b", "duty_resolution"]
    assert out.loc["a", "purity_resolution"] == pytest.approx(0.0105)


# --- the column that produced no distillate -------------------------------- #


def _result(split: float, x_distillate: float) -> mesh.MeshResult:
    return mesh.MeshResult(
        converged=True,
        separated=bool(abs(x_distillate - 0.5) > mesh.SEPARATION_TOL),
        x_distillate=x_distillate, x_bottoms=0.02,
        distillate_split=split, recovery=0.99,
        n_stages=10, feed_stage=5, reason=None,
        reboiler_duty=30.0, condenser_duty=-28.0,
    )


@pytest.mark.parametrize("split", [0.0, 1e-9, 1.0 - 1e-9, 1.0])
def test_a_collapsed_split_is_not_two_products(split: float) -> None:
    """A pure composition on a stream of no flow must not read as a success.

    ``separated`` passes these -- ``x_D = 1.0`` does differ from the feed --
    which is why the flag is separate rather than a tightening of that one.
    """
    out = mesh.shortfall(_result(split, 1.0), spec.separation_spec(light_key=1, x_azeotrope_comp1=None))
    assert out["mesh_separated"] is True
    assert out["mesh_products"] is False


def test_a_normal_split_has_two_products() -> None:
    out = mesh.shortfall(_result(0.52, 0.95), spec.separation_spec(light_key=1, x_azeotrope_comp1=None))
    assert out["mesh_products"] is True


def test_a_column_that_did_not_converge_has_no_products() -> None:
    failed = mesh.MeshResult(
        converged=False, separated=False, x_distillate=np.nan,
        x_bottoms=np.nan, distillate_split=np.nan, recovery=np.nan,
        n_stages=10, feed_stage=5, reason="boom",
        reboiler_duty=np.nan, condenser_duty=np.nan,
    )
    out = mesh.shortfall(failed, spec.separation_spec(light_key=1, x_azeotrope_comp1=None))
    assert out["mesh_products"] is False


def test_shot_band_endpoints_bracket_the_central_value() -> None:
    """The bar can never fail to contain the point it is drawn on.

    Within a system p10 <= median <= p90, and a median over systems keeps
    that ordering, so the figure's whiskers are guaranteed to straddle the
    marker. The previous version drew centre +/- half a width, where the two
    came from different reductions and the guarantee did not hold.
    """
    rng = np.random.default_rng(0)
    rows = [
        {"method": "m", "system_id": s, "seed": seed, "draw": draw,
         "value": float(abs(rng.lognormal(mean, 0.8)))}
        for s, mean in (("a", -2.0), ("b", 0.0), ("c", 1.5))
        for seed in (0, 1, 2) for draw in range(5)
    ]
    frame = _frame(rows)
    band = aggregate.shot_band(frame, KEYS, "value")
    centre = aggregate.central(frame, KEYS, "value").loc[0, "value"]
    assert band.loc[0, "value_shot_low"] <= centre <= band.loc[0, "value_shot_high"]
    assert band.loc[0, "value_shot_band"] == pytest.approx(
        band.loc[0, "value_shot_high"] - band.loc[0, "value_shot_low"],
        rel=0.5)  # the width is a median of widths, not a width of medians


def test_shot_band_endpoints_collapse_when_nothing_moves() -> None:
    rows = [{"method": "unifac", "system_id": s, "seed": seed, "draw": draw,
             "value": 0.09}
            for s in ("a", "b") for seed in (0, 1) for draw in range(4)]
    band = aggregate.shot_band(_frame(rows), KEYS, "value")
    assert band.loc[0, "value_shot_low"] == pytest.approx(0.09)
    assert band.loc[0, "value_shot_high"] == pytest.approx(0.09)
    assert band.loc[0, "value_shot_band"] == 0.0


# --- the band the shot band cannot see ------------------------------------- #


def test_system_band_is_nonzero_for_a_method_that_reads_no_measurement() -> None:
    """The case that forced this function to exist.

    UNIFAC gives the same answer whichever k points were taken, so its shot
    band is zero -- but its error still differs by a factor of thirty across
    mixtures, and the plotted point is a median *over* mixtures. A figure
    with only the shot band put a zero-length bar on it.
    """
    rows = [{"method": "unifac", "system_id": s, "seed": seed, "draw": draw,
             "value": v}
            for s, v in (("easy", 0.006), ("mid", 0.042), ("hard", 0.191))
            for seed in (0, 1) for draw in range(5)]
    frame = _frame(rows)
    assert aggregate.shot_band(frame, KEYS, "value").loc[0, "value_shot_band"] == 0.0
    band = aggregate.system_band(frame, KEYS, "value")
    assert band.loc[0, "value_system_band"] > 0.0
    assert band.loc[0, "value_system_low"] <= 0.042 <= band.loc[0, "value_system_high"]


def test_system_band_reduces_within_a_system_first() -> None:
    """Nine designs of one mixture must not widen the between-mixture spread."""
    rows = [{"method": "m", "system_id": "noisy", "seed": 0, "draw": d,
             "value": v} for d, v in enumerate([0.0, 0.1, 0.2, 0.3, 1.0])]
    rows += [{"method": "m", "system_id": "quiet", "seed": 0, "draw": 0,
              "value": 0.2}]
    band = aggregate.system_band(_frame(rows), KEYS, "value")
    # Both mixtures reduce to 0.2, so there is no between-mixture spread at
    # all, however much the noisy one varied internally.
    assert band.loc[0, "value_system_band"] == pytest.approx(0.0)


def test_pairing_by_system_shrinks_the_spread_that_pooling_shows() -> None:
    """Why the between-mixture band is not a comparison yardstick.

    Two methods that differ by a constant amount on every mixture have a
    large and nearly equal spread *across* mixtures, and no difference at
    all once paired. Comparing their unpaired bands would call them
    indistinguishable; the paired difference is exact.
    """
    hardness = {"easy": 0.01, "mid": 0.10, "hard": 0.50}
    rows = [
        {"method": m, "system_id": s, "seed": 0, "draw": 0,
         "value": h + (0.02 if m == "b" else 0.0)}
        for s, h in hardness.items() for m in ("a", "b")
    ]
    frame = _frame(rows)
    bands = aggregate.system_band(frame, KEYS, "value").set_index("method")
    assert bands.loc["a", "value_system_band"] > 0.3
    assert bands.loc["b", "value_system_band"] > 0.3

    wide = (aggregate.per_system(frame, KEYS, {"v": "value"})
            .pivot(index="system_id", columns="method", values="v"))
    paired = (wide["b"] - wide["a"]).abs()
    assert paired.max() == pytest.approx(0.02)


# --- a standard that does not exist ---------------------------------------- #


def test_a_reference_column_that_separated_nothing_has_no_purity_floor() -> None:
    """`1-hexene + hexane`, as a unit test.

    Its reference design returns the feed composition, 0.500 against a 0.95
    spec, so `shortfall` for the reference is 0.4500. Subtracting that from
    a method that did reach the spec turns a success into a 0.45 "excess
    shortfall". The purity and duty metrics are therefore undefined on that
    mixture, while the reflux error -- which comes from the model-free
    design and never touches the simulator -- is fine.
    """
    problem = spec.separation_spec(light_key=1, x_azeotrope_comp1=None)
    nothing = mesh.MeshResult(
        converged=True, separated=False, x_distillate=problem.z_feed,
        x_bottoms=problem.z_feed, distillate_split=0.5, recovery=0.5,
        n_stages=67, feed_stage=30, reason=None,
        reboiler_duty=100.0, condenser_duty=-95.0,
    )
    out = mesh.shortfall(nothing, problem)
    assert out["mesh_separated"] is False
    # It converged and it did produce two streams -- which is exactly why a
    # second flag is needed to catch it.
    assert out["mesh_products"] is True
    assert out["distillate_shortfall"] == pytest.approx(
        problem.x_distillate - problem.z_feed)
