"""The D2/D3 temperature demonstrations, checked against their own sidecars.

These panels are the only curve figures outside D1, and two of the claims
printed on them were wrong in draft: the rings marked three points for a
k = 2 run (replicate rows at the shot's temperature), and the shots sat
within 6 K of one another on a 115 K curve (the pool was one isotherm). Both
are asserted here rather than left to the eye.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from thermotfm.config import REPO_ROOT

TABLE_DIR = REPO_ROOT / "reports" / "tables" / "demo"
#: Discovered, not listed: D3's composition figure lands later than its
#: temperature one, and a hardcoded list would quietly stop covering it.
STEMS = tuple(sorted(
    f.name[: -len("_systems.csv")]
    for f in TABLE_DIR.glob("demo_*_spread_*_systems.csv"))) or ("<none>",)


@pytest.fixture(scope="module", params=STEMS)
def sidecar(request):
    path = TABLE_DIR / f"{request.param}_systems.csv"
    if not path.exists():
        pytest.skip("run experiments/report_shot_placement.py first")
    return request.param, pd.read_csv(path)


def test_a_ring_is_drawn_for_every_shot_and_only_for_shots(sidecar):
    _stem, df = sidecar
    for k, g in df.groupby("k"):
        assert (g["n_shots_marked"] == k).all(), \
            f"k={k} marked {sorted(g['n_shots_marked'].unique())} points"


def test_the_shots_span_the_rows_the_panel_draws(sidecar):
    """The regression that made k = 2 behave as k = 1 on the temperature axis.

    With the spread rule and k = 2 the shots are the two ends of whatever the
    panel draws -- the system's temperature range on one axis, the isotherm's
    composition range on the other. Anything narrower means the shot pool and
    the drawn rows have come apart, which is exactly the defect this asserts
    against.
    """
    _stem, df = sidecar
    shots = df[df["k"] > 0]
    assert len(shots)
    assert np.allclose(shots["shot_span"], shots["drawn_span"])
    assert (shots["drawn_span"] > 0).all()


def test_unifac_is_present_on_d2_and_absent_on_d3(sidecar):
    """D3's empty reference is the result the figure exists to show.

    UNIFAC declines every ionic-liquid system, so a panel with no dashed
    curve must be distinguishable from a panel where the method was simply
    not run -- the config keeps UNIFAC in the method list for that reason.
    """
    stem, df = sidecar
    expected = stem.startswith("demo_d2")  # D3 is all ionic liquids
    assert bool(df["unifac_available"].all()) is expected
    assert bool(df["unifac_available"].any()) is expected


def test_the_panels_are_ranked_not_picked(sidecar):
    """Three bands, ranked on measured non-ideality, one system each."""
    _stem, df = sidecar
    assert set(df["band"]) == {"near-ideal", "moderate", "strongly non-ideal"}
    order = (df[df["k"] == df["k"].max()]
             .drop_duplicates("band")
             .set_index("band")["max_abs_ln_gamma"])
    assert order["near-ideal"] <= order["moderate"] <= order["strongly non-ideal"]
    # The disclosure the caption prints must be inside its own pool.
    ranks = df.dropna(subset=["fit_rank_in_pool"])
    assert (ranks["fit_rank_in_pool"] >= 1).all()
    assert (ranks["fit_rank_in_pool"] <= ranks["fit_pool_size"]).all()


def test_every_drawn_value_is_in_the_sidecar(sidecar):
    stem, labels = sidecar
    plotted = pd.read_csv(TABLE_DIR / f"{stem}_curves.csv")
    assert set(plotted["system_id"]) == set(labels["system_id"])
    assert "measured" in set(plotted["method"])
    assert "tabicl" in set(plotted["method"])
    # One curve, never two: no ln_gamma2 exists on either split.
    assert set(plotted["series"]) == {"ln_gamma1"}
    # The axis in the filename is the axis that was drawn.
    axis = {"temperature": "T", "composition": "x"}[stem.rsplit("_", 1)[-1]]
    assert set(plotted["axis"]) == {axis}
    assert set(labels["axis"]) == {axis}


def test_the_response_table_backs_the_caption_it_is_quoted_in(sidecar):
    """The two questions the caption separates must both be measured.

    "The curve reaches the points it is given" and "the rest of the curve
    follows" are different claims with different answers on D3's composition
    axis, and the figure quotes both from this table rather than leaving
    three panels to be judged by eye.
    """
    stem, _labels = sidecar
    path = TABLE_DIR / f"{stem}_response.csv"
    assert path.exists(), f"{stem} has no response sidecar"
    resp = pd.read_csv(path)
    tabicl = resp[resp["method"] == "tabicl"].set_index("k")
    assert {0, 2} <= set(tabicl.index)
    # Putting the system's own points in the context must help at those
    # points, on every demonstration -- otherwise the conditioning is not
    # reaching the model and the figure means nothing.
    assert (tabicl.loc[2, "mae_at_shot_conditions"]
            < tabicl.loc[0, "mae_at_shot_conditions"])
    # And the baseline that cannot read a context must not move.
    const = resp[resp["method"] == "constant"].set_index("k")
    if len(const):
        assert np.isclose(const.loc[2, "mae_on_drawn_rows"],
                          const.loc[0, "mae_on_drawn_rows"], rtol=0.02)


def test_the_caption_window_claim_matches_the_drawn_rows(sidecar):
    """`drawn_span` is a width; the caption once printed it as an extent."""
    stem, labels = sidecar
    plotted = pd.read_csv(TABLE_DIR / f"{stem}_curves.csv")
    col = "T_K" if stem.endswith("temperature") else "x1"
    m = plotted[plotted["method"] == "measured"]
    for sid, g in m.groupby("system_id"):
        want = labels[labels["system_id"] == sid]["drawn_span"].iloc[0]
        assert np.isclose(float(g[col].max() - g[col].min()), want)


# --- the numbers quoted in docs/log/2026-11-15-d2-d3-curve-demos.md --------
#
# This project's rule is that a number in a log exists in a committed file
# first, because three separate errors came from breaking it. These are the
# headline figures of that log, asserted against the files they were read
# from, so the log cannot drift away from its own evidence.

def _summary() -> pd.DataFrame:
    path = TABLE_DIR / "demo_response_summary.csv"
    if not path.exists():
        pytest.skip("run experiments/report_shot_placement.py first")
    return pd.read_csv(path)


@pytest.mark.parametrize(
    "figure,axis,n,at_shots,on_curve,ratios",
    [("D3 spread", "T", 17, (0.3378, 0.0386), (0.2878, 0.0657), (8.74, 4.38)),
     ("D2 spread", "T", 14, (0.1274, 0.0259), (0.1552, 0.0936), (4.91, 1.66)),
     ("D3 spread", "x", 11, (0.1952, 0.0585), (0.2044, 0.1349), (3.34, 1.51))])
def test_the_logs_headline_table(figure, axis, n, at_shots, on_curve, ratios):
    sm = _summary()
    r = sm[(sm["figure"] == figure) & (sm["axis"] == axis)
           & (sm["method"] == "tabicl")].iloc[0]
    assert int(r["n_systems"]) == n
    assert np.isclose(
        [r["mae_at_shot_conditions_k0"], r["mae_at_shot_conditions_k2"],
         r["mae_on_drawn_rows_k0"], r["mae_on_drawn_rows_k2"]],
        [*at_shots, *on_curve], atol=5e-5).all()
    assert (round(r["ratio_at_shot_conditions"], 2),
            round(r["ratio_on_drawn_rows"], 2)) == ratios


def test_the_conditioning_reaches_every_learned_method():
    """The log's reason for calling the D3 composition result a finding.

    Scoped to the spread demonstrations, which is what the log quotes; the
    one-sided twins are a different question and get their own numbers.
    """
    sm = _summary()
    sm = sm[sm["figure"].str.endswith("spread")]
    learned = sm[~sm["method"].isin(["constant", "unifac"])]
    assert (learned["ratio_at_shot_conditions"] > 1).all()
    frozen = sm[sm["method"].isin(["tabpfn", "tabicl", "causilo", "tabdpt"])]
    assert round(frozen["ratio_at_shot_conditions"].min(), 1) == 3.3
    assert round(frozen["ratio_at_shot_conditions"].max(), 1) == 29.7
    # A method that cannot read a context must not move.
    assert (sm[sm["method"] == "constant"]["ratio_at_shot_conditions"]
            .round(3) == 1.002).all()
    assert (sm[sm["method"] == "unifac"]["ratio_on_drawn_rows"] == 1.0).all()


def test_fb_three_is_the_only_method_that_moves_the_wrong_way():
    """The thermodynamic-prior toy TFM degrades with measurements on D3 x."""
    sm = _summary()
    sm = sm[sm["figure"].str.endswith("spread")]
    worse = sm[sm["ratio_on_drawn_rows"] < 1.0]
    assert len(worse) == 1
    assert worse["method"].iloc[0] == "fb_three"
    assert worse["axis"].iloc[0] == "x"
    assert np.isclose([worse["mae_on_drawn_rows_k0"].iloc[0],
                       worse["mae_on_drawn_rows_k2"].iloc[0]],
                      [0.3779, 0.4591], atol=5e-5).all()


def test_the_shot_pool_defect_stays_measurable():
    """The runs that exhibited it were discarded; the measurement is not."""
    path = TABLE_DIR / "demo_shot_pool_defect.csv"
    if not path.exists():
        pytest.skip("run experiments/report_shot_placement.py first")
    d = pd.read_csv(path)
    bad = d["shot_T_span_K_isotherm_pool"]
    assert len(d) == 36
    assert (round(bad.min(), 1), round(bad.max(), 1)) == (0.0, 10.0)
    assert (round(d["curve_T_span_K"].min()),
            round(d["curve_T_span_K"].max())) == (70, 257)
    assert int((bad == 0).sum()) == 29
    # And the fix: the shots are the ends of the curve, every system.
    assert np.allclose(d["shot_T_span_K_fixed"], d["curve_T_span_K"])


# --- the one-sided half table, §6 of the same log -------------------------

def _halves() -> pd.DataFrame:
    path = TABLE_DIR / "demo_half_contrast.csv"
    if not path.exists():
        pytest.skip("run experiments/report_shot_placement.py first")
    return pd.read_csv(path)


def _half(h, figure, axis, shots, k, side):
    r = h[(h["figure"] == figure) & (h["axis"] == axis)
          & (h["shots"] == shots) & (h["k"] == k)].iloc[0]
    return float(r[f"mae_{side}_half"])


@pytest.mark.parametrize(
    "figure,axis,n,zero,spread,onesided",
    [("D2", "T", 14, (0.1673, 0.1344), (0.1100, 0.0585), (0.0435, 0.2201)),
     ("D3", "T", 14, (0.2933, 0.2173), (0.0645, 0.0537), (0.0578, 0.2002)),
     ("D3", "x", 11, (0.1488, 0.2465), (0.1665, 0.0560), (0.0570, 0.1185))])
def test_the_logs_one_sided_table(figure, axis, n, zero, spread, onesided):
    h = _halves()
    assert int(h[(h["figure"] == figure)
                 & (h["axis"] == axis)]["n_systems"].iloc[0]) == n
    for shots, k, want in (("spread", 0, zero), ("spread", 2, spread),
                           ("onesided", 2, onesided)):
        assert np.isclose(
            [_half(h, figure, axis, shots, k, "shown"),
             _half(h, figure, axis, shots, k, "unseen")], want, atol=5e-5).all()


def test_the_two_rules_share_their_k0_rung_exactly():
    """With no shots the window changes nothing, which is why only three
    one-sided cells were run rather than six."""
    h = _halves()
    for (_fig, _ax), g in h[h["k"] == 0].groupby(["figure", "axis"]):
        sp = g[g["shots"] == "spread"].iloc[0]
        on = g[g["shots"] == "onesided"].iloc[0]
        assert np.allclose([sp["mae_shown_half"], sp["mae_unseen_half"]],
                           [on["mae_shown_half"], on["mae_unseen_half"]])


def test_one_sided_shots_do_not_carry_into_the_half_they_came_from_away():
    """The finding §6 rests on, stated as the comparison it is.

    Scored over every drawn row together the aggregate reverses this on D3's
    composition axis, because that split's measurements concentrate in the
    half the shots came from. The halves are separated for that reason.
    """
    h = _halves()
    for figure, axis in (("D2", "T"), ("D3", "T"), ("D3", "x")):
        shown0 = _half(h, figure, axis, "spread", 0, "shown")
        # The half the shots came from always improves.
        assert _half(h, figure, axis, "onesided", 2, "shown") < shown0
        # The half they did not is always worse than with spread shots.
        assert (_half(h, figure, axis, "onesided", 2, "unseen")
                > _half(h, figure, axis, "spread", 2, "unseen"))
    # On D2 it is worse than having no measurement at all.
    assert (_half(h, "D2", "T", "onesided", 2, "unseen")
            > _half(h, "D2", "T", "spread", 0, "unseen"))
    # And the aggregate that would have said otherwise.
    sm = _summary()
    one = sm[(sm["figure"] == "D3 onesided") & (sm["axis"] == "x")
             & (sm["method"] == "tabicl")].iloc[0]
    spr = sm[(sm["figure"] == "D3 spread") & (sm["axis"] == "x")
             & (sm["method"] == "tabicl")].iloc[0]
    assert round(one["ratio_on_drawn_rows"], 2) == 2.62
    assert round(spr["ratio_on_drawn_rows"], 2) == 1.51
