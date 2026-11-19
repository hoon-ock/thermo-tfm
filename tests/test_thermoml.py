"""ThermoML parser and VLE conversion tests.

These run against the extracted archive when it is present and skip otherwise,
so the suite stays green on a fresh clone. The physics checks are the point:
a parser that returns plausible-looking numbers from the wrong blocks would
pass a schema test and fail these.
"""

from __future__ import annotations

import numpy as np
import pytest

from thermotfm.config import REPO_ROOT
from thermotfm.datasets.thermoml.parse import (
    PHASE_GAS,
    PROP_MOLE_FRACTION,
    join_vle_blocks,
    parse_file,
)
from thermotfm.datasets.thermoml.select import match_system, target_systems
from thermotfm.datasets.thermoml.vle_to_gamma import (
    ConversionStats,
    psat_pa,
    psat_spread,
    vle_to_ln_gamma,
)

ARCHIVE = REPO_ROOT / "data" / "raw"
#: An isobaric ethanol-water set whose blocks must be joined to be usable.
SAMPLE = ARCHIVE / "10.1016" / "j.fluid.2014.07.022.xml"

needs_archive = pytest.mark.skipif(
    not SAMPLE.exists(), reason="ThermoML archive not extracted into data/raw/"
)


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #


def test_target_systems_resolve_to_identifiers() -> None:
    systems = target_systems()
    assert len(systems) == 12
    for s in systems:
        assert s.inchikey1 and s.inchikey2 and s.inchikey1 != s.inchikey2
        assert "-" in s.cas1 and "-" in s.cas2


def test_match_system_is_order_independent() -> None:
    s = next(t for t in target_systems() if t.label == "ethanol-water")
    assert match_system(s.inchikey1, s.inchikey2) is s
    assert match_system(s.inchikey2, s.inchikey1) is s
    assert match_system(s.inchikey1, "NOT-A-KEY") is None
    assert match_system(None, s.inchikey2) is None


# --------------------------------------------------------------------------- #
# Parsing and the sibling join
# --------------------------------------------------------------------------- #


@needs_archive
def test_parse_file_reads_compounds_and_blocks() -> None:
    blocks = parse_file(SAMPLE)
    assert blocks
    head = blocks[0]
    assert head.doi == "10.1016/j.fluid.2014.07.022"
    assert any(c.inchikey for c in head.compounds.values())
    assert head.n_rows > 0


def test_parse_file_returns_empty_on_garbage(tmp_path) -> None:
    """A malformed file must not stop a sweep over 11,923 of them."""
    bad = tmp_path / "bad.xml"
    bad.write_text("<DataReport><unclosed>")
    assert parse_file(bad) == []


@needs_archive
def test_sibling_blocks_are_needed_to_get_all_four_quantities() -> None:
    """Neither block alone has T, P, x and y; joined, they do.

    This is the regression test for the bug that made the first sweep return
    zero usable datasets across all nine target systems.
    """
    blocks = parse_file(SAMPLE)
    per_block_complete = [
        b for b in blocks
        if b.find_property(PROP_MOLE_FRACTION, PHASE_GAS) is not None
        and (b.find_variable("Temperature, K") or b.find_constraint("Temperature, K"))
    ]
    assert not per_block_complete, "sample no longer exercises the sibling join"

    datasets = join_vle_blocks(blocks)
    assert len(datasets) == 1
    d = datasets[0]
    assert len(d) == 7 and d.mode == "isobaric"
    assert all(len(v) == 7 for v in (d.T_K, d.P_Pa, d.x1, d.y1))


@needs_archive
def test_join_does_not_splice_unrelated_series() -> None:
    """A file with several series must not have them merged together."""
    multi = ARCHIVE / "10.1016" / "j.fluid.2012.11.026.xml"
    if not multi.exists():
        pytest.skip("sample not present")
    datasets = join_vle_blocks(parse_file(multi))
    pairs = {(d.component1.name, d.component2.name) for d in datasets}
    assert len(pairs) == len(datasets), "distinct component pairs were merged"
    for d in datasets:
        assert len(d) == len(d.T_K) == len(d.P_Pa) == len(d.x1) == len(d.y1)


# --------------------------------------------------------------------------- #
# Vapour pressure
# --------------------------------------------------------------------------- #


def test_psat_matches_normal_boiling_point() -> None:
    """Psat at the normal boiling point must be ~1 atm."""
    for cas, Tb in [("64-17-5", 351.57), ("7732-18-5", 373.15)]:
        assert psat_pa(cas, np.array([Tb]))[0] == pytest.approx(101325, rel=0.02)


def test_psat_spread_ignores_correlations_outside_their_range() -> None:
    """Honouring T_limits is what keeps this number meaningful.

    Water at 351.5 K sits outside ANTOINE_WEBBOOK's 379-573 K band, where it
    extrapolates to 23 kPa against a true 44 kPa. Including it reports a 48%
    spread; the correlations that are actually valid agree to under 1%.
    """
    T = np.array([345.0, 351.5, 360.0])
    for cas in ("64-17-5", "7732-18-5"):
        assert psat_spread(cas, T) < 0.02


# --------------------------------------------------------------------------- #
# Conversion physics
# --------------------------------------------------------------------------- #


@needs_archive
def test_ethanol_water_reproduces_known_physics() -> None:
    """The end-to-end check: a system whose answer is in every textbook.

    Ethanol-water at 1 atm has a minimum-boiling azeotrope near x = 0.894 and
    positive deviation throughout, and ln gamma must vanish at the pure limit.
    """
    d = join_vle_blocks(parse_file(SAMPLE))[0]
    r = vle_to_ln_gamma(
        np.array(d.T_K), np.array(d.P_Pa), np.array(d.x1), np.array(d.y1),
        "64-17-5", "7732-18-5",
    )
    x, y = r["x1"], r["y1"]
    assert x.size == 7

    azeotrope_x = x[np.argmin(np.abs(y - x))]
    assert azeotrope_x == pytest.approx(0.894, abs=0.03)
    # Water is the dilute component here and shows strong positive deviation.
    assert np.all(r["ln_gamma2"] > 0.5)
    # ln gamma1 -> 0 as ethanol approaches pure.
    assert abs(r["ln_gamma1"][np.argmax(x)]) < 0.02


def test_conversion_filters_and_reports_every_exclusion() -> None:
    stats = ConversionStats()
    T = np.array([350.0, 350.0, 350.0, 350.0, 350.0])
    P = np.array([101325.0, 101325.0, 5.0e5, 101325.0, 101325.0])  # one high-pressure
    x = np.array([0.5, 1e-9, 0.5, 0.5, 0.5])                        # one at pure limit
    y = np.array([0.6, 0.6, 0.6, 1e-9, 0.6])                        # one at pure limit
    r = vle_to_ln_gamma(T, P, x, y, "64-17-5", "7732-18-5", stats)

    assert r["x1"].size == 2
    assert stats.n_input == 5 and stats.n_kept == 2
    assert stats.dropped["pressure_above_200kPa"] == 1
    assert stats.dropped["x1_at_pure_limit"] == 1
    assert stats.dropped["y1_at_pure_limit"] == 1
    assert sum(stats.dropped.values()) == stats.n_input - stats.n_kept


def test_conversion_handles_an_all_rejected_series() -> None:
    stats = ConversionStats()
    r = vle_to_ln_gamma(
        np.array([350.0]), np.array([9.9e5]), np.array([0.5]), np.array([0.6]),
        "64-17-5", "7732-18-5", stats,
    )
    assert r["x1"].size == 0 and stats.n_kept == 0


# --------------------------------------------------------------------------- #
# The frozen toy_real split
# --------------------------------------------------------------------------- #

SPLIT = REPO_ROOT / "data" / "splits" / "toy_real.parquet"
needs_split = pytest.mark.skipif(not SPLIT.exists(), reason="toy_real split not built")


@needs_split
def test_toy_real_conforms_to_the_shared_schema() -> None:
    import pandas as pd

    from thermotfm import schema

    df = schema.validate_table(pd.read_parquet(SPLIT))
    assert df[schema.MODEL_NAME].eq("experiment").all()
    # Unlike the synthetic splits, pressure is real here.
    assert df[schema.P_PA].notna().all() and (df[schema.P_PA] > 0).all()
    # Nothing synthetic was added, so the injected-noise column must stay zero.
    assert df[schema.NOISE_SIGMA].eq(0.0).all()
    assert schema.Y1 in df.columns


@needs_split
def test_toy_real_stores_both_component_orderings() -> None:
    import numpy as np
    import pandas as pd

    from thermotfm import schema

    df = pd.read_parquet(SPLIT)
    base = {s for s in df[schema.SYSTEM_ID].unique() if not s.endswith("_swapped")}
    assert base and {f"{s}_swapped" for s in base} <= set(df[schema.SYSTEM_ID].unique())

    system = sorted(base)[0]
    a = df[df[schema.SYSTEM_ID] == system].reset_index(drop=True)
    b = df[df[schema.SYSTEM_ID] == f"{system}_swapped"].reset_index(drop=True)
    np.testing.assert_allclose(b[schema.X1], 1.0 - a[schema.X1])
    np.testing.assert_allclose(b[schema.LN_GAMMA1], a[schema.LN_GAMMA2])


@needs_split
def test_toy_real_physics_near_ideal_systems_stay_near_ideal() -> None:
    """If the Psat conversion were wrong, these would not be small."""
    import numpy as np
    import pandas as pd

    from thermotfm import schema

    df = pd.read_parquet(SPLIT)
    for system in ("benzene-toluene", "cyclohexane-cyclohexene", "hex-1-ene-hexane"):
        g = df[df[schema.SYSTEM_ID] == system]
        assert len(g), f"{system} missing from the split"
        worst = np.abs(np.concatenate([g[schema.LN_GAMMA1], g[schema.LN_GAMMA2]])).max()
        assert worst < 0.35, f"{system}: max |ln gamma| = {worst:.3f}"


@needs_split
def test_toy_real_physics_pure_component_limit() -> None:
    """ln gamma1 must vanish as x1 approaches 1, for every system."""
    import pandas as pd

    from thermotfm import schema

    df = pd.read_parquet(SPLIT)
    base = [s for s in df[schema.SYSTEM_ID].unique() if not s.endswith("_swapped")]
    for system in base:
        g = df[df[schema.SYSTEM_ID] == system]
        top = g.nlargest(1, schema.X1).iloc[0]
        if top[schema.X1] < 0.93:
            continue
        assert abs(top[schema.LN_GAMMA1]) < 0.12, (
            f"{system}: ln gamma1 = {top[schema.LN_GAMMA1]:+.4f} at x1 = {top[schema.X1]:.3f}"
        )


@needs_split
def test_toy_real_covers_every_non_ideality_family() -> None:
    """The split must span the families, or S1.6 tests only one regime."""
    import numpy as np
    import pandas as pd

    from thermotfm import schema

    df = pd.read_parquet(SPLIT)
    base = [s for s in df[schema.SYSTEM_ID].unique() if not s.endswith("_swapped")]
    ge = {}
    for system in base:
        g = df[df[schema.SYSTEM_ID] == system]
        ge[system] = float(
            np.mean(g[schema.X1] * g[schema.LN_GAMMA1]
                    + (1 - g[schema.X1]) * g[schema.LN_GAMMA2])
        )
    values = np.array(list(ge.values()))
    assert (values < -0.01).sum() >= 3, "no weakly negative systems"
    assert (np.abs(values) <= 0.03).sum() >= 3, "no near-ideal systems"
    assert (values > 0.20).sum() >= 3, "no strongly positive systems"


@needs_split
def test_toy_real_report_regenerates_from_the_saved_split(tmp_path) -> None:
    """S1.5's tables must come from stored results, not from the 189 MB archive."""
    import json

    import pandas as pd

    from thermotfm.archive import toy_real_report as report

    split_dir = REPO_ROOT / "data" / "splits"
    df = pd.read_parquet(split_dir / "toy_real.parquet")
    manifest = json.loads((split_dir / "toy_real.manifest.json").read_text())

    summary = report.summary_table(df, manifest)
    assert len(summary) == 12
    assert summary.n_points.sum() == 1308
    assert {"near-ideal", "weak negative deviation"} <= set(summary.family)

    noise_floor = report.consistency_noise_floor(df)
    assert len(noise_floor) > 0
    assert set(report.CONSISTENCY_KEYS) <= set(noise_floor.columns)

    text = report.to_markdown(summary, noise_floor, manifest)
    assert "noise floor, not a target" in text
    assert "SNR" in text


@needs_split
def test_noise_estimate_conditions_on_temperature() -> None:
    """Pooling across isotherms absorbs real temperature dependence as scatter.

    acetone-methanol spans 313-337 K with visibly separated isotherms; pooling
    across them reports ~0.18 scatter against a true ~0.02.
    """
    import numpy as np
    import pandas as pd

    from thermotfm import schema
    from thermotfm.archive.toy_real_report import estimate_noise

    df = pd.read_parquet(REPO_ROOT / "data" / "splits" / "toy_real.parquet")
    g = df[df[schema.SYSTEM_ID] == "acetone-methanol"]
    conditioned = estimate_noise(g)

    pooled_diffs = []
    h = g.sort_values(schema.X1)
    x, y = h[schema.X1].to_numpy(), h[schema.LN_GAMMA1].to_numpy()
    for i in range(len(x) - 1):
        if x[i + 1] - x[i] < 0.02:
            pooled_diffs.append(y[i + 1] - y[i])
    pooled = float(np.std(pooled_diffs) / np.sqrt(2))

    assert conditioned < 0.05
    assert pooled > 5 * conditioned, "temperature conditioning made no difference"
