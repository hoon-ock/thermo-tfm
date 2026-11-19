"""Tests for the aligned Framing B evaluation splits (S3.5).

The whole value of these splits is the alignment: every paired claim S3.5 makes
about model-form distance rests on "the systems, molecules, conditions and
noise are identical; only the model form differs". That is an assertion about
files, so it is tested against the files.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from thermotfm import schema
from thermotfm.datasets import synthetic_splits_cross as fb
from thermotfm.generators import registry

ALIGNED = ("synth_fb_nrtl", "synth_fb_wilson", "synth_fb_uniquac")

_HAVE = (fb.SPLIT_DIR / "synth_fb_nrtl.parquet").exists()
needs_splits = pytest.mark.skipif(
    not _HAVE, reason="Framing B splits not built; run experiments/archive/s35_build_fb_splits.py"
)

#: Columns that must be identical across model forms. Everything describing
#: *which* measurement was taken; nothing describing its value.
SHARED = (
    schema.SYSTEM_ID, schema.COMP1, schema.COMP2,
    schema.T_K, schema.X1, schema.NOISE_SIGMA,
)


@needs_splits
def test_aligned_splits_share_everything_except_the_target() -> None:
    frames = {name: fb.load_fb_split(name) for name in ALIGNED}
    ref = frames[ALIGNED[0]]
    descriptor_cols = [c for c in ref.columns if c.startswith(("c1_", "c2_"))]
    assert descriptor_cols, "no descriptor columns: these are not Framing B tables"

    for name, df in frames.items():
        assert len(df) == len(ref), name
        for col in (*SHARED, *descriptor_cols):
            if pd.api.types.is_numeric_dtype(ref[col]):
                assert np.allclose(df[col], ref[col], rtol=0, atol=0), f"{name}: {col}"
            else:
                assert df[col].equals(ref[col]), f"{name}: {col}"


@needs_splits
def test_the_model_forms_actually_differ() -> None:
    """Otherwise the test above passes for the wrong reason."""
    a = fb.load_fb_split("synth_fb_nrtl")
    b = fb.load_fb_split("synth_fb_wilson")
    assert not np.allclose(a[schema.LN_GAMMA1], b[schema.LN_GAMMA1])
    assert set(a[schema.MODEL_NAME]) == {"nrtl"}
    assert set(b[schema.MODEL_NAME]) == {"wilson"}


@needs_splits
def test_the_lambda_ladder_brackets_its_endpoints() -> None:
    """rq00 must differ from rq100, and every rung must be present and aligned."""
    end = fb.load_fb_split("synth_fb_uniquac_rq00")
    full = fb.load_fb_split("synth_fb_uniquac")
    assert len(end) == len(full)
    assert not np.allclose(end[schema.LN_GAMMA1], full[schema.LN_GAMMA1])
    for s in (0, 25, 50, 75):
        rung = fb.load_fb_split(f"synth_fb_uniquac_rq{s:02d}")
        assert rung[schema.SYSTEM_ID].equals(full[schema.SYSTEM_ID])


@needs_splits
def test_stored_params_reproduce_the_stored_curves() -> None:
    """The exact `ground_truth` consistency row depends on this being true."""
    name = "synth_fb_uniquac"
    df = fb.load_fb_split(name)
    params = json.loads((fb.SPLIT_DIR / f"{name}.params.json").read_text())

    base_rows = df[~df[schema.SYSTEM_ID].str.endswith("_swapped")]
    checked = 0
    for sid, g in base_rows.groupby(schema.SYSTEM_ID):
        info = params.get(str(sid))
        if info is None:
            continue
        g1, _ = registry.analytic_ln_gammas(
            info["model_name"], info["params"],
            g[schema.X1].to_numpy(), g[schema.T_K].to_numpy(),
        )
        residual = np.abs(g1 - g[schema.LN_GAMMA1].to_numpy())
        sigma = float(g[schema.NOISE_SIGMA].iloc[0])
        # add_noise scales the std with |ln gamma|; 6 sigma on the base std is
        # the same tolerance `tests/test_pipeline.py` uses for Framing A.
        assert np.median(residual) < 6 * sigma + 1e-6, sid
        checked += 1
        if checked >= 20:
            break
    assert checked >= 20


@needs_splits
def test_one_model_form_per_world() -> None:
    """A table is one world; mixing model forms inside it is unlearnable."""
    df = fb.load_fb_split("synth_fb_three")
    df = df.copy()
    df["world"] = df[schema.SYSTEM_ID].str.replace("_swapped", "", regex=False).str[3:5]
    per_world = df.groupby("world")[schema.MODEL_NAME].nunique()
    assert (per_world == 1).all(), per_world.to_dict()
    assert df[schema.MODEL_NAME].nunique() == 3, "the mixed reference needs all three"


@needs_splits
def test_every_aligned_split_has_the_same_systems() -> None:
    ids = [set(fb.load_fb_split(n)[schema.SYSTEM_ID]) for n in ALIGNED]
    assert ids[0] == ids[1] == ids[2]
    assert any(i.endswith("_swapped") for i in ids[0]), "both orderings must be stored"


def test_build_is_deterministic() -> None:
    """Rebuilding one split at the fixed seed must reproduce it exactly."""
    spec = next(s for s in fb.SPLITS if s.name == "synth_fb_wilson")
    a, _, pa = fb.build_fb_split(spec)
    b, _, pb = fb.build_fb_split(spec)
    assert a.equals(b)
    assert pa == pb
