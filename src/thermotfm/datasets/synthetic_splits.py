"""Frozen synthetic evaluation sets.

Built once, written to ``data/splits/``, and reused by every experiment. They
are never regenerated per run (CLAUDE.md), so a result table always refers to
the same systems.

Two sets, both in Framing A:

* ``synth_id`` -- NRTL and Wilson systems, the same families the thermodynamic
  prior is drawn from: in-distribution.
* ``synth_ood_uniquac`` -- UNIQUAC systems. UNIQUAC is excluded from the prior
  (``configs/prior/thermo_acm.yaml``), so this is the model-form
  out-of-distribution test of plan Section 9.

Every system is stored in **both component orderings**: the swapped copy
supplies ``ln gamma2`` for the Gibbs-Duhem metrics and the second half of the
ordering-gap metric.

Seed discipline
---------------
Split seeds live on the ``split/*`` stream, pretraining on ``prior/*``. Those
streams are statistically independent by construction
(:func:`thermotfm.utils.seeding.rng_for`), which is what keeps evaluation
systems out of pretraining.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.generators import base
from thermotfm.generators.mixture_prior import MixtureGenerator
from thermotfm.utils.seeding import rng_for

SPLIT_DIR = REPO_ROOT / "data" / "splits"

#: Rows per system in the evaluation sets. Larger than a prior table so that
#: k-shot tasks still leave a well-populated query set at k = 1.
EVAL_ROWS = 120


@dataclass(frozen=True)
class SplitSpec:
    """Definition of one frozen evaluation set."""

    name: str
    weights: dict[str, float]
    n_systems: int
    description: str
    n_temperatures: tuple[int, int] = (3, 5)


SPLITS: tuple[SplitSpec, ...] = (
    SplitSpec(
        name="synth_id",
        weights={"nrtl": 0.5, "wilson": 0.5},
        n_systems=200,
        description="Held-out NRTL/Wilson systems: in-distribution for the thermo prior.",
    ),
    SplitSpec(
        name="synth_ood_uniquac",
        weights={"uniquac": 1.0},
        n_systems=200,
        description=(
            "UNIQUAC systems. UNIQUAC is excluded from the pretraining prior, so this "
            "is the model-form out-of-distribution set."
        ),
    ),
)


def build_split(spec: SplitSpec, seed: int = 20260101) -> tuple[pd.DataFrame, dict, dict]:
    """Generate one frozen evaluation set, in both component orderings.

    Args:
        spec: which systems to generate.
        seed: split seed. Fixed in :func:`write_splits` so the files are
            reproducible; never shared with a pretraining stream.

    Returns:
        ``(dataframe, manifest, params)``. The frame holds ``2 * n_systems``
        systems: each base system plus its component-swapped twin, whose
        ``system_id`` ends in ``_swapped``. ``params`` maps each base
        ``system_id`` to the exact generator parameters behind it.
    """
    cfg = base.GeneratorConfig(
        n_rows=EVAL_ROWS,
        n_temperatures=spec.n_temperatures,
        source=spec.name,
    )
    # swap_prob=0: orderings are added explicitly below, not sampled, so that
    # every system is present in both and the pairs can be matched by id.
    generator = MixtureGenerator(spec.weights, cfg, swap_prob=0.0)
    rng = rng_for(seed, f"split/{spec.name}")

    frames: list[pd.DataFrame] = []
    params: dict[str, dict] = {}
    for i in range(spec.n_systems):
        system_id = f"{spec.name}_{i:05d}"
        draw = generator.sample_system(rng, system_id)
        frames.append(draw.table)
        frames.append(base.swap_components(draw.table))
        # Exact parameters, so analytic curves can be evaluated on any grid
        # later. swap_prob is 0 here, so model_name never carries "_swapped".
        params[system_id] = {"model_name": draw.model_name, "params": draw.params_dict()}

    df = schema.validate_table(pd.concat(frames, ignore_index=True))
    manifest = {
        "name": spec.name,
        "description": spec.description,
        "seed": seed,
        "rng_stream": f"split/{spec.name}",
        "n_base_systems": spec.n_systems,
        "n_systems_including_swapped": int(df[schema.SYSTEM_ID].nunique()),
        "rows": int(len(df)),
        "rows_per_system": EVAL_ROWS,
        "model_weights": spec.weights,
        "models_present": sorted(df[schema.MODEL_NAME].unique()),
        "n_temperatures_range": list(spec.n_temperatures),
        "generator_config": {
            k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()
        },
        "generation_stats": generator.stats.as_dict(),
    }
    return df, manifest, params


def write_splits(seed: int = 20260101, out_dir: Path | None = None) -> dict[str, Path]:
    """Build every split and write it with its manifest. Returns name -> path."""
    out_dir = Path(out_dir or SPLIT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for spec in SPLITS:
        df, manifest, params = build_split(spec, seed=seed)
        path = out_dir / f"{spec.name}.parquet"
        df.to_parquet(path, index=False)
        (out_dir / f"{spec.name}.manifest.json").write_text(json.dumps(manifest, indent=2))
        (out_dir / f"{spec.name}.params.json").write_text(json.dumps(params, indent=2))
        paths[spec.name] = path
    return paths


def load_params(name: str, split_dir: Path | None = None) -> dict[str, dict]:
    """Exact generator parameters for a split, keyed by base ``system_id``.

    Use with :func:`thermotfm.generators.registry.analytic_ln_gammas` to get
    noise-free curves on any grid. Only base systems appear; a swapped twin's
    curves are the base curves with ``ln gamma1`` and ``ln gamma2`` exchanged
    at ``1 - x1``.
    """
    path = Path(split_dir or SPLIT_DIR) / f"{name}.params.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; rebuild with experiments/s14_build_splits.py")
    return json.loads(path.read_text())


def load_split(name: str, split_dir: Path | None = None) -> pd.DataFrame:
    """Load a frozen split by name, validating it against the shared schema.

    Missing targets are permitted. A frozen split was already validated at
    build time under whatever strictness its own data warrants -- D1 and D3
    legitimately carry ``ln_gamma2`` as NaN, since at infinite dilution the
    second component is pure or non-volatile -- so re-validating here more
    strictly than the builder did would reject correct data. Build time is
    where the strictness belongs.
    """
    path = Path(split_dir or SPLIT_DIR) / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build the frozen splits first:\n"
            f"    python experiments/s14_build_splits.py"
        )
    return schema.validate_table(pd.read_parquet(path), allow_nan_targets=True)


def iter_systems(df: pd.DataFrame, *, base_only: bool = False):
    """Yield ``(system_id, table)`` pairs, optionally skipping swapped copies.

    Args:
        df: a split frame.
        base_only: if True, skip the ``*_swapped`` twins. Use this when a task
            should run once per physical system rather than once per ordering.
    """
    for system_id, table in df.groupby(schema.SYSTEM_ID, sort=True):
        if base_only and str(system_id).endswith("_swapped"):
            continue
        yield str(system_id), table.reset_index(drop=True)


def swapped_id(system_id: str) -> str:
    """Id of the component-swapped twin of ``system_id`` (an involution)."""
    return (
        system_id[: -len("_swapped")] if system_id.endswith("_swapped") else f"{system_id}_swapped"
    )
