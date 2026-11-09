"""Frozen Framing B evaluation sets, aligned across thermodynamic model forms.

The Framing A sets in :mod:`thermotfm.datasets.synthetic_splits` carry no
descriptor columns, so a 42-feature model cannot read them at all -- which is
why `configs/eval/s33_ablation.yaml` ships with `cross_prior: null` and why
S3.3 and S3.4 had no synthetic evaluation set of their own. These are that set.

**Aligned** is the load-bearing word. Every draw except the parameter draw
comes from a model-independent stream, so ``synth_fb_nrtl``,
``synth_fb_wilson`` and ``synth_fb_uniquac`` contain the *same* systems, the
same molecules, the same descriptors, the same (T, x1) grids and the same noise
deviates, and differ **only** in ``ln_gamma1``/``ln_gamma2``. Two consequences:

* the distance between two model forms is literally the row-wise difference
  between two split files, and every cross-split comparison is paired per
  system rather than per sample;
* a model's error difference across splits cannot be the systems, the
  molecules or the conditions, because those are identical.

Separate sub-streams are required, not tidiness. ``uniquac.sample_params``
draws two uniforms that ``wilson.sample_params`` does not, so one shared
generator would leave the two splits with different composition grids -- the
alignment would fail silently and every paired claim with it.

System ids deliberately omit the split name, for the same reason: a join
across model forms has to be possible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.generators import base, registry
from thermotfm.generators.framing_b import ComponentPool, FramingBMixture, attach_descriptors
from thermotfm.utils.seeding import rng_for

SPLIT_DIR = REPO_ROOT / "data" / "splits"

#: A "world" is one table's worth of population: one parameter law and one cast
#: of molecules. `framing_b.sample_table` records why -- mixing laws or casts
#: inside a table leaves in-context learning nothing to learn from.
N_WORLDS = 5
SYSTEMS_PER_WORLD = 40
ROWS_PER_SYSTEM = 30

#: Shared by every split, so the stream keys below do not depend on the spec.
SPLIT_SEED = 20260108
STREAM = "split/fb"


@dataclass(frozen=True)
class FBSplitSpec:
    """One frozen Framing B set.

    Attributes:
        models: one name applies to every world; several assign round-robin by
            world, which is how the mixed reference keeps one model per table.
        size_shrink: UNIQUAC's lambda ladder. At 0 its functional form is
            Wilson's exactly.
        interaction_scale: the magnitude control. Same model form, different
            difficulty -- the null the degradation trend is read against.
    """

    name: str
    description: str
    models: tuple[str, ...]
    size_shrink: float = 1.0
    interaction_scale: float = 1.0
    aligned: bool = True

    def config(self) -> base.GeneratorConfig:
        return base.GeneratorConfig(
            n_rows=ROWS_PER_SYSTEM,
            source=self.name,
            size_shrink=self.size_shrink,
            interaction_scale=self.interaction_scale,
        )


def _ladder(shrink: float) -> FBSplitSpec:
    return FBSplitSpec(
        name=f"synth_fb_uniquac_rq{int(round(shrink * 100)):02d}",
        description=(
            f"UNIQUAC with size parameters shrunk toward unity by {shrink:.2f}. "
            "At 0 the combinatorial term vanishes and the residual term is "
            "exactly Wilson with the parameters swapped, so this is a "
            "continuous walk between two model forms."
        ),
        models=("uniquac",),
        size_shrink=shrink,
    )


def _scaled(model: str, scale: float) -> FBSplitSpec:
    return FBSplitSpec(
        name=f"synth_fb_{model}_scale{int(round(scale * 100)):03d}",
        description=(
            f"{model.upper()} at interaction_scale {scale:.2f}. The model form is "
            "in-distribution; only the difficulty moves. This is the null that "
            "says whether a degradation trend is about model form or about "
            "harder data."
        ),
        models=(model,),
        interaction_scale=scale,
    )


SPLITS: tuple[FBSplitSpec, ...] = (
    FBSplitSpec("synth_fb_nrtl", "NRTL systems, Framing B.", ("nrtl",)),
    FBSplitSpec("synth_fb_wilson", "Wilson systems, Framing B.", ("wilson",)),
    FBSplitSpec("synth_fb_uniquac", "UNIQUAC systems, Framing B.", ("uniquac",)),
    *(_ladder(s) for s in (0.0, 0.25, 0.5, 0.75)),
    *(_scaled(m, c) for m in ("nrtl", "wilson") for c in (0.5, 1.5)),
    FBSplitSpec(
        "synth_fb_three",
        "One model form per world: the mixed reference, not a ladder rung.",
        ("nrtl", "wilson", "uniquac"),
        aligned=False,
    ),
)


def system_id(world: int, index: int) -> str:
    """Split-independent, so the same system can be found in every file."""
    return f"fb_{world:02d}_{index:03d}"


def _draw_system(world: int, index: int, pool: ComponentPool,
                 pmap: base.ParamMap, model_name: str,
                 cfg: base.GeneratorConfig) -> tuple[pd.DataFrame, dict]:
    """One system, with every shared draw on its own model-independent stream."""
    sid = system_id(world, index)
    stem = f"{STREAM}/world{world}/system{index}"

    c1, c2 = pool.sample_pair(rng_for(SPLIT_SEED, f"{stem}/pair"))
    module = registry.GENERATORS[model_name]
    params = module.sample_params(
        rng_for(SPLIT_SEED, f"{stem}/params"), c1.latent, c2.latent, pmap, cfg
    )
    T, x1 = base.sample_grid(rng_for(SPLIT_SEED, f"{stem}/grid"), cfg)

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            ln_g1, ln_g2 = registry.analytic_ln_gammas(
                model_name, params.__dict__, x1, T
            )
        except FloatingPointError as exc:
            raise base.RejectedTable("numerical_failure") from exc

    df = base.assemble_table(
        system_id=sid, c1=c1.latent, c2=c2.latent, T=T, x1=x1,
        ln_gamma1=ln_g1, ln_gamma2=ln_g2, model_name=model_name, source=cfg.source,
    )
    df = base.finalize(base.add_noise(rng_for(SPLIT_SEED, f"{stem}/noise"), df, cfg), cfg)
    return df, {"model_name": model_name, "params": params.__dict__}


def build_fb_split(spec: FBSplitSpec) -> tuple[pd.DataFrame, dict, dict]:
    """Generate one frozen Framing B set, in both component orderings."""
    cfg = spec.config()
    pool_size = FramingBMixture.pool_size_for(SYSTEMS_PER_WORLD)

    frames: list[pd.DataFrame] = []
    params: dict[str, dict] = {}
    rejections: dict[str, int] = {}
    accepted: list[str] = []

    for world in range(N_WORLDS):
        pool = ComponentPool(
            rng_for(SPLIT_SEED, f"{STREAM}/world{world}/pool"), pool_size
        )
        pmap = base.sample_param_map(rng_for(SPLIT_SEED, f"{STREAM}/world{world}/pmap"))
        model_name = spec.models[world % len(spec.models)]

        world_frames: list[pd.DataFrame] = []
        for index in range(SYSTEMS_PER_WORLD):
            try:
                df, info = _draw_system(world, index, pool, pmap, model_name, cfg)
            except base.RejectedTable as exc:
                # Rejections are *not* retried. A retry would consume a fresh
                # draw and break alignment: the same system must either exist
                # in every split or be dropped from all of them.
                rejections[str(exc)] = rejections.get(str(exc), 0) + 1
                continue
            world_frames.append(df)
            world_frames.append(base.swap_components(df))
            params[system_id(world, index)] = info
            accepted.append(system_id(world, index))

        if world_frames:
            # By name and once per table, so swapped rows get the right block.
            frames.append(attach_descriptors(pd.concat(world_frames, ignore_index=True), pool))

    table = schema.validate_table(pd.concat(frames, ignore_index=True))
    manifest = {
        "name": spec.name,
        "description": spec.description,
        "seed": SPLIT_SEED,
        "rng_stream": STREAM,
        "aligned": spec.aligned,
        "models": list(spec.models),
        "size_shrink": spec.size_shrink,
        "interaction_scale": spec.interaction_scale,
        "n_worlds": N_WORLDS,
        "systems_per_world": SYSTEMS_PER_WORLD,
        "rows_per_system": ROWS_PER_SYSTEM,
        "n_base_systems": len(accepted),
        "n_systems_including_swapped": int(table[schema.SYSTEM_ID].nunique()),
        "rows": int(len(table)),
        "models_present": sorted(table[schema.MODEL_NAME].unique()),
        "rejections": rejections,
        "n_rejected": int(sum(rejections.values())),
        "generator_config": {
            k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()
        },
    }
    return table, manifest, params


def write_fb_splits(split_dir: Path = SPLIT_DIR) -> pd.DataFrame:
    """Build every split, intersect the aligned ones, and write them.

    A system rejected under one model form but accepted under another would
    break the row alignment, so the aligned splits are reduced to the systems
    every one of them accepted. The per-model rejection counts go into each
    manifest and the intersection's cost into the returned summary: "UNIQUAC
    rejected where NRTL did not" is itself a statement about model-form
    distance, and the intersection biases the set toward systems that are
    benign under every form -- which has to be reported, not hidden.
    """
    split_dir.mkdir(parents=True, exist_ok=True)
    built = {spec.name: (spec, *build_fb_split(spec)) for spec in SPLITS}

    aligned = [name for name, (spec, *_rest) in built.items() if spec.aligned]
    keep: set[str] | None = None
    for name in aligned:
        ids = set(built[name][3])          # params keys are the base system ids
        keep = ids if keep is None else (keep & ids)
    keep = keep or set()

    rows = []
    for name, (spec, table, manifest, params) in built.items():
        if spec.aligned:
            before = manifest["n_base_systems"]
            base_ids = set(keep)
            mask = table[schema.SYSTEM_ID].str.replace("_swapped", "", regex=False).isin(base_ids)
            table = table[mask].reset_index(drop=True)
            params = {k: v for k, v in params.items() if k in base_ids}
            manifest["n_base_systems"] = len(params)
            manifest["n_dropped_by_alignment"] = before - len(params)
            manifest["rows"] = int(len(table))
            manifest["n_systems_including_swapped"] = int(table[schema.SYSTEM_ID].nunique())

        (split_dir / f"{name}.parquet").parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(split_dir / f"{name}.parquet", index=False)
        (split_dir / f"{name}.manifest.json").write_text(json.dumps(manifest, indent=2))
        (split_dir / f"{name}.params.json").write_text(json.dumps(params, indent=2))
        rows.append({
            "split": name,
            "aligned": spec.aligned,
            "models": ";".join(spec.models),
            "size_shrink": spec.size_shrink,
            "interaction_scale": spec.interaction_scale,
            "n_base_systems": manifest["n_base_systems"],
            "n_rejected": manifest["n_rejected"],
            "n_dropped_by_alignment": manifest.get("n_dropped_by_alignment", 0),
            "rows": manifest["rows"],
            "rejection_reasons": ";".join(
                f"{k}={v}" for k, v in sorted(manifest["rejections"].items())
            ),
        })
    return pd.DataFrame(rows)


def load_fb_split(name: str, split_dir: Path = SPLIT_DIR) -> pd.DataFrame:
    path = split_dir / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{name} not built; run `python experiments/s35_build_fb_splits.py`"
        )
    return schema.validate_table(pd.read_parquet(path), allow_nan_targets=True)
