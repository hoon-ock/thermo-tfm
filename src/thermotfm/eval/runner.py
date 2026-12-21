"""Evaluation runner."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.datasets.splits import iter_systems, load_split, stream_name, swapped_id
from thermotfm.models.base import TFMRegressor
from thermotfm.models.registry import MethodFactory
from thermotfm.tasks.base import InsufficientRows, Task
from thermotfm.tasks.cross_system import CrossSystemTask
from thermotfm.tasks.dense_grid import DenseGridTask, paired_dense_grid
from thermotfm.utils.seeding import rng_for

INTERVAL_LEVEL = 0.90


@dataclass(frozen=True)
class Method:
    """A labelled method factory."""

    label: str
    factory: MethodFactory


def _predict_rows(
    model: TFMRegressor,
    inst,
    *,
    method: str,
    seed: int,
    split: str,
    t_index: int = 0,
    x_index: int = 1,
) -> list[dict[str, Any]]:
    """Fit on the context and emit one record per query point."""
    t_index = int(inst.meta.get("t_index", t_index))
    x_index = int(inst.meta.get("x_index", x_index))
    model.set_target_shots(int(inst.meta.get("n_target_shots", 0)))
    model.set_feature_layout(t_index, x_index)
    model.set_system(inst.meta.get("comp1", ""), inst.meta.get("comp2", ""))
    model.fit(inst.X_ctx, inst.y_ctx)
    dist = model.predict_dist(inst.X_qry)
    lower, upper = dist.interval(INTERVAL_LEVEL)
    y_true = inst.y_qry
    log_prob = dist.log_prob(y_true) if y_true is not None else np.full(len(dist), np.nan)

    return [
        {
            "method": method,
            "seed": seed,
            "split": split,
            "task": inst.task,
            "system_id": inst.system_id,
            "model_name": inst.meta.get("model_name", ""),
            "n_context": inst.n_context,
            "query_index": i,
            "T_K": float(inst.X_qry[i, t_index]),
            "x1": float(inst.X_qry[i, x_index]),
            "y_true": float(y_true[i]) if y_true is not None else np.nan,
            "pred_mean": float(dist.mean[i]),
            "pred_std": float(dist.std[i]),
            "pred_lo90": float(lower[i]),
            "pred_hi90": float(upper[i]),
            "log_prob": float(log_prob[i]),
        }
        for i in range(len(dist))
    ]


def run_predictions(
    methods: Sequence[Method],
    tasks: Sequence[Task],
    split_names: Sequence[str],
    seeds: Sequence[int],
    *,
    max_systems: int | None = None,
    verbose: bool = True,
    unavailable_out: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Run every method on every task, split and seed.

    Args:
        methods: labelled factories.
        tasks: context/query split constructors (not the dense-grid task).
        split_names: frozen splits to load.
        seeds: evaluation seeds. For pretrained methods the seed also selects
            the checkpoint, so the spread over seeds mixes pretraining
            variability with task-split variability -- which is what
            "mean +/- std over seeds" should report.
        max_systems: cap on systems per split, counting both orderings. ``None``
            uses all of them. Any cap is logged, never silent.
        unavailable_out: if given, every (method, system) cell a method could
            not serve is appended here. UNIFAC has no groups for an ionic
            liquid, and that is a finding worth recording rather than a crash
            or a silent gap.

    Returns:
        The raw prediction table.
    """
    records: list[dict[str, Any]] = []
    # (method, system) cells a method could not serve, recorded rather than lost.
    unavailable: list[dict[str, Any]] = unavailable_out if unavailable_out is not None else []
    for split_name in split_names:
        df = load_split(split_name)
        if max_systems is not None:
            keep = sorted(df[schema.SYSTEM_ID].unique())[:max_systems]
            df = df[df[schema.SYSTEM_ID].isin(keep)]
            if verbose:
                print(f" [{split_name}] capped at {len(keep)} systems (max_systems={max_systems})")

        for task in tasks:
            for seed in seeds:
                # Task stream is independent of the method, so every method
                # gets exactly the same context and query rows.
                rng = rng_for(seed, f"task/{task.stream_key}/{stream_name(split_name)}")
                instances = list(task.instances(df, rng))
                for method in methods:
                    t0 = time.time()
                    model = method.factory(seed)
                    n_unavailable = 0
                    for inst in instances:
                        try:
                            records.extend(
                                _predict_rows(
                                    model, inst, method=method.label, seed=seed,
                                    split=split_name,
                                )
                            )
                        except Exception as exc: # noqa: BLE001
                            # A method that cannot serve a system is absent from
                            # that row, not fatal to the sweep. UNIFAC has no
                            # groups for an ionic liquid, which is a finding
                            n_unavailable += 1
                            unavailable.append(
                                {
                                    "method": method.label, "seed": seed,
                                    "split": split_name, "task": inst.task,
                                    "system_id": inst.system_id,
                                    "reason": f"{type(exc).__name__}: {exc}"[:160],
                                }
                            )
                    if verbose:
                        miss = f" ({n_unavailable} unavailable)" if n_unavailable else ""
                        print(
                            f" [{split_name}] {task.name:20s} seed {seed} "
                            f"{method.label:18s} {len(instances):4d} systems "
                            f"{time.time() - t0:6.1f}s{miss}",
                            flush=True,
                        )
    if unavailable and verbose:
        print(f"\n {len(unavailable):,} (method, system) cells unavailable", flush=True)
    return pd.DataFrame.from_records(records)


def run_paired_curves(
    methods: Sequence[Method],
    split_names: Sequence[str],
    seeds: Sequence[int],
    *,
    cross_system: CrossSystemTask,
    task: DenseGridTask | None = None,
    max_systems: int | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Predict ``ln gamma1`` and ``ln gamma2`` of held-out mixtures on a dense grid.

    Each mixture is conditioned twice -- on itself and on its component-swapped
    twin -- so both activity coefficients land on one composition grid at one
    temperature. Those curves are what the vapor-liquid equilibrium errors are
    read from, so that no report has to call a model.

    Args:
        cross_system: supplies the partition, the context drawn from other
            mixtures and ``k``. The partition is the one the accuracy ladder
            uses, so the curves describe the same held-out mixtures.
        task: the grid; defaults to :class:`DenseGridTask`.
        max_systems: cap on held-out mixtures per seed, applied after the
            held-out filter.

    Returns:
        One row per (method, seed, mixture, grid point).
    """
    task = task or DenseGridTask()
    curve_records: list[dict[str, Any]] = []

    for split_name in split_names:
        df = load_split(split_name)
        systems = list(iter_systems(df, base_only=True))
        by_id = {str(k): v.reset_index(drop=True) for k, v in df.groupby(schema.SYSTEM_ID)}

        for seed in seeds:
            rng = rng_for(seed, f"task/dense_grid/{stream_name(split_name)}")
            pool_rng = rng_for(
                seed, f"task/{cross_system.stream_key}/{stream_name(split_name)}"
            )
            base_rows = df[~df[schema.SYSTEM_ID].str.endswith("_swapped")]
            train_ids, held_out = cross_system._partition(base_rows, pool_rng)
            train = base_rows[base_rows[schema.SYSTEM_ID].isin(train_ids)]
            take = min(cross_system.n_context, len(train))
            pool = train.iloc[np.sort(pool_rng.choice(len(train), size=take, replace=False))]
            context = cross_system.featurizer.transform(pool)
            scored = [(sid, t) for sid, t in systems if sid in held_out]
            if max_systems is not None:
                scored = scored[:max_systems]
            if verbose:
                print(f" [{split_name}] seed {seed}: cross-system context "
                      f"{context[0].shape}, {len(scored)} of {len(held_out)} "
                      f"held-out systems on the grid", flush=True)

            pairs = []
            n_skipped = 0
            for system_id, base_table in scored:
                twin = by_id.get(swapped_id(system_id))
                if twin is None:
                    continue
                child = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0])
                try:
                    pairs.append(
                        paired_dense_grid(
                            task, system_id, base_table, twin, child,
                            context=context, k=cross_system.k,
                        )
                    )
                except InsufficientRows:
                    # The pair is built on one isotherm, so a system whose
                    # swapped twin has fewer than two rows near that
                    # temperature cannot support the grid.
                    n_skipped += 1

            if verbose and n_skipped:
                print(f" [{split_name}] seed {seed}: {n_skipped} systems skipped "
                      "(twin has too few rows on the chosen isotherm)", flush=True)

            for method in methods:
                t0 = time.time()
                model = method.factory(seed)
                for pair in pairs:
                    try:
                        # Same handshake _predict_rows performs. Without it UNIFAC
                        # reads two descriptor columns as temperature and
                        # composition and returns a flat curve.
                        layout = (
                            pair.base.meta.get("t_index", 0),
                            pair.base.meta.get("x_index", 1),
                        )
                        shots = int(pair.base.meta.get("n_target_shots", 0))
                        model.set_target_shots(shots)
                        model.set_feature_layout(*layout)
                        model.set_system(
                            pair.base.meta.get("comp1", ""), pair.base.meta.get("comp2", "")
                        )
                        model.fit(pair.base.X_ctx, pair.base.y_ctx)
                        ln_g1 = model.predict_dist(pair.base.X_qry).mean
                        model.set_target_shots(
                            int(pair.swapped.meta.get("n_target_shots", shots))
                        )
                        model.set_feature_layout(*layout)
                        model.set_system(
                            pair.swapped.meta.get("comp1", ""), pair.swapped.meta.get("comp2", "")
                        )
                        model.fit(pair.swapped.X_ctx, pair.swapped.y_ctx)
                        # The twin is queried at 1 - grid, so its predictions are
                        # already aligned with `grid` index by index.
                        ln_g2 = model.predict_dist(pair.swapped.X_qry).mean
                    except Exception:  # noqa: BLE001
                        # A method that cannot serve a system is absent from
                        # that row, not fatal to the run -- UNIFAC has no
                        # groups for some components.
                        continue
                    curve_records.extend(
                        _curve_rows(method.label, seed, split_name, pair, ln_g1, ln_g2)
                    )
                if verbose:
                    print(
                        f" [{split_name}] dense_grid seed {seed} {method.label:18s} "
                        f"{len(pairs):4d} systems {time.time() - t0:6.1f}s",
                        flush=True,
                    )
    return pd.DataFrame.from_records(curve_records)


def _curve_rows(
    method: str, seed: int, split: str, pair, ln_g1: np.ndarray, ln_g2: np.ndarray
) -> list[dict[str, Any]]:
    """One row per grid point, so the report can plot curves without a model."""
    return [
        {
            "method": method,
            "seed": seed,
            "split": split,
            "system_id": pair.system_id,
            "model_name": pair.base.meta.get("model_name", ""),
            "T_K": pair.T_K,
            "x1": float(pair.grid[i]),
            "ln_gamma1": float(ln_g1[i]),
            "ln_gamma2": float(ln_g2[i]),
            # `x1` is column 1 within-system but column 41 cross-system.
            # The featurizer records the index; use it.
            "context_x1": (
                float(pair.base.X_ctx[i, pair.base.meta["x_index"]])
                if i < pair.base.n_context
                else np.nan
            ),
            "context_y": float(pair.base.y_ctx[i]) if i < pair.base.n_context else np.nan,
        }
        for i in range(pair.grid.size)
    ]


def write_results(
    output_dir: Path,
    predictions: pd.DataFrame,
    config: dict[str, Any],
    curves: pd.DataFrame | None = None,
) -> dict[str, Path]:
    """Write predictions, the dense-grid curves and the resolved config."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "predictions": output_dir / "predictions.parquet",
        "config": output_dir / "config.json",
    }
    predictions.to_parquet(paths["predictions"], index=False)
    if curves is not None and not curves.empty:
        paths["curves"] = output_dir / "curves.parquet"
        curves.to_parquet(paths["curves"], index=False)
    paths["config"].write_text(json.dumps(config, indent=2, default=str))
    return paths
