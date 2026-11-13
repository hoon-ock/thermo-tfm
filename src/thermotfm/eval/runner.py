"""Evaluation runner.

Iterates ``methods x tasks x splits x seeds`` and writes **raw per-query
predictions** to disk. Nothing here computes a summary: the tables and figures
in :mod:`thermotfm.reports` are regenerated from the saved files alone, so a
reported number can always be traced back to the prediction that produced it
(plan Section 9).

Two output files:

* ``predictions.parquet`` -- one row per query point, for the accuracy and
  calibration metrics.
* ``consistency.parquet`` -- one row per system per method, holding the
  thermodynamic-consistency scores of the predicted curve on a dense
  composition grid.

All methods see **identical context/query splits** at a given seed: the task
random stream depends on ``(seed, task, split)`` and not on the method.
"""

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
from thermotfm.datasets.synthetic_splits import (
    iter_systems,
    load_params,
    load_split,
    swapped_id,
)
from thermotfm.eval import consistency as consistency_metrics
from thermotfm.generators.registry import analytic_ln_gammas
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
    """Fit on the context and emit one record per query point.

    ``t_index``/``x_index`` default to Framing A's layout but are overridden by
    the task's own metadata: Framing B puts the conditions *after* 40 descriptor
    columns, and reading positions 0 and 1 there would log descriptor values as
    temperature and composition.
    """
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
                print(f"  [{split_name}] capped at {len(keep)} systems (max_systems={max_systems})")

        for task in tasks:
            for seed in seeds:
                # Task stream is independent of the method, so every method
                # gets exactly the same context and query rows.
                # stream_key, not task.name: tasks meant to be compared share
                # a stream so their splits are paired (see Task.stream_key).
                rng = rng_for(seed, f"task/{task.stream_key}/{split_name}")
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
                        except Exception as exc:  # noqa: BLE001
                            # A method that cannot serve a system is absent from
                            # that row, not fatal to the sweep. UNIFAC has no
                            # groups for an ionic liquid, which is a finding
                            # rather than a crash -- and a 12-hour run must not
                            # die on row 40,000.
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
                            f"  [{split_name}] {task.name:20s} seed {seed} "
                            f"{method.label:18s} {len(instances):4d} systems "
                            f"{time.time() - t0:6.1f}s{miss}",
                            flush=True,
                        )
    if unavailable and verbose:
        print(f"\n  {len(unavailable):,} (method, system) cells unavailable", flush=True)
    return pd.DataFrame.from_records(records)


def run_consistency(
    methods: Sequence[Method],
    split_names: Sequence[str],
    seeds: Sequence[int],
    *,
    task: DenseGridTask | None = None,
    max_systems: int | None = None,
    n_curve_systems: int = 8,
    shot_x_range: tuple[float, float] | None = None,
    curve_seed: int | None = None,
    cross_system: CrossSystemTask | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the thermodynamic consistency of each method's predicted curves.

    For every base system the method is conditioned twice -- on the system and
    on its component-swapped twin -- giving ``ln gamma1(x1)`` and
    ``ln gamma2(x1)`` on one shared grid. Those two curves are what the
    Gibbs-Duhem and pure-limit metrics need.

    The same metrics are also computed on the *generator's* analytic curves and
    recorded under the method label ``"ground_truth"``, so the tables show what
    a thermodynamically exact answer scores on this grid.

    Args:
        shot_x_range: restrict the k target measurements to this composition
            window, leaving the rest of the drawn curve as extrapolation.
            ``None`` spreads them over the whole isotherm, which makes the
            curve between them interpolation -- the default every result
            before 2026-11-13 used.
        n_curve_systems: how many systems per split to keep full predicted
            curves for. Those rows are what the qualitative curve figure is
            drawn from, so that the report never has to re-run a model.
        curve_seed: which seed's curves to keep. Defaults to the first seed.
        cross_system: if given, the context comes from **other systems** via
            this task's partition, and only its held-out systems are scored.

            This is what makes the consistency question fair. S2.1 found the
            frozen TFMs violating every column -- TabPFN at slope oscillation
            29.4 against an analytic ceiling of 2.66 -- but on Framing A with a
            context of 1-10 rows from the system itself, which is their worst
            case. With a thousand rows from other mixtures and 40 descriptor
            columns, the excuse is gone and the violations either survive or
            they do not.

    Returns:
        ``(consistency_scores, sampled_curves)``.
    """
    task = task or DenseGridTask()
    curve_seed = seeds[0] if curve_seed is None else curve_seed
    records: list[dict[str, Any]] = []
    curve_records: list[dict[str, Any]] = []

    for split_name in split_names:
        df = load_split(split_name)
        systems = list(iter_systems(df, base_only=True))
        if max_systems is not None and cross_system is None:
            # With a cross-system context the cap is applied *after* the
            # held-out filter instead; capping first would spend it on systems
            # that are in the context rather than the query set.
            systems = systems[:max_systems]
            if verbose:
                print(f"  [{split_name}] consistency capped at {len(systems)} base systems")
        by_id = {str(k): v.reset_index(drop=True) for k, v in df.groupby(schema.SYSTEM_ID)}
        # Synthetic splits ship the exact generator parameters, so a
        # thermodynamically perfect reference curve can be evaluated on any
        # grid. Real measurements have no such thing: there is no exact curve,
        # only noisy observations. Rather than fake a reference by
        # interpolating the measurements -- which would score worse than the
        # models and mean nothing -- the ground_truth row is simply omitted,
        # and the comparison becomes model against model.
        try:
            split_params = load_params(split_name)
        except FileNotFoundError:
            split_params = None
            if verbose:
                print(
                    f"  [{split_name}] no generator parameters: omitting the ground_truth "
                    "reference row (real data has no exact curve)"
                )

        for seed in seeds:
            rng = rng_for(seed, f"task/dense_grid/{split_name}")
            context = None
            scored = systems
            if cross_system is not None:
                # Same partition the accuracy sweep used, so the consistency
                # numbers describe the same held-out systems.
                pool_rng = rng_for(seed, f"task/{cross_system.stream_key}/{split_name}")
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
                    print(f"  [{split_name}] seed {seed}: cross-system context "
                          f"{context[0].shape}, {len(scored)} of {len(held_out)} "
                          f"held-out systems scored", flush=True)

            pairs = []
            n_skipped = 0
            curve_ids = {sid for sid, _ in scored[:n_curve_systems]}
            for system_id, base_table in scored:
                twin = by_id.get(swapped_id(system_id))
                if twin is None:
                    continue
                child = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0])
                try:
                    pairs.append(
                        paired_dense_grid(
                            task, system_id, base_table, twin, child,
                            context=context,
                            # Without this the configured k reached the
                            # partition and nothing else: the grid context was
                            # the cross-system pool alone at every rung, and
                            # the metrics came back bit-identical.
                            k=(cross_system.k if cross_system is not None else 0),
                            shot_x_range=shot_x_range,
                        )
                    )
                except InsufficientRows:
                    # The pair is built on one isotherm, so a system whose
                    # swapped twin has fewer than two rows near that
                    # temperature cannot support the grid. `instances()` skips
                    # such systems; this loop calls paired_dense_grid directly
                    # and did not, so one unusable system aborted the whole run
                    # after two of three seeds had already finished.
                    n_skipped += 1

            if verbose and n_skipped:
                print(f"  [{split_name}] seed {seed}: {n_skipped} systems skipped "
                      "(twin has too few rows on the chosen isotherm)", flush=True)

            for method in methods:
                t0 = time.time()
                model = method.factory(seed)
                n_unavailable = 0
                for pair in pairs:
                    try:
                        # Same handshake _predict_rows performs. Without it UNIFAC
                        # reads two descriptor columns as temperature and
                        # composition and returns a flat curve, which then scores a
                        # perfect roughness of 0 -- a consistency pass earned by a
                        # bug.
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
                    except Exception as exc:  # noqa: BLE001
                        # A method that cannot serve a system is absent
                        # from that row, not fatal to the run -- UNIFAC
                        # has no groups for some D2 components. The same
                        # handling run_predictions already has.
                        n_unavailable += 1
                        del exc
                        continue
                    records.append(
                        {
                            "method": method.label,
                            "seed": seed,
                            "split": split_name,
                            "system_id": pair.system_id,
                            "model_name": pair.base.meta.get("model_name", ""),
                            "T_K": pair.T_K,
                            "n_context": pair.base.n_context,
                            **consistency_metrics.consistency_metrics(pair.grid, ln_g1, ln_g2),
                        }
                    )
                    if seed == curve_seed and pair.system_id in curve_ids:
                        curve_records.extend(
                            _curve_rows(method.label, seed, split_name, pair, ln_g1, ln_g2)
                        )
                if verbose:
                    print(
                        f"  [{split_name}] dense_grid seed {seed} {method.label:18s} "
                        f"{len(pairs):4d} systems {time.time() - t0:6.1f}s",
                        # Without this the dense-grid progress is invisible
                        # under redirection, and a long run looks stalled.
                        flush=True,
                    )

            # Reference row: the generator's exact curves on the same grid.
            for pair in pairs if split_params is not None else []:
                truth = _analytic_curves_on_grid(pair, split_params)
                if truth is None:
                    continue
                g1, g2 = truth
                if seed == curve_seed and pair.system_id in curve_ids:
                    curve_records.extend(
                        _curve_rows("ground_truth", seed, split_name, pair, g1, g2)
                    )
                records.append(
                    {
                        "method": "ground_truth",
                        "seed": seed,
                        "split": split_name,
                        "system_id": pair.system_id,
                        "model_name": pair.base.meta.get("model_name", ""),
                        "T_K": pair.T_K,
                        "n_context": pair.base.n_context,
                        **consistency_metrics.consistency_metrics(pair.grid, g1, g2),
                    }
                )
    return pd.DataFrame.from_records(records), pd.DataFrame.from_records(curve_records)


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
            # Column 1 is `x1` in Framing A but a c1 descriptor in Framing B,
            # where x1 is column 41. The featurizer records the index; use it.
            "context_x1": (
                float(pair.base.X_ctx[i, pair.base.meta["x_index"]])
                if i < pair.base.n_context
                else np.nan
            ),
            "context_y": float(pair.base.y_ctx[i]) if i < pair.base.n_context else np.nan,
        }
        for i in range(pair.grid.size)
    ]


def _analytic_curves_on_grid(pair, split_params) -> tuple[np.ndarray, np.ndarray] | None:
    """Exact ``ln gamma`` curves for a system on the dense grid.

    Evaluated from the generator parameters stored with the frozen split, so
    this row is noise-free and thermodynamically exact by construction. It is
    a reference, not a competitor: it shows what the consistency metrics score
    when the curve is right, which is what makes the other rows readable.
    """
    if split_params is None:
        return None
    entry = split_params.get(pair.system_id)
    if entry is None:
        return None
    return analytic_ln_gammas(entry["model_name"], entry["params"], pair.grid, pair.T_K)


def write_results(
    output_dir: Path,
    predictions: pd.DataFrame,
    consistency: pd.DataFrame,
    config: dict[str, Any],
    curves: pd.DataFrame | None = None,
) -> dict[str, Path]:
    """Write predictions, consistency scores, sampled curves and the config."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "predictions": output_dir / "predictions.parquet",
        "consistency": output_dir / "consistency.parquet",
        "config": output_dir / "config.json",
    }
    predictions.to_parquet(paths["predictions"], index=False)
    consistency.to_parquet(paths["consistency"], index=False)
    if curves is not None and not curves.empty:
        paths["curves"] = output_dir / "curves.parquet"
        curves.to_parquet(paths["curves"], index=False)
    paths["config"].write_text(json.dumps(config, indent=2, default=str))
    return paths
