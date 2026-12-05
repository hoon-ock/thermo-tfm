"""Predicted curves on datasets that have no Gibbs-Duhem pair.

:func:`~thermotfm.eval.runner.run_consistency` conditions every system
*twice* -- on it and on its component-swapped twin -- because the coupling and
pure-limit metrics need ``ln gamma1(x1)`` and ``ln gamma2(x1)`` on one grid.
Two of the three datasets here have neither half of that: D2 sits at
``x1 = 0`` exactly and forbids a swapped twin outright (swapping components is
not a symmetry at infinite dilution), and neither D2 nor D3 carries a single
finite ``ln gamma2``. Every system would be dropped where the twin is looked
up.

So this draws **one curve, not two**, and computes no consistency metric --
only the question a curve answers on its own: does it pass through the
measured points, and what do ``k`` measurements of the system change? The
conditioning is the same one the paired path uses: the same
:class:`~thermotfm.tasks.cross_system.CrossSystemTask` partition and context
pool, the same :meth:`DenseGridTask.build`, the same handshake with the model
wrapper.

The axis is the reason this exists rather than a flag on the other path. A
composition curve needs a system that moves in composition; a temperature
curve needs one that moves in temperature and holds composition fixed. The two
axes therefore disqualify opposite systems, and eligibility is what differs --
not the scoring, of which there is none.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.datasets.synthetic_splits import load_split
from thermotfm.tasks.base import InsufficientRows
from thermotfm.tasks.cross_system import CrossSystemTask
from thermotfm.tasks.dense_grid import DenseGridTask
from thermotfm.utils.seeding import rng_for

#: A temperature curve needs enough span to be a curve rather than a point.
MIN_T_SPAN_K = 20.0

#: And a fixed composition, since the grid holds x1 while sweeping T.
MAX_X1_SPAN = 1e-6

#: A composition curve lives on one isotherm, so a system qualifies on what
#: *that isotherm* carries rather than on what the system carries. On D3 the
#: two differ by more than a factor of two.
MIN_ISO_ROWS = 5
MIN_ISO_X1_SPAN = 0.5

AXES = ("T", "x")


def _in_window(values: np.ndarray, fraction: float | None) -> np.ndarray:
    """Mask of rows inside the lower ``fraction`` of their own range."""
    if fraction is None:
        return np.ones(values.size, dtype=bool)
    return values <= values.min() + float(fraction) * np.ptp(values)


def eligible_systems(
    candidates: pd.DataFrame,
    task: DenseGridTask,
    axis: str,
    k: int,
    shot_fraction: float | None = None,
) -> list[str]:
    """Systems a curve on this axis can actually be drawn through, best first.

    A windowed run needs ``k`` distinct rows *inside the window*, not merely
    ``k`` rows in the system: without that check a system passes eligibility
    and then fails at build time, and the figure quietly loses a panel.
    """
    if axis not in AXES:
        raise ValueError(f"axis must be one of {AXES}, got {axis!r}")
    by = candidates.groupby(schema.SYSTEM_ID)

    if axis == "T":
        span = by[schema.T_K].agg(lambda s: float(s.max() - s.min()))
        x_span = by[schema.X1].agg(lambda s: float(s.max() - s.min()))
        ok = span[(span >= MIN_T_SPAN_K) & (by.size() > k + 2)
                  & (x_span <= MAX_X1_SPAN)].sort_values(ascending=False)
        if shot_fraction is None or k == 0:
            return [str(s) for s in ok.index]
        keep = []
        for sid in ok.index:
            v = candidates.loc[candidates[schema.SYSTEM_ID] == sid,
                               schema.T_K].to_numpy(float)
            if int(_in_window(v, shot_fraction).sum()) >= k:
                keep.append(str(sid))
        return keep

    scored = []
    for sid, g in by:
        g = g.reset_index(drop=True)
        if float(g[schema.X1].max() - g[schema.X1].min()) < MIN_ISO_X1_SPAN:
            continue
        at_T, _ = task.select_rows(g, task.pick_temperature(g))
        if at_T.size < max(MIN_ISO_ROWS, k + 1):
            continue
        iso = g.iloc[at_T]
        iso_span = float(iso[schema.X1].max() - iso[schema.X1].min())
        if iso_span < MIN_ISO_X1_SPAN:
            continue
        if (shot_fraction is not None and k > 0
                and int(_in_window(iso[schema.X1].to_numpy(float),
                                   shot_fraction).sum()) < k):
            continue
        # Widest isotherm first: a system covering 0.95 of the range shows a
        # curve across composition where one covering 0.52 shows half of one.
        scored.append((iso_span, int(at_T.size), str(sid)))
    scored.sort(reverse=True)
    return [sid for _span, _rows, sid in scored]


def run_curve_sweep(
    methods: Sequence,
    split_names: Sequence[str],
    seeds: Sequence[int],
    *,
    task: DenseGridTask,
    cross_system: CrossSystemTask,
    axis: str = "T",
    n_curve_systems: int = 6,
    verbose: bool = True,
) -> pd.DataFrame:
    """One predicted curve per (method, seed, system) on the chosen axis.

    The shot window comes from ``cross_system``, as it does on the paired
    path, so the rule cannot differ between the accuracy ladder and the curves
    drawn beside it.

    Returns:
        The curves, with ``axis`` and ``k`` as columns. Empty if no system on
        any split was eligible.
    """
    if axis not in AXES:
        raise ValueError(f"axis must be one of {AXES}, got {axis!r}")
    k = int(cross_system.k)
    rule = cross_system.shot_rule
    if rule == "random":
        raise ValueError(
            "shot_rule 'random' has no curve equivalent: the curve is drawn "
            "once per system and a drawn shot set would not be the one the "
            "ladder scored."
        )
    # The window goes on the axis the curve is *drawn* on, which is the only
    # reading that makes the figure mean anything: shots in the lower half,
    # everything above them extrapolation. `cross_system.shot_axis` answers a
    # different question -- where the accuracy ladder's shots came from -- and
    # one config serves both, so the two are deliberately independent here.
    shot_fraction = (cross_system.shot_fraction if rule == "onesided" else None)

    frames = []
    for split_name in split_names:
        df = load_split(split_name)
        base = df[~df[schema.SYSTEM_ID].str.endswith("_swapped")]
        for seed in seeds:
            pool_rng = rng_for(seed, f"task/{cross_system.stream_key}/{split_name}")
            train_ids, held_out = cross_system._partition(base, pool_rng)
            train = base[base[schema.SYSTEM_ID].isin(train_ids)]
            take = min(cross_system.n_context, len(train))
            pool = train.iloc[np.sort(
                pool_rng.choice(len(train), size=take, replace=False))]
            context = cross_system.featurizer.transform(pool)

            candidates = base[base[schema.SYSTEM_ID].isin(held_out)]
            chosen = eligible_systems(
                candidates, task, axis, k, shot_fraction)[:n_curve_systems]
            if verbose:
                print(f" [{split_name}] seed {seed}: {axis}-axis curves on "
                      f"{len(chosen)} of {len(held_out)} held-out systems, "
                      f"k = {k}", flush=True)

            for sid in chosen:
                table = candidates[
                    candidates[schema.SYSTEM_ID] == sid].reset_index(drop=True)
                child = np.random.default_rng(
                    pool_rng.bit_generator.seed_seq.spawn(1)[0])
                try:
                    inst = task.build(sid, table, child, context=context, k=k,
                                      axis=axis, shot_fraction=shot_fraction)
                except (InsufficientRows, ValueError):
                    continue
                layout = (inst.meta.get("t_index", 0), inst.meta.get("x_index", 1))
                for method in methods:
                    model = method.factory(seed)
                    try:
                        model.set_target_shots(
                            int(inst.meta.get("n_target_shots", 0)))
                        model.set_feature_layout(*layout)
                        model.set_system(inst.meta.get("comp1", ""),
                                         inst.meta.get("comp2", ""))
                        model.fit(inst.X_ctx, inst.y_ctx)
                        pred = model.predict_dist(inst.X_qry).mean
                    except Exception:  # noqa: BLE001
                        # A method that cannot serve a system is absent from
                        # that row, not fatal: UNIFAC declines most ionic
                        # liquids and the figure says so by its gap.
                        continue
                    frames.append(pd.DataFrame({
                        "method": method.label, "seed": seed,
                        "split": split_name, "system_id": sid, "k": k,
                        "axis": axis,
                        "shot_fraction": (np.nan if shot_fraction is None
                                          else float(shot_fraction)),
                        "T_K": inst.X_qry[:, layout[0]],
                        "x1": inst.X_qry[:, layout[1]],
                        "ln_gamma1": np.asarray(pred, dtype=float),
                        "n_context": int(inst.X_ctx.shape[0]),
                        "n_target_shots": int(
                            inst.meta.get("n_target_shots", 0)),
                    }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
