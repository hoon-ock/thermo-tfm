"""Curve demonstrations on the temperature axis, for D1 and D3.

    python experiments/archive/s36t_curve_demo.py --config configs/eval/s36t_d1.yaml

**Why this is a separate runner.** The composition demonstrations come out of
`run_consistency`, which conditions each system *twice* -- on it and on its
component-swapped twin -- because the Gibbs-Duhem and pure-limit metrics need
`ln gamma1(x1)` and `ln gamma2(x1)` on one grid. D1 and D3 have neither half
of that: D1 sits at x1 = 0 exactly and `d1_brouwer` forbids a swapped twin
outright ("swapping components is not a symmetry" at infinite dilution), and
neither split has a single finite `ln gamma2`. Every system would be skipped
at `twin = by_id.get(...)`.

So these are **one curve, not two**, and there is no consistency metric to
compute -- only the question the demonstrations exist to answer: does the
drawn curve go through the measured points, and what do k measurements of
the system change?

The conditioning is the pipeline's, not a re-implementation: the same
`CrossSystemTask` partition and context pool, the same
`DenseGridTask.build` (with `axis="T"`), and the same
`set_feature_layout` / `set_target_shots` / `set_system` handshake that
`run_consistency` performs. Branching `run_consistency` itself would have put
a second path through a function whose outputs are committed across five
steps; this touches none of them.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.datasets.synthetic_splits import load_split
from thermotfm.eval.runner import Method
from thermotfm.models.registry import build_method
from thermotfm.tasks.cross_system import CrossSystemTask
from thermotfm.tasks.base import InsufficientRows
from thermotfm.tasks.dense_grid import DenseGridTask
from thermotfm.tasks.featurize import CrossSystemFeaturizer
from thermotfm.utils.seeding import rng_for

EVAL_DIR = REPO_ROOT / "results" / "eval"

#: A system needs enough of a temperature span for a curve to mean anything.
MIN_T_SPAN_K = 20.0

#: And a fixed composition, since the grid holds x1 while sweeping T.
MAX_X1_SPAN = 1e-6

#: On the composition axis the curve lives on one isotherm, so a system
#: qualifies on what that isotherm carries, not on what the system carries.
#: D3 is the only split this applies to -- D1 has a single composition in all
#: 20,870 of its rows, so a composition curve there is undefined rather than
#: merely unavailable.
MIN_ISO_ROWS = 5
MIN_ISO_X1_SPAN = 0.5


def _load_config(path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_inference", REPO_ROOT / "experiments" / "run_inference.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.load_config(path)


def _in_window(values: np.ndarray, fraction: float | None) -> np.ndarray:
    """Mask of rows inside the lower ``fraction`` of their own range."""
    if fraction is None:
        return np.ones(values.size, dtype=bool)
    return values <= values.min() + float(fraction) * np.ptp(values)


def _eligible(cand: pd.DataFrame, task: DenseGridTask, axis: str, k: int,
              shot_fraction: float | None = None) -> list[str]:
    """Systems a curve on this axis can actually be drawn through.

    The two axes disqualify opposite things. A temperature curve holds x1
    fixed, so a system that moves in composition is out. A composition curve
    lives on one isotherm, so a system is judged on the rows *that isotherm*
    carries -- which is why eligibility is evaluated through the task's own
    `pick_temperature` and `select_rows` rather than on the whole system: on
    D3 the two differ by more than a factor of two.
    """
    span = cand.groupby(schema.SYSTEM_ID)[schema.T_K].agg(
        lambda s: float(s.max() - s.min()))
    size = cand.groupby(schema.SYSTEM_ID).size()
    if axis == "T":
        x_span = cand.groupby(schema.SYSTEM_ID)[schema.X1].agg(
            lambda s: float(s.max() - s.min()))
        ok = span[(span >= MIN_T_SPAN_K) & (size > k + 2)
                  & (x_span <= MAX_X1_SPAN)].sort_values(ascending=False)
        if shot_fraction is None or k == 0:
            return list(ok.index)
        # A windowed run needs k distinct rows inside the window, not just
        # k rows in the system.
        keep = []
        for sid in ok.index:
            v = cand[cand[schema.SYSTEM_ID] == sid][schema.T_K].to_numpy(float)
            if int(_in_window(v, shot_fraction).sum()) >= k:
                keep.append(str(sid))
        return keep

    scored = []
    for sid, g in cand.groupby(schema.SYSTEM_ID):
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
        if (shot_fraction is not None and k > 0 and int(_in_window(
                iso[schema.X1].to_numpy(float), shot_fraction).sum()) < k):
            continue
        # Widest isotherm first: the point of the figure is a curve across
        # composition, and a system covering 0.95 of the range shows one
        # where a system covering 0.52 shows half of one.
        scored.append((iso_span, int(at_T.size), str(sid)))
    scored.sort(reverse=True)
    return [sid for _span, _n, sid in scored]


def run(cfg, k: int, n_systems: int, axis: str = "T",
        shot_fraction: float | None = None) -> pd.DataFrame:
    split_name = cfg.splits[0]
    df = load_split(split_name)
    grid_cfg = dict(cfg.dense_grid.to_dict()) if cfg.dense_grid else {}
    for drop in ("framing_b", "n_curve_systems", "curve_seed", "shot_x_range"):
        grid_cfg.pop(drop, None)
    grid_cfg["featurizer"] = CrossSystemFeaturizer()
    task = DenseGridTask(**grid_cfg)
    cross = CrossSystemTask(**(cfg.to_dict().get("cross_system_context") or {}))
    methods = [Method(*build_method(dict(m))) for m in cfg.methods]

    rows = []
    for seed in cfg.seeds:
        pool_rng = rng_for(seed, f"task/{cross.stream_key}/{split_name}")
        base = df[~df[schema.SYSTEM_ID].str.endswith("_swapped")]
        train_ids, held_out = cross._partition(base, pool_rng)
        train = base[base[schema.SYSTEM_ID].isin(train_ids)]
        take = min(cross.n_context, len(train))
        pool = train.iloc[np.sort(
            pool_rng.choice(len(train), size=take, replace=False))]
        context = cross.featurizer.transform(pool)

        cand = base[base[schema.SYSTEM_ID].isin(held_out)]
        chosen = _eligible(cand, task, axis, k, shot_fraction)[:n_systems]

        for sid in chosen:
            table = cand[cand[schema.SYSTEM_ID] == sid].reset_index(drop=True)
            child = np.random.default_rng(pool_rng.bit_generator.seed_seq.spawn(1)[0])
            try:
                inst = task.build(sid, table, child, context=context, k=k,
                                  axis=axis, shot_fraction=shot_fraction)
            except (InsufficientRows, ValueError):
                continue
            layout = (inst.meta.get("t_index", 0), inst.meta.get("x_index", 1))
            for method in methods:
                model = method.factory(seed)
                try:
                    model.set_target_shots(int(inst.meta.get("n_target_shots", 0)))
                    model.set_feature_layout(*layout)
                    model.set_system(inst.meta.get("comp1", ""),
                                     inst.meta.get("comp2", ""))
                    model.fit(inst.X_ctx, inst.y_ctx)
                    pred = model.predict_dist(inst.X_qry).mean
                except Exception:  # noqa: BLE001
                    # A method that cannot serve a system is absent from that
                    # row, not fatal -- UNIFAC declines most ionic liquids.
                    continue
                qry = inst.X_qry
                rows.append(pd.DataFrame({
                    "method": method.label, "seed": seed, "split": split_name,
                    "system_id": sid, "k": k,
                    "axis": axis,
                    "shot_fraction": (float("nan") if shot_fraction is None
                                      else float(shot_fraction)),
                    "T_K": qry[:, layout[0]], "x1": qry[:, layout[1]],
                    "ln_gamma1": np.asarray(pred, dtype=float),
                    "n_context": int(inst.X_ctx.shape[0]),
                    "n_target_shots": int(inst.meta.get("n_target_shots", 0)),
                }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--context-k", type=int, default=0)
    ap.add_argument("--n-systems", type=int, default=6)
    ap.add_argument("--shot-fraction", type=float, default=None,
                    help="confine the k shots to the lower fraction of each "
                         "system's own range on the swept axis, making "
                         "everything above it extrapolation (0.5 = the "
                         "cooler, or leaner, half)")
    ap.add_argument("--axis", choices=("T", "x"), default="T",
                    help="T sweeps temperature at fixed composition (D1, D3); "
                         "x sweeps composition on one isotherm (D3 only -- "
                         "D1 has a single composition in every row)")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    cfg = _load_config(REPO_ROOT / args.config)
    curves = run(cfg, args.context_k, args.n_systems, axis=args.axis,
                 shot_fraction=args.shot_fraction)
    if curves.empty:
        raise SystemExit("no curves produced; every system was skipped")

    run_name = args.run_name or f"{cfg.run_name}_k{args.context_k}"
    out = EVAL_DIR / run_name
    out.mkdir(parents=True, exist_ok=True)
    curves.to_parquet(out / "curves.parquet", index=False)
    (out / "config.json").write_text(json.dumps(
        {"run_name": run_name, "config": args.config, "k": args.context_k,
         "n_systems": args.n_systems, "axis": args.axis,
         "shot_fraction": args.shot_fraction}, indent=2))
    print(f"wrote {len(curves):,} curve rows for "
          f"{curves['system_id'].nunique()} systems to {out}")


if __name__ == "__main__":
    main()
