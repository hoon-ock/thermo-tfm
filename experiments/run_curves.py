"""Predict whole curves on a dense composition grid, at every rung in one run.

    python experiments/run_curves.py --config configs/eval/curves_d2_spread.yaml

The other inference driver asks a model about compositions where a measurement
exists. This one asks about compositions where none does: ``x1`` swept from
0.005 to 0.995 at one temperature per mixture, so the model has to produce a
whole curve rather than a scatter of points.

**That is a different question, and only it can answer three of the metric
families.** Gibbs-Duhem is a derivative, the area test is an integral, and the
bubble point needs both coefficients everywhere -- none survives a median of 21
measurements scattered unevenly across a mixture's range. The curve carries no
target column, because at those compositions there is nothing measured to
compare against; what the consistency metrics check is whether the model's own
two coefficients agree with each other.

**Every rung in one run.** The dense-grid path builds a single
:class:`CrossSystemTask`, so a run used to mean one ``k`` and the rung lived in
the run name -- which is why the curve families parse names to recover it.
``cross_system_context.k`` takes a list here, the rungs are looped, and ``k``
becomes a column. The artifact then describes itself.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from thermotfm.config import REPO_ROOT, load_config
from thermotfm.eval.runner import Method, run_consistency, write_results
from thermotfm.models.registry import build_method
from thermotfm.tasks.cross_system import CrossSystemTask
from thermotfm.tasks.dense_grid import DenseGridTask
from thermotfm.tasks.featurize import CrossSystemFeaturizer

RESULTS = Path(REPO_ROOT) / "results" / "eval"

#: Method types whose weights `--model-path` replaces. Same list as the
#: prediction driver, so a checkpoint reaches the same methods on both paths.
MODEL_PATH_TYPES = ("tabicl",)


#: How a shot rule reaches the dense grid. The grid picks its shots itself --
#: `CrossSystemTask._pick_shots` is never called on this path -- so a rule set
#: on the task would be recorded in the run and then do nothing. It is
#: translated into the grid's own knob instead, and a rule with no translation
#: is refused rather than quietly served as `spread`.
def _shot_knobs(context: dict) -> dict:
    rule = str(context.get("shot_rule", "spread"))
    if rule == "spread":
        return {}
    if rule == "onesided":
        return {"shot_fraction": float(context.get("shot_fraction", 0.5))}
    raise SystemExit(
        f"shot_rule {rule!r} has no dense-grid equivalent. The grid draws its "
        "shots with a spread picker and takes only a one-sided window; there "
        "is no random option on this path, and running anyway would record "
        f"{rule!r} in the config while producing spread shots."
    )


def _rungs(block: dict) -> list[int]:
    """``k`` as a list, however the config spells it."""
    k = block.get("k", 0)
    return [int(k)] if isinstance(k, (int, float)) else [int(v) for v in k]


def run(cfg, run_name: str, *, device: str | None = None,
        max_systems: int | None = None,
        seeds: list[int] | None = None,
        n_context: int | None = None,
        model_path: str | None = None) -> dict[str, Path]:
    data = cfg.to_dict()
    methods_spec = [dict(m) for m in data["methods"]]
    if model_path is not None:
        ckpt = Path(model_path)
        if not ckpt.exists():
            raise SystemExit(f"--model-path {ckpt} does not exist")
        matched = 0
        for spec in methods_spec:
            if str(spec.get("type")) in MODEL_PATH_TYPES:
                spec["model_path"] = str(ckpt)
                matched += 1
        if not matched:
            raise SystemExit(
                f"--model-path was given but no method in {run_name} has type "
                f"in {list(MODEL_PATH_TYPES)}, so the checkpoint would have "
                "been ignored and the released weights scored instead."
            )
        print(f"--model-path applied to {matched} method(s): {ckpt}")
    if device is not None:
        moved = 0
        for spec in methods_spec:
            if "device" in spec:
                spec["device"] = device
                moved += 1
        if not moved:
            raise SystemExit(f"--device {device} given but no method takes one")
        print(f"--device applied to {moved} method(s): {device}")
    methods = [Method(*build_method(dict(m))) for m in methods_spec]

    grid_cfg = dict(data.get("dense_grid") or {})
    if not grid_cfg:
        raise SystemExit(f"{run_name}: no `dense_grid` block, so there is "
                         "nothing for this driver to do")
    grid_cfg.pop("framing_b", None)
    grid_cfg.pop("n_context", None)
    # Retention knobs belong to `run_consistency`, not to the task that builds
    # the grid, so they come out before the task is constructed.
    keep = {k: grid_cfg.pop(k) for k in ("n_curve_systems", "curve_seed",
                                         "shot_x_range") if k in grid_cfg}
    if keep.get("shot_x_range") is not None:
        lo, hi = keep["shot_x_range"]
        keep["shot_x_range"] = (float(lo), float(hi))
    grid_cfg["featurizer"] = CrossSystemFeaturizer()

    context = dict(data.get("cross_system_context") or {})
    if n_context is not None:
        context["n_context"] = int(n_context)
    rungs = _rungs(context)
    keep.update(_shot_knobs(context))
    splits = list(data["splits"])
    seeds = list(data["seeds"]) if seeds is None else list(seeds)
    print(f"curves [{run_name}]: {len(methods)} methods x {len(rungs)} rungs "
          f"x {len(seeds)} seeds on {', '.join(splits)}")

    scores, curves = [], []
    for k in rungs:
        print(f"\n== k = {k} ==")
        cross = CrossSystemTask(**{**context, "k": k})
        s, c = run_consistency(
            methods, splits, seeds,
            task=DenseGridTask(**grid_cfg),
            max_systems=max_systems,
            cross_system=cross,
            **keep,
        )
        # The rung is a column, not a filename. Nothing downstream should have
        # to parse a directory name to know what it is reading.
        for frame in (s, c):
            if len(frame):
                frame["k"] = k
        scores.append(s)
        curves.append(c)

    consistency = pd.concat(scores, ignore_index=True) if scores else pd.DataFrame()
    curve = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    resolved = {**data, "run_name": run_name, "methods": methods_spec,
                "seeds": seeds,
                "cross_system_context": {**context, "k": rungs}}
    paths = write_results(RESULTS / run_name, pd.DataFrame(), consistency,
                          resolved, curves=curve)
    print(f"\nwrote {len(consistency):,} consistency rows and {len(curve):,} "
          f"curve rows to {RESULTS / run_name}")
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--device", default=None,
                    help="move every method that takes one onto this device")
    ap.add_argument("--model-path", default=None,
                    help="checkpoint for the tabicl-typed methods. A "
                         "checkpoint is the model trained with one seed, so a "
                         "run that passes this must pass one --seeds.")
    ap.add_argument("--n-context", type=int, default=None,
                    help="override `cross_system_context.n_context`. One run "
                         "per size, because a task name does not carry it.")
    ap.add_argument("--max-systems", type=int, default=None,
                    help="cap the systems scored; for smoke tests only")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="override the config's seed list; for smoke tests only")
    args = ap.parse_args(argv)

    if args.model_path is not None and (args.seeds is None or len(args.seeds) != 1):
        raise SystemExit(
            "--model-path needs exactly one --seeds value: a checkpoint is the "
            "model trained with that seed, so looping seeds inside one run "
            "would score three seeds against one set of weights."
        )
    cfg = load_config(Path(args.config))
    name = args.run_name or str(cfg.to_dict().get("run_name") or Path(args.config).stem)
    done = RESULTS / name / "config.json"
    if done.exists():
        existing = json.loads(done.read_text()).get("run_name")
        print(f"{name} already complete ({existing}); delete it to redo")
        return
    run(cfg, name, device=args.device, max_systems=args.max_systems,
        seeds=args.seeds, n_context=args.n_context,
        model_path=args.model_path)


if __name__ == "__main__":
    main()
