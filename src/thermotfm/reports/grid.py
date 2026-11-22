"""The inference grid, as one tidy frame.

Inference is the boundary between what was measured and how it is read.
Everything upstream of that boundary costs cluster time; everything downstream
should cost seconds, so a figure can be redrawn without asking for more
inference. This module is the boundary: analysis reads :func:`load_grid` and
never walks a run directory.

The grid is **dataset x shot rule x k x context size**, three seeds, run once::

    results/eval/{dataset}_{rule}_n{n_context}/

``k`` is a task, so all its rungs sit in one run; the context size is the
directory, because a task name does not carry it.

**k = 0 belongs to no rule.** With no shots on the target system there is
nothing for a shot rule to act on, so it is run once, under ``spread``, and
attached to every rule here with ``rule_applies`` False. Re-running it per rule
would buy numbers identical by construction; borrowing it silently would let a
reader take it for a measurement the rule was part of. The column says which it
is.
"""

from __future__ import annotations

import itertools

import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.tasks.cross_system import rung_from_task

EVAL_DIR = REPO_ROOT / "results" / "eval"

#: The axes the grid was run over.
DATASETS = ("d1", "d2", "d3")
RULES = ("spread", "random", "onesided")
SIZES = (50, 100, 200, 500, 1000, 2000)

#: The rung no rule can act on, run once under this rule.
RULE_FREE_K = 0
RULE_FREE_SOURCE = "spread"


def run_name(dataset: str, rule: str, n_context: int) -> str:
    return f"{dataset}_{rule}_n{n_context}"


def available(datasets=DATASETS, rules=RULES, sizes=SIZES) -> pd.DataFrame:
    """One row per grid cell, with whether its predictions are on disk."""
    rows = []
    for ds, rule, n in itertools.product(datasets, rules, sizes):
        name = run_name(ds, rule, n)
        rows.append({
            "dataset": ds, "rule": rule, "n_context": n, "run": name,
            "present": (EVAL_DIR / name / "predictions.parquet").exists(),
        })
    return pd.DataFrame(rows)


def load_grid(
    datasets=DATASETS,
    rules=RULES,
    sizes=SIZES,
    *,
    columns: list[str] | None = None,
    require: bool = True,
    share_rule_free_k: bool = True,
) -> pd.DataFrame:
    """Every requested cell as one frame, with the grid axes as columns.

    Args:
        datasets, rules, sizes: the slice of the grid to read.
        columns: prediction columns to keep, or None for all of them.
        require: raise if a requested cell is missing, rather than skipping it.
            A grid with holes draws a curve nobody measured.
        share_rule_free_k: attach the rule-free ``k = 0`` rung to every rule,
            marked ``rule_applies`` False. Set False to see each rule's own
            runs only.

    Returns:
        The predictions with ``dataset``, ``rule``, ``n_context``, ``k`` and
        ``rule_applies`` added.

    Raises:
        FileNotFoundError: when ``require`` and a cell is absent.
    """
    have = available(datasets, rules, sizes)
    missing = have[~have["present"]]
    if require and len(missing):
        raise FileNotFoundError(
            f"{len(missing)} of {len(have)} grid cells are absent, so any "
            "figure would be drawn from a partial grid:\n "
            + "\n ".join(missing["run"])
        )

    frames = []
    for row in have[have["present"]].itertuples():
        d = pd.read_parquet(EVAL_DIR / row.run / "predictions.parquet",
                            columns=columns)
        d["dataset"], d["rule"], d["n_context"] = row.dataset, row.rule, row.n_context
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["k"] = [rung_from_task(t) for t in out["task"]]
    out["rule_applies"] = out["k"] != RULE_FREE_K

    if share_rule_free_k:
        free = out[(out["k"] == RULE_FREE_K) & (out["rule"] == RULE_FREE_SOURCE)]
        extra = [free.assign(rule=r) for r in rules if r != RULE_FREE_SOURCE]
        if extra and len(free):
            out = pd.concat([out, *extra], ignore_index=True)
    return out


def cells(grid: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, rule, k, context size): what the grid holds."""
    return (
        grid.groupby(["dataset", "rule", "k", "n_context"], as_index=False)
        .agg(n_rows=("y_true", "size"),
             n_systems=("system_id", "nunique"),
             n_methods=("method", "nunique"),
             n_seeds=("seed", "nunique"),
             rule_applies=("rule_applies", "first"))
        .sort_values(["dataset", "rule", "k", "n_context"])
        .reset_index(drop=True)
    )

def _load_many(
    kind: str,
    datasets=DATASETS,
    rules=RULES,
    sizes=SIZES,
    *,
    require: bool = True,
    share_rule_free_k: bool = True,
) -> pd.DataFrame:
    """``consistency.parquet`` or ``curves.parquet`` across grid cells.

    Both carry ``k`` as a column already -- the prediction step loops the
    rungs inside one run -- so unlike predictions there is no task name to
    parse. A cell that drew no curve (the drawn shot rule, or a dataset with
    no second coefficient) simply contributes nothing.
    """
    have = available(datasets, rules, sizes)
    frames, absent = [], []
    for row in have.itertuples():
        path = EVAL_DIR / row.run / f"{kind}.parquet"
        if not path.exists():
            absent.append(row.run)
            continue
        d = pd.read_parquet(path)
        if not len(d):
            continue
        d["dataset"], d["rule"], d["n_context"] = row.dataset, row.rule, row.n_context
        frames.append(d)
    if require and not frames:
        raise FileNotFoundError(
            f"no {kind}.parquet in any of {len(have)} requested cells, so "
            "every figure would be drawn from nothing:\n "
            + "\n ".join(absent)
        )
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["rule_applies"] = out["k"] != RULE_FREE_K
    if share_rule_free_k:
        free = out[(out["k"] == RULE_FREE_K) & (out["rule"] == RULE_FREE_SOURCE)]
        extra = [free.assign(rule=r) for r in rules if r != RULE_FREE_SOURCE]
        if extra and len(free):
            out = pd.concat([out, *extra], ignore_index=True)
    return out


def load_consistency(*args, **kwargs) -> pd.DataFrame:
    """Consistency scores across grid cells. D2 only: the couplings need a pair."""
    return _load_many("consistency", *args, **kwargs)


def load_curves(*args, **kwargs) -> pd.DataFrame:
    """Predicted curves across grid cells, with ``axis`` saying which was swept."""
    return _load_many("curves", *args, **kwargs)


def satellite(name: str, kind: str = "predictions") -> pd.DataFrame:
    """One run outside the grid, by directory name.

    The extrapolation and continued-pretraining runs are not grid cells --
    they select a different population, or score a different checkpoint -- so
    they are addressed by name rather than by axis.
    """
    path = EVAL_DIR / name / f"{kind}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} absent: run scripts/predict_extra.sbatch")
    d = pd.read_parquet(path)
    if "k" not in d and "task" in d:
        d["k"] = [rung_from_task(t) for t in d["task"]]
    d["run"] = name
    return d
