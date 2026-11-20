"""The inference grid, as one tidy frame.

Inference is the boundary between what was measured and how it is read.
Everything upstream of that boundary costs cluster time; everything downstream
should cost seconds, so a figure can be redrawn without asking for more
inference. This module is the boundary: analysis reads :func:`load_grid` and
never walks a run directory.

The grid is **dataset x shot rule x k x context size**, three seeds, run once::

    results/eval/grid_{dataset}_{rule}_n{n_context}/predictions.parquet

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
SIZES = (50, 200, 1000, 2000)

#: The rung no rule can act on, run once under this rule.
RULE_FREE_K = 0
RULE_FREE_SOURCE = "spread"


def run_name(dataset: str, rule: str, n_context: int) -> str:
    return f"grid_{dataset}_{rule}_n{n_context}"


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
