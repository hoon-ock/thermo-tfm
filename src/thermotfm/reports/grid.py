"""The inference grid, as one tidy frame.

Inference is the boundary between what was measured and how it is read.
Everything upstream of that boundary costs cluster time; everything downstream
should cost seconds, so a figure can be redrawn without asking for more
inference. This module is the boundary: analysis reads :func:`load_grid` and
never walks a run directory.

The grid is **dataset x k x context size**, three seeds, run once::

    results/eval/{dataset}_spread_n{n_context}/

``k`` is a task, so all its rungs sit in one run; the context size is the
directory, because a task name does not carry it. ``spread`` names how the k
target measurements are placed -- evenly over the mixture's own condition
range -- and is the only placement there is; it stays in the directory name
because the saved runs carry it.
"""

from __future__ import annotations

import itertools

import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.tasks.cross_system import rung_from_task

EVAL_DIR = REPO_ROOT / "results" / "eval"

#: The axes the grid was run over.
DATASETS = ("d1", "d2", "d3")
RULE = "spread"
SIZES = (50, 200, 1000, 2000)

#: The methods the paper reports. A saved run may carry others from before the
#: scope was fixed; every loader here drops them, so no table or figure can
#: pick one up.
METHODS = (
    "tabpfn", "tabicl", "causilo", "tabdpt",  # the released TFMs
    "xgboost",                                 # machine-learning baseline
    "unifac", "nrtl_fit_target",               # the two halves of practice
    "tabicl_s34",                              # a further-pretrained TabICL checkpoint
)


#: The method whose rows stand for "which systems and query points a run
#: scored". A TFM answers every system at every rung, which the two halves of
#: practice do not, so its rows carry the full query set.
PAIRING_METHOD = "tabicl"


def in_scope(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows of the methods the paper reports."""
    if "method" not in frame:
        return frame
    return frame[frame["method"].isin(METHODS)].reset_index(drop=True)


def run_name(dataset: str, n_context: int) -> str:
    return f"{dataset}_{RULE}_n{n_context}"


def available(datasets=DATASETS, sizes=SIZES) -> pd.DataFrame:
    """One row per grid cell, with whether its predictions are on disk."""
    rows = []
    for ds, n in itertools.product(datasets, sizes):
        name = run_name(ds, n)
        rows.append({
            "dataset": ds, "n_context": n, "run": name,
            "present": (EVAL_DIR / name / "predictions.parquet").exists(),
        })
    return pd.DataFrame(rows)


def load_grid(
    datasets=DATASETS,
    sizes=SIZES,
    *,
    columns: list[str] | None = None,
    require: bool = True,
) -> pd.DataFrame:
    """Every requested cell as one frame, with the grid axes as columns.

    Args:
        datasets, sizes: the slice of the grid to read.
        columns: prediction columns to keep, or None for all of them.
        require: raise if a requested cell is missing, rather than skipping it.
            A grid with holes draws a curve nobody measured.

    Returns:
        The predictions with ``dataset``, ``n_context`` and ``k`` added.

    Raises:
        FileNotFoundError: when ``require`` and a cell is absent.
    """
    have = available(datasets, sizes)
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
        d["dataset"], d["n_context"] = row.dataset, row.n_context
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    out = in_scope(pd.concat(frames, ignore_index=True))
    out["k"] = [rung_from_task(t) for t in out["task"]]
    return out


def cells(grid: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, k, context size): what the grid holds."""
    return (
        grid.groupby(["dataset", "k", "n_context"], as_index=False)
        .agg(n_rows=("y_true", "size"),
             n_systems=("system_id", "nunique"),
             n_methods=("method", "nunique"),
             n_seeds=("seed", "nunique"))
        .sort_values(["dataset", "k", "n_context"])
        .reset_index(drop=True)
    )


def load_curves(datasets=("d1",), sizes=SIZES, *, require: bool = True) -> pd.DataFrame:
    """Predicted dense-grid curves across grid cells.

    They carry ``k`` as a column already -- the prediction step loops the
    rungs inside one run. Only the binary VLE set has them: the curves need
    both activity coefficients of a mixture.
    """
    have = available(datasets, sizes)
    frames, absent = [], []
    for row in have.itertuples():
        path = EVAL_DIR / row.run / "curves.parquet"
        if not path.exists():
            absent.append(row.run)
            continue
        d = pd.read_parquet(path)
        if not len(d):
            continue
        d["dataset"], d["n_context"] = row.dataset, row.n_context
        frames.append(d)
    if require and not frames:
        raise FileNotFoundError(
            f"no curves.parquet in any of {len(have)} requested cells, so "
            "every figure would be drawn from nothing:\n "
            + "\n ".join(absent)
        )
    if not frames:
        return pd.DataFrame()
    return in_scope(pd.concat(frames, ignore_index=True))


def satellite(name: str, kind: str = "predictions") -> pd.DataFrame:
    """One run outside the grid, by directory name.

    The further-pretraining runs are not grid cells -- they score a different
    checkpoint -- so they are addressed by name rather than by axis.
    """
    path = EVAL_DIR / name / f"{kind}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} absent: run scripts/predict.sbatch")
    d = in_scope(pd.read_parquet(path))
    if "k" not in d and "task" in d:
        d["k"] = [rung_from_task(t) for t in d["task"]]
    d["run"] = name
    return d
