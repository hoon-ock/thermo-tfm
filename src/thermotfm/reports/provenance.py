"""Tie a committed table to the prediction files it was built from.

The gap this closes, found on 2026-12-03: the `s36_*` tables were written on
2026-11-11, the runs underneath them were regenerated on 2026-11-22, and
nothing noticed for eleven days. The report scripts' own guards did not
catch it and could not — they refuse a *missing* pass and an *unpaired* one,
both of which are properties of the results alone. Whether the results are
still the ones a committed table was computed from is a question about two
things at once, and nothing was holding both.

So each report writes `reports/tables/<prefix>_provenance.csv` beside its
tables: one row per run directory it read, with the size, row count and
SHA-256 of the prediction file. On the next run the same digests are
recomputed and compared, and a difference **refuses**.

**Refusing is the point, and so is the escape hatch.** Results are
legitimately re-run, and when they are the tables must be rewritten from
them — that is the normal path, not an exception. It just has to be asked
for, because the failure being prevented is the one where nobody asked.

    python experiments/report_learning_curves.py --refresh-provenance

A baseline is written the first time, when no provenance file exists yet; it
cannot be reconstructed for tables already committed, because the results
they came from are gone.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from thermotfm.config import REPO_ROOT

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"

#: The file in a run directory whose content defines the run. The rest --
#: `consistency.parquet`, `curves.parquet` -- are computed from the same
#: inference pass, so one digest is enough to say the pass changed.
ARTIFACT = "predictions.parquet"

#: Columns compared. `written` is recorded for the human reading the diff
#: and is deliberately **not** compared: a file copied between machines gets
#: a new mtime without changing, which would make the guard cry wolf on
#: every rsync.
COMPARED = ("n_bytes", "n_rows", "sha256")


class ProvenanceChanged(RuntimeError):
    """The results moved under a committed table. Refuse, do not rewrite."""


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(runs: Iterable[str], *, eval_dir: Path | None = None
                ) -> pd.DataFrame:
    """One row per run directory: what its prediction file is, right now."""
    root = eval_dir or EVAL_DIR
    rows = []
    for run in sorted(set(runs)):
        path = root / run / ARTIFACT
        if not path.exists():
            rows.append({"run": run, "present": False, "n_bytes": -1,
                         "n_rows": -1, "sha256": "", "written": ""})
            continue
        stat = path.stat()
        rows.append({
            "run": run,
            "present": True,
            "n_bytes": int(stat.st_size),
            "n_rows": int(pd.read_parquet(path, columns=["method"]).shape[0]),
            "sha256": _digest(path),
            "written": pd.Timestamp(stat.st_mtime, unit="s").isoformat(),
        })
    # Explicit columns so an empty fingerprint still has a shape. A caller
    # that reports `stamp["present"].sum()` should not need to know whether
    # any run was found.
    return pd.DataFrame(rows, columns=["run", "present", "n_bytes",
                                       "n_rows", "sha256", "written"])


def path_for(prefix: str, *, table_dir: Path | None = None) -> Path:
    return (table_dir or TABLE_DIR) / f"{prefix}_provenance.csv"


def _diff(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Runs that are not the same file they were, with both sides shown."""
    joined = old.merge(new, on="run", how="outer", suffixes=("_recorded", "_now"))
    changed = pd.Series(False, index=joined.index)
    for column in COMPARED:
        a, b = joined.get(f"{column}_recorded"), joined.get(f"{column}_now")
        if a is None or b is None:
            continue
        changed |= (a.fillna("") != b.fillna("")) if a.dtype == object \
            else (a.fillna(-1) != b.fillna(-1))
    return joined[changed]


def check(prefix: str, runs: Iterable[str], *, refresh: bool = False,
          eval_dir: Path | None = None, table_dir: Path | None = None
          ) -> pd.DataFrame:
    """Compare the runs against what this prefix's tables were built from.

    Returns the current fingerprint, which the caller writes beside its
    tables. Raises :class:`ProvenanceChanged` when a run has moved and
    `refresh` was not asked for.
    """
    now = fingerprint(runs, eval_dir=eval_dir)
    record = path_for(prefix, table_dir=table_dir)
    if not record.exists() or refresh:
        return now
    try:
        before = pd.read_csv(record).fillna("")
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        # A truncated record is not evidence of drift, and refusing on one
        # would leave no way back except deleting it by hand.
        return now
    if "run" not in before.columns:
        return now
    drift = _diff(before, now)
    if not len(drift):
        return now
    shown = drift[["run"] + [f"{c}_{s}" for c in ("n_rows", "sha256")
                             for s in ("recorded", "now")]].copy()
    for column in ("sha256_recorded", "sha256_now"):
        if column in shown:
            shown[column] = shown[column].astype(str).str[:12]
    try:
        named = record.relative_to(REPO_ROOT)
    except ValueError:          # a record outside the repo, as in the tests
        named = record
    raise ProvenanceChanged(
        f"{len(drift)} of {len(now)} runs are not the files "
        f"`{named}` was written from, so the tables "
        "this would overwrite describe results that no longer exist.\n\n"
        + shown.to_string(index=False)
        + "\n\nIf the results were re-run on purpose, say so and the tables "
          "will be rewritten from them:\n    --refresh-provenance\n"
          "Otherwise the results on this machine are not the record — "
          "restore them before trusting anything built here."
    )


def write(prefix: str, table: pd.DataFrame, *, table_dir: Path | None = None
          ) -> Path:
    out = path_for(prefix, table_dir=table_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    return out
