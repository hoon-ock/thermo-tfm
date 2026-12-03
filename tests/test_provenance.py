"""The guard that ties a committed table to the results it was built from.

Written after the failure it exists for (2026-12-03): the `s36_*` tables
were computed on 2026-11-11, the runs underneath them were regenerated on
2026-11-22, and nothing in the repository held both facts at once, so they
disagreed for eleven days without a single check firing.
"""

from __future__ import annotations

import pandas as pd
import pytest

from thermotfm.reports import provenance


def _run(root, name: str, rows: int, salt: str = "") -> None:
    """A run directory with a prediction file of a given content."""
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"method": [f"m{i}{salt}" for i in range(rows)],
                          "pred_mean": list(range(rows))})
    frame.to_parquet(d / provenance.ARTIFACT)


def test_a_fingerprint_names_every_run_and_notices_an_absent_one(tmp_path):
    _run(tmp_path, "a", 3)
    got = provenance.fingerprint(["a", "b"], eval_dir=tmp_path)
    assert list(got["run"]) == ["a", "b"]
    assert list(got["present"]) == [True, False]
    assert got.loc[got.run == "a", "n_rows"].iloc[0] == 3


def test_the_first_run_writes_a_baseline_rather_than_refusing(tmp_path):
    """There is nothing to compare against yet, and refusing would make the
    guard impossible to adopt."""
    _run(tmp_path, "a", 3)
    stamp = provenance.check("x", ["a"], eval_dir=tmp_path, table_dir=tmp_path)
    provenance.write("x", stamp, table_dir=tmp_path)
    assert provenance.path_for("x", table_dir=tmp_path).exists()


def test_unchanged_results_pass(tmp_path):
    _run(tmp_path, "a", 3)
    provenance.write("x", provenance.check("x", ["a"], eval_dir=tmp_path,
                                           table_dir=tmp_path),
                     table_dir=tmp_path)
    again = provenance.check("x", ["a"], eval_dir=tmp_path, table_dir=tmp_path)
    assert len(again) == 1


def test_a_rewritten_run_refuses_and_names_itself(tmp_path):
    """The failure this was built for: same shape, different content."""
    _run(tmp_path, "a", 3)
    _run(tmp_path, "b", 3)
    provenance.write("x", provenance.check("x", ["a", "b"], eval_dir=tmp_path,
                                           table_dir=tmp_path),
                     table_dir=tmp_path)
    _run(tmp_path, "b", 3, salt="!")        # re-run: same rows, new values
    with pytest.raises(provenance.ProvenanceChanged) as excinfo:
        provenance.check("x", ["a", "b"], eval_dir=tmp_path,
                         table_dir=tmp_path)
    message = str(excinfo.value)
    assert "b" in message
    assert "--refresh-provenance" in message


def test_a_run_that_grew_refuses(tmp_path):
    _run(tmp_path, "a", 3)
    provenance.write("x", provenance.check("x", ["a"], eval_dir=tmp_path,
                                           table_dir=tmp_path),
                     table_dir=tmp_path)
    _run(tmp_path, "a", 9)
    with pytest.raises(provenance.ProvenanceChanged):
        provenance.check("x", ["a"], eval_dir=tmp_path, table_dir=tmp_path)


def test_a_disappeared_run_refuses(tmp_path):
    _run(tmp_path, "a", 3)
    provenance.write("x", provenance.check("x", ["a"], eval_dir=tmp_path,
                                           table_dir=tmp_path),
                     table_dir=tmp_path)
    (tmp_path / "a" / provenance.ARTIFACT).unlink()
    with pytest.raises(provenance.ProvenanceChanged):
        provenance.check("x", ["a"], eval_dir=tmp_path, table_dir=tmp_path)


def test_refresh_is_what_lets_a_deliberate_rerun_through(tmp_path):
    """Re-running results is normal. Doing it without saying so is not."""
    _run(tmp_path, "a", 3)
    provenance.write("x", provenance.check("x", ["a"], eval_dir=tmp_path,
                                           table_dir=tmp_path),
                     table_dir=tmp_path)
    _run(tmp_path, "a", 3, salt="!")
    stamp = provenance.check("x", ["a"], eval_dir=tmp_path,
                             table_dir=tmp_path, refresh=True)
    provenance.write("x", stamp, table_dir=tmp_path)
    # And the new state is now the one that must hold.
    provenance.check("x", ["a"], eval_dir=tmp_path, table_dir=tmp_path)


def test_a_copied_file_does_not_cry_wolf(tmp_path):
    """`written` is recorded and deliberately not compared.

    Every rsync between the cluster and a laptop gives the files new mtimes
    without changing a byte. A guard that fired on that would be switched
    off within a week, which is worse than not having one.
    """
    import os
    _run(tmp_path, "a", 3)
    provenance.write("x", provenance.check("x", ["a"], eval_dir=tmp_path,
                                           table_dir=tmp_path),
                     table_dir=tmp_path)
    path = tmp_path / "a" / provenance.ARTIFACT
    os.utime(path, (0, 0))
    provenance.check("x", ["a"], eval_dir=tmp_path, table_dir=tmp_path)
    assert "written" not in provenance.COMPARED


def test_the_report_that_motivated_this_calls_the_guard():
    """`report_learning_curves.py` must check before it writes, not after."""
    import pathlib
    src = pathlib.Path(__file__).resolve().parents[1] / "experiments"
    text = (src / "report_learning_curves.py").read_text()
    assert "provenance.check(" in text
    assert "--refresh-provenance" in text
    # Inside `main`, and before the first table is written. Searching the
    # whole file would match the word in a docstring near the top.
    body = text[text.index("def main("):]
    assert body.index("provenance.check(") < body.index("_unavailable.csv")
