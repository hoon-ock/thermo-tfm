"""Config resolution and the staleness check that guards a re-run."""


def test_a_finished_run_under_an_older_config_is_not_current(tmp_path):
    """"Already complete" has to mean complete under *this* config.

    The run that exposed this skipped eight D1 cells after a curve axis was
    added to their config: each had a finished `config.json`, each reported
    success, and none of them drew a curve. Presence of the record is not the
    question -- whether the fields that decide what gets written still agree
    is.
    """
    import json

    from thermotfm.config import WRITES_DEPEND_ON, run_is_current

    cfg = {
        "methods": [{"type": "unifac", "name": "unifac"}],
        "tasks": [{"type": "cross_system", "k": 2}],
        "dense_grid": {"axis": ["T"], "n_grid": 201},
        "cross_system_context": {"k": [0, 2], "n_context": 1000},
        "seeds": [0, 1, 2], "splits": ["d1_brouwer"],
        "max_systems": None, "max_systems_consistency": 40,
        # Not a field writes depend on, so a change here must not force a
        # re-run: it is the sort of bookkeeping every run records.
        "elapsed_seconds": 12.5,
    }
    run = tmp_path / "a_run"
    run.mkdir()

    current, why = run_is_current(run, cfg)
    assert not current and "never finished" in why

    (run / "config.json").write_text(json.dumps(cfg))
    current, why = run_is_current(run, cfg)
    assert current, why

    moved = dict(cfg, elapsed_seconds=99.0)
    assert run_is_current(run, moved)[0], "a non-writing field forced a re-run"

    # Every field that decides what gets written must be noticed.
    for field in WRITES_DEPEND_ON:
        changed = dict(cfg)
        changed[field] = "something else"
        current, why = run_is_current(run, changed)
        assert not current, f"a change to {field} went unnoticed"
        assert field in why

    (run / "config.json").write_text("{not json")
    assert not run_is_current(run, cfg)[0]
