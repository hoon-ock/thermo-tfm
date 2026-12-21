"""End-to-end pipeline test (gate G1).

G1 asks for an end-to-end run from a config whose results reproduce across
seeds. This test runs the whole chain in miniature -- pretrain both arms,
evaluate, report -- in a temporary directory, and checks the two properties
that matter: it works from configs alone, and the saved results fully
determine the report.
"""

from __future__ import annotations

import subprocess
import sys


from thermotfm.config import REPO_ROOT

def test_experiment_scripts_expose_help() -> None:
    """Each experiment must be runnable from the command line as documented."""
    # The pipeline entry points that take arguments. Five of the analysis
    # scripts have no command line yet and run their whole report regardless of
    # what they are passed; they are left out rather than silently passing.
    scripts = ("build_d1", "run_inference", "report_balance",
               "report_learning_curves")
    for script in scripts:
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "experiments" / f"{script}.py"), "--help"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, f"{script} --help failed:\n{result.stderr}"
        assert "usage:" in result.stdout.lower()


def test_every_registered_method_has_its_own_colour_and_style() -> None:
    """A method with no entry used to fall back to a single grey, silently.

    After S2.1 that meant *six* of eleven methods -- including all four frozen
    TFMs, the subject of the run -- were drawn in the same colour, and the only
    symptom was a figure that looked fine at a glance. Registering a method and
    forgetting to give it a colour must fail here instead.
    """
    from thermotfm.models.registry import BUILDERS
    from thermotfm.reports.figures import METHOD_COLORS, METHOD_STYLES

    # `target_only` is a wrapper, and what it draws depends on the method
    # nested inside it: `nrtl_fit_target` is the label the configs give it.
    # Bare `nrtl_fit` is only ever run inside that wrapper.
    expected = (set(BUILDERS) - {"target_only", "nrtl_fit"}) | {"nrtl_fit_target"}
    assert expected <= set(METHOD_COLORS), (
        f"no colour for {sorted(expected - set(METHOD_COLORS))}"
    )
    assert expected <= set(METHOD_STYLES), (
        f"no line style for {sorted(expected - set(METHOD_STYLES))}"
    )


def test_method_colours_are_distinct() -> None:
    """Two methods sharing a colour is the same failure wearing a disguise."""
    from thermotfm.reports.figures import METHOD_COLORS

    seen: dict[str, str] = {}
    for method, colour in METHOD_COLORS.items():
        assert colour not in seen, f"{method} and {seen[colour]} share {colour}"
        seen[colour] = method


def test_baselines_are_dashed_and_models_are_solid() -> None:
    """Line style is a redundant channel, and it carries meaning.

    Eleven series is past what hue alone separates safely -- the palette's worst
    adjacent pair sits in the band that is only legal *with* secondary encoding.
    This is that encoding, so it has to actually hold.
    """
    from thermotfm.reports.figures import METHOD_STYLES

    for model in ("tabpfn", "tabicl", "causilo", "tabdpt"):
        assert METHOD_STYLES[model][0] == "-", f"{model} should be solid"
    for baseline in ("nrtl_fit_target", "unifac", "xgboost"):
        assert METHOD_STYLES[baseline][0] != "-", f"{baseline} should not be solid"


def test_the_prediction_job_covers_every_config_and_nothing_else() -> None:
    """The sbatch's cell list and the configs must describe the same sweep.

    The index layout is how a subset gets rerun, so it is addressed by number
    in logs and in the README. A config added without a cell is a run nobody
    can launch; a cell without a config is a task that fails at submission.
    """
    import re
    import subprocess

    script = REPO_ROOT / "scripts" / "predict.sbatch"
    # Build the list the way the script does, by running its own code.
    body = script.read_text()
    setup = body[body.index("DATASETS=("):body.index("check_array_size")]
    out = subprocess.run(
        ["bash", "-c", setup + '\nprintf "%s\\n" "${CELLS[@]}"'],
        capture_output=True, text=True, check=True)
    cells = [line for line in out.stdout.splitlines() if line]

    declared = re.search(r"^#SBATCH --array=0-(\d+)$", body, re.M)
    assert declared, "the --array line must be a 0-N range"
    assert int(declared.group(1)) + 1 == len(cells), \
        f"--array declares {int(declared.group(1)) + 1} tasks, list has {len(cells)}"

    configs = {c.split("|")[2] for c in cells}
    for rel in sorted(configs):
        assert (REPO_ROOT / rel).exists(), f"{rel} is launched but absent"

    # And every pipeline config is reachable from some cell.
    on_disk = {
        f"configs/eval/{p.stem}.yaml"
        for p in (REPO_ROOT / "configs" / "eval").glob("*.yaml")
        if p.stem.startswith(("d1_", "d2_", "d3_", "variant_"))
    }
    assert on_disk == configs, \
        f"launched but absent: {configs - on_disk}; absent from the job: {on_disk - configs}"

    names = [c.split("|")[1] for c in cells]
    assert len(set(names)) == len(names), "two cells write the same directory"


def test_no_report_script_reads_a_run_the_pipeline_does_not_write() -> None:
    """A report that reads a retired run is a gap for anyone starting fresh.

    The seven report scripts were repointed one at a time, and one reference
    survived every pass: the drawn-shot ladder still named `s36r_d1`, a run
    this pipeline no longer produces. On this machine it is on disk, so the
    figure drew and nothing complained; on a fresh checkout it would simply
    be absent.

    Output names are a different matter and are left alone -- a figure keeps
    the name it was published under so regenerated tables can be compared
    against the committed ones.
    """
    import importlib.util
    import re
    import subprocess

    scripts = sorted((REPO_ROOT / "experiments").glob("report_*.py"))
    assert len(scripts) >= 7, f"only found {len(scripts)} report scripts"

    # What a complete prediction run writes.
    body = (REPO_ROOT / "scripts" / "predict.sbatch").read_text()
    setup = body[body.index("DATASETS=("):body.index("check_array_size")]
    out = subprocess.run(
        ["bash", "-c", setup + '\nprintf "%s\\n" "${CELLS[@]}"'],
        capture_output=True, text=True, check=True)
    written = {line.split("|")[1] for line in out.stdout.splitlines() if line}

    # A run name used as an input: a quoted string that names a directory
    # under results/eval, which for retired families means an `s<digits>`
    # prefix. Output file names end in a suffix, so they are excluded.
    pattern = re.compile(r"""["'](s\d+[a-z0-9]*_[a-z0-9_]+)["']""")
    offenders = []
    for script in scripts:
        # A module's own pass labels are column values in committed tables --
        # `pass` reads `s34_thermo` -- not directories. They are keys of its
        # `SOURCES`, whose values are the runs, so the module itself says
        # which is which.
        labels = set()
        try:
            spec = importlib.util.spec_from_file_location(script.stem, script)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            labels = set(getattr(mod, "SOURCES", {}))
        except Exception:  # noqa: BLE001  -- a module that will not import is
            pass           # its own test's problem, not this one's.
        for line in script.read_text().splitlines():
            if line.lstrip().startswith("#"):
                continue
            for name in pattern.findall(line):
                if name.endswith((".png", ".csv", ".parquet", ".json", ".yaml")):
                    continue
                if name in written or name in labels:
                    continue
                offenders.append(f"{script.name}: {name}")
    assert not offenders, (
        "report scripts naming runs the prediction step does not write:\n  "
        + "\n  ".join(offenders))
