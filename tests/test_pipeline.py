"""End-to-end pipeline test (gate G1).

G1 asks for an end-to-end run from a config whose results reproduce across
seeds. This test runs the whole chain in miniature -- pretrain both arms,
evaluate, report -- in a temporary directory, and checks the two properties
that matter: it works from configs alone, and the saved results fully
determine the report.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from thermotfm import schema
from thermotfm.config import REPO_ROOT, load_config
from thermotfm.datasets.synthetic_splits import load_params, load_split, write_splits
from thermotfm.eval.runner import Method, run_consistency, run_predictions
from thermotfm.generators.registry import analytic_ln_gammas
from thermotfm.models.registry import build_method
from thermotfm.models.toy_tfm import NanoTabPFNRegressor
from thermotfm.tasks.registry import build_tasks
from thermotfm.train.build import build_prior
from thermotfm.train.pretrain import TrainConfig, pretrain
from thermotfm.train.priors import TableSpec

TINY_ARCH = {
    "embedding_size": 32,
    "num_attention_heads": 4,
    "mlp_hidden_size": 64,
    "num_layers": 2,
}
TINY_SPEC = TableSpec(n_rows=(30, 50))


def _pretrain_tiny(prior_config: str, seed: int, steps: int = 30) -> NanoTabPFNRegressor:
    cfg = load_config(REPO_ROOT / prior_config).to_dict()
    prior = build_prior(cfg, TINY_SPEC, batch_size=4, num_steps=steps, seed=seed, device="cpu")
    model = NanoTabPFNRegressor.build(
        TINY_ARCH, {"name": "riemann", "n_bins": 16}, device="cpu", name=f"tiny_{seed}"
    )
    pretrain(model, prior, train_config=TrainConfig(lr=4e-3, warmup_steps=5), verbose=False)
    return model


# --------------------------------------------------------------------------- #
# Frozen splits
# --------------------------------------------------------------------------- #


def test_frozen_splits_are_reproducible(tmp_path) -> None:
    """Rebuilding with the same seed must give byte-identical files (CLAUDE.md)."""
    a = write_splits(seed=123, out_dir=tmp_path / "a")
    b = write_splits(seed=123, out_dir=tmp_path / "b")
    for name in a:
        left = pd.read_parquet(a[name]).sort_values([schema.SYSTEM_ID, schema.X1])
        right = pd.read_parquet(b[name]).sort_values([schema.SYSTEM_ID, schema.X1])
        pd.testing.assert_frame_equal(left.reset_index(drop=True), right.reset_index(drop=True))


def test_stored_parameters_reproduce_the_stored_measurements() -> None:
    """The exact-curve reference is only valid if the parameters match the rows.

    Without this, the ``ground_truth`` row in the consistency table would be
    describing a different system than the one the models were shown.
    """
    df = load_split("synth_id")
    params = load_params("synth_id")
    checked = 0
    for system_id, entry in list(params.items())[:25]:
        table = df[df[schema.SYSTEM_ID] == system_id]
        g1, g2 = analytic_ln_gammas(
            entry["model_name"],
            entry["params"],
            table[schema.X1].to_numpy(),
            table[schema.T_K].to_numpy(),
        )
        noise = float(table[schema.NOISE_SIGMA].iloc[0])
        # Stored rows are the analytic curve plus measurement noise.
        residual = np.abs(g1 - table[schema.LN_GAMMA1].to_numpy())
        assert np.median(residual) < 6 * noise + 1e-6, system_id
        assert np.median(np.abs(g2 - table[schema.LN_GAMMA2].to_numpy())) < 6 * noise + 1e-6
        checked += 1
    assert checked == 25


def test_ood_split_contains_only_the_held_out_model() -> None:
    """UNIQUAC must be absent from the prior and present only in the OOD split."""
    prior_models = set(load_config("configs/prior/thermo_acm.yaml").weights.keys())
    assert "uniquac" not in prior_models, "UNIQUAC leaked into the pretraining prior"
    assert set(load_split("synth_ood_uniquac")[schema.MODEL_NAME].unique()) == {"uniquac"}
    assert set(load_split("synth_id")[schema.MODEL_NAME].unique()) == prior_models


# --------------------------------------------------------------------------- #
# End-to-end
# --------------------------------------------------------------------------- #


@pytest.mark.slow
def test_end_to_end_pretrain_evaluate_report(tmp_path) -> None:
    """Both arms pretrain, both evaluate, and the outputs are well formed."""
    models = {
        "toy_tfm_thermo": _pretrain_tiny("configs/prior/thermo_acm.yaml", seed=0),
        "toy_tfm_general": _pretrain_tiny("configs/prior/general_mlp.yaml", seed=0),
    }
    methods = [
        Method(label, (lambda m: lambda _seed: m)(model))
        for label, model in models.items()
    ]
    methods += [Method(*build_method({"type": "constant"}))]

    tasks = build_tasks([{"type": "kshot", "k": 3, "spread": True}])
    predictions = run_predictions(
        methods, tasks, ["synth_id"], [0], max_systems=6, verbose=False
    )
    consistency, curves = run_consistency(
        methods, ["synth_id"], [0], max_systems=3, n_curve_systems=2, verbose=False
    )

    assert set(predictions["method"]) == set(models) | {"constant"}
    assert predictions["pred_std"].gt(0).all()
    assert np.isfinite(predictions["pred_mean"]).all()
    # All methods must have been given identical context/query rows.
    per_method = predictions.groupby("method")["query_index"].count()
    assert per_method.nunique() == 1

    from thermotfm.reports import tables

    acc = tables.accuracy_table(predictions)
    assert not acc.empty and acc["mae"].notna().all() if "mae" in acc else True
    assert "ground_truth" in set(consistency["method"])
    assert not curves.empty


@pytest.mark.slow
def test_report_is_regenerable_from_saved_results_alone(tmp_path) -> None:
    """The report script must not need a model -- gate G1's reproducibility leg."""
    methods = [
        Method(*build_method({"type": "constant"})),
        Method(*build_method({"type": "gp"})),
    ]
    tasks = build_tasks([{"type": "interpolation", "context_frac": 0.5}])
    predictions = run_predictions(
        methods, tasks, ["synth_id"], [0, 1], max_systems=4, verbose=False
    )
    consistency, curves = run_consistency(
        methods, ["synth_id"], [0, 1], max_systems=2, n_curve_systems=2, verbose=False
    )

    run_dir = tmp_path / "results" / "eval" / "unit_run"
    from thermotfm.eval.runner import write_results

    write_results(run_dir, predictions, consistency, {"seeds_run": [0, 1]}, curves=curves)

    from thermotfm.reports import tables

    reloaded = pd.read_parquet(run_dir / "predictions.parquet")
    pd.testing.assert_frame_equal(
        tables.accuracy_table(reloaded), tables.accuracy_table(predictions)
    )
    assert json.loads((run_dir / "config.json").read_text())["seeds_run"] == [0, 1]


def test_report_survives_a_run_with_no_prior_diagnostics(tmp_path) -> None:
    """A frozen-TFM run has no toy-TFM arms, so both prior diagnostics are null.

    `configs/eval/s21_toy_real_frozen.yaml` sets `cross_prior: null` and
    `prior_difficulty: null`, which reach disk as JSON `null`. The report loader
    must turn that into "nothing to report" rather than crash, or -- worse --
    render an empty section as though the diagnostic had run and found nothing.
    """
    import importlib.util

    methods = [Method(*build_method({"type": "constant"}))]
    tasks = build_tasks([{"type": "interpolation", "context_frac": 0.5}])
    predictions = run_predictions(
        methods, tasks, ["synth_id"], [0], max_systems=2, verbose=False
    )

    from thermotfm.eval.runner import write_results

    run_dir = tmp_path / "results" / "eval" / "null_diag_run"
    write_results(run_dir, predictions, pd.DataFrame(), {"seeds_run": [0]})
    # What experiments/run_inference.py writes when the blocks are null.
    (run_dir / "cross_prior.json").write_text("null")
    (run_dir / "prior_difficulty.json").write_text("null")

    spec = importlib.util.spec_from_file_location(
        "s17_report", REPO_ROOT / "experiments" / "archive" / "s17_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Point the script's lookup at the temporary run rather than the repo's.
    module.EVAL_DIR = run_dir.parent
    data = module._load("null_diag_run")

    # Both must be falsy, which is what the markdown sections branch on.
    assert not data["prior_difficulty"]
    assert not (data.get("cross_prior") or {}).get("summary")


@pytest.mark.slow
def test_pretraining_refuses_an_uncontrolled_comparison(tmp_path) -> None:
    """If the two arms' configs drift, the run must stop rather than mislead."""
    drifted = tmp_path / "toy_general.yaml"
    base = (REPO_ROOT / "configs/pretrain/toy_general.yaml").read_text()
    drifted.write_text(base + "\npretrain:\n  num_steps: 7\n")

    from thermotfm.config import controlled_diff

    a = load_config(REPO_ROOT / "configs/pretrain/toy_thermo.yaml")
    # Simulate the drifted arm by merging the override in.
    b = load_config(REPO_ROOT / "configs/pretrain/toy_general.yaml").merged(
        {"pretrain": {"num_steps": 7}}
    )
    diff = controlled_diff(a, b, allowed={"run_name", "prior_config"})
    assert "pretrain" in diff, "config drift went undetected"


def test_experiment_scripts_expose_help() -> None:
    """Each experiment must be runnable from the command line as documented."""
    # The pipeline entry points that take arguments. Five of the analysis
    # scripts have no command line yet and run their whole report regardless of
    # what they are passed; they are left out rather than silently passing.
    scripts = ("build_d1", "run_inference", "report_gibbs_duhem", "report_consistency",
               "report_balance")
    for script in scripts:
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "experiments" / f"{script}.py"), "--help"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, f"{script} --help failed:\n{result.stderr}"
        assert "usage:" in result.stdout.lower()


def test_no_figure_function_hardcodes_a_stage_label() -> None:
    """Figure titles must come from the caller, not from the plotting code.

    Regression test. The same plot is produced for S1.4 and S1.6, and with the
    title baked in, every S1.6 figure was published saying "S1.4" -- the
    contents right, the label wrong. The sibling bug (fixed output filenames)
    was worse: running the S1.6 report silently overwrote S1.4's figures.
    """
    import re

    source = (REPO_ROOT / "src" / "thermotfm" / "reports" / "figures.py").read_text()
    offenders = []
    for line in source.splitlines():
        stripped = line.strip()
        if "suptitle(" not in stripped and 'set_title("S1' not in stripped:
            continue
        # A stage label is only acceptable as a default behind `title or ...`.
        if re.search(r'"S1\.\d', stripped) and "title or" not in stripped:
            offenders.append(stripped)
    assert not offenders, "figure titles must be caller-supplied:\n" + "\n".join(offenders)


def test_report_figures_are_named_per_run() -> None:
    """Two runs producing the same plot must not collide on one filename."""
    source = (REPO_ROOT / "experiments" / "archive" / "s17_report.py").read_text()
    for stem in ("kshot_curves", "coverage", "accuracy_heatmap", "example_curves"):
        assert f'f"{{stem}}_{stem}' in source or f"{{stem}}_{stem}" in source, (
            f"{stem} figure is not prefixed with the run name"
        )


# --------------------------------------------------------------------------- #
# Scaling study (S1.7c)
# --------------------------------------------------------------------------- #


def test_controlled_guard_generalises_to_every_scale() -> None:
    """The guard must check whichever pair is being run, not only the 1x pair.

    Regression test: it originally hardcoded the two 1x configs, so a scaled run
    would have skipped the check that makes the comparison controlled.
    """
    import sys

    sys.path.insert(0, str(REPO_ROOT / "experiments" / "archive"))
    from s13_pretrain import assert_controlled, sibling_arms

    for stem in ("toy", "scale2x", "scale4x"):
        path = REPO_ROOT / "configs" / "pretrain" / f"{stem}_thermo.yaml"
        if not path.exists():
            continue
        others = sibling_arms(path)
        assert [o.name for o in others] == [f"{stem}_general.yaml"]
        assert_controlled(path)  # must not raise


def test_the_guard_covers_a_sweep_not_just_a_pair() -> None:
    """S3.3 is six arms, and the old filename-pairing rule found none of them.

    Worse, it then *skipped* with a warning and let the run proceed, so an
    uncontrolled ablation would have looked checked. Grouping by inherited
    base covers a sweep of any size.
    """
    import sys

    sys.path.insert(0, str(REPO_ROOT / "experiments" / "archive"))
    from s13_pretrain import assert_controlled, sibling_arms

    arms = sorted((REPO_ROOT / "configs" / "pretrain").glob("fb_*.yaml"))
    if not arms:
        return
    for path in arms:
        others = sibling_arms(path)
        assert len(others) == len(arms) - 1, (path.name, [o.name for o in others])
        assert_controlled(path)  # must not raise


def test_an_arm_with_no_sibling_is_refused_not_skipped(tmp_path) -> None:
    """A guard that quietly turns itself off is worse than no guard."""
    import sys

    import pytest as _pytest

    sys.path.insert(0, str(REPO_ROOT / "experiments" / "archive"))
    from s13_pretrain import assert_controlled

    lonely = tmp_path / "solo.yaml"
    lonely.write_text("run_name: solo\nrun_group: g\nprior_config: x.yaml\n")
    with _pytest.raises(SystemExit, match="no sibling arm"):
        assert_controlled(lonely)


def test_controlled_guard_catches_a_drifted_scaled_pair(tmp_path) -> None:
    """A scale whose arms disagree outside the prior must be refused."""
    import sys

    import pytest as _pytest

    sys.path.insert(0, str(REPO_ROOT / "experiments" / "archive"))
    from s13_pretrain import assert_controlled

    base = (REPO_ROOT / "configs" / "pretrain" / "_base.yaml").read_text()
    (tmp_path / "_base.yaml").write_text(base)
    (tmp_path / "drift_thermo.yaml").write_text(
        "base: _base.yaml\nrun_name: a\nprior_config: configs/prior/thermo_acm.yaml\n"
    )
    (tmp_path / "drift_general.yaml").write_text(
        "base: _base.yaml\nrun_name: b\nprior_config: configs/prior/general_mlp.yaml\n"
        "pretrain:\n  num_steps: 7\n"  # the drift
    )
    with _pytest.raises(SystemExit, match="differ outside the prior"):
        assert_controlled(tmp_path / "drift_thermo.yaml")


def test_scaling_pooled_error_matches_the_published_s16_table() -> None:
    """The scaling curve must be like-for-like with the result it extends.

    Pooled error weights systems by point count and includes swapped orderings.
    Averaging per-system means instead is a different statistic -- it inflated
    nrtl_fit's k=1 error from 0.264 to 0.476 and moved the reported crossover
    from k=10 to k=1.
    """
    import pandas as pd

    from thermotfm.archive.scaling import ratios_for_run

    predictions = REPO_ROOT / "results" / "eval" / "s16_toy_real" / "predictions.parquet"
    published = REPO_ROOT / "reports" / "tables" / "s16_toy_real_accuracy.csv"
    if not (predictions.exists() and published.exists()):
        import pytest as _pytest

        _pytest.skip("S1.6 results not present")

    t = ratios_for_run(
        pd.read_parquet(
            predictions, columns=["method", "task", "system_id", "y_true", "pred_mean"]
        ),
        "toy_tfm_thermo", "toy_tfm_general",
    ).set_index("task")
    ref = pd.read_csv(published).pivot_table(
        index="task", columns="method", values="mae_mean"
    )
    for task in t.index:
        assert t.loc[task, "pooled_thermo"] == pytest.approx(
            ref.loc[task, "toy_tfm_thermo"], abs=1e-6
        )
        assert t.loc[task, "pooled_nrtl"] == pytest.approx(
            ref.loc[task, "nrtl_fit"], abs=1e-6
        )


def test_crossover_requires_the_advantage_to_persist() -> None:
    """A single lucky k must not be reported as a crossover."""
    import pandas as pd

    from thermotfm.archive.scaling import crossover_k

    def frame(ratios):
        return pd.DataFrame(
            [
                {"scale": "x", "task": f"kshot_{k}_spread", "pooled_thermo_over_nrtl": v}
                for k, v in ratios.items()
            ]
        )

    # Wins at k=1 by noise, loses afterwards: not a crossover.
    assert crossover_k(frame({1: 0.8, 2: 1.4, 3: 1.2, 5: 1.1, 10: 0.7}), "x") == 10
    # Wins from k=3 onward.
    assert crossover_k(frame({1: 1.5, 2: 1.2, 3: 0.9, 5: 0.8, 10: 0.7}), "x") == 3
    # Never wins.
    assert crossover_k(frame({1: 1.5, 2: 1.4, 3: 1.3, 5: 1.2, 10: 1.1}), "x") is None


def test_every_registered_method_has_its_own_colour_and_style() -> None:
    """A method with no entry used to fall back to a single grey, silently.

    After S2.1 that meant *six* of eleven methods -- including all four frozen
    TFMs, the subject of the run -- were drawn in the same colour, and the only
    symptom was a figure that looked fine at a glance. Registering a method and
    forgetting to give it a colour must fail here instead.
    """
    from thermotfm.models.registry import BUILDERS
    from thermotfm.reports.figures import METHOD_COLORS, METHOD_STYLES

    # `toy_tfm` is a checkpoint loader: its config `name` picks the arm, so the
    # two arms rather than the type carry the colour.
    #
    # `target_only` is excluded for a stronger version of the same reason: it is
    # a wrapper, and what it draws depends on the method nested inside it. There
    # is no colour the *type* could legitimately own -- only its labels can, and
    # `nrtl_fit_target` is the one S3.6 uses.
    expected = (set(BUILDERS) - {"toy_tfm", "target_only"}) | {
        "toy_tfm_thermo",
        "toy_tfm_general",
        "nrtl_fit_target",
    }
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

    for model in ("toy_tfm_thermo", "tabpfn", "tabicl", "causilo", "tabdpt"):
        assert METHOD_STYLES[model][0] == "-", f"{model} should be solid"
    for baseline in ("nrtl_fit", "unifac", "gp", "xgboost", "constant"):
        assert METHOD_STYLES[baseline][0] != "-", f"{baseline} should not be solid"


def test_no_pipeline_config_declares_a_run_it_cannot_make() -> None:
    """Every eval config the pipeline drives must be executable.

    Six D1 cells failed this way: `d1_random.yaml` declared a dense grid
    alongside `shot_rule: random`, which `run_consistency` refuses -- a drawn
    shot set differs between the two conditionings of a Gibbs-Duhem pair. The
    refusal is correct and it arrived *after* each cell had computed its
    predictions, so the compute was spent before the error appeared. This
    moves that failure to import time.
    """
    import importlib.util

    from thermotfm.config import load_config

    spec = importlib.util.spec_from_file_location(
        "check_coverage", REPO_ROOT / "experiments" / "check_coverage.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    broken, checked = [], 0
    for path in sorted((REPO_ROOT / "configs" / "eval").glob("*.yaml")):
        if not path.stem.startswith(("d1_", "d2_", "d3_", "ood_", "variant_")):
            continue
        checked += 1
        broken += mod.impossible(path.stem, load_config(path).to_dict())
    assert checked >= 15, f"only {checked} pipeline configs found"
    assert not broken, "\n".join(broken)


def test_the_analysis_requirements_are_all_covered() -> None:
    """The five figure families' inputs must all be producible."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "check_coverage", REPO_ROOT / "experiments" / "check_coverage.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    table = mod.check()
    missing = table[~table["covered"]]
    assert not len(missing), missing.to_string(index=False)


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
        if p.stem.startswith(("d1_", "d2_", "d3_", "ood_", "variant_"))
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
