"""Assemble the manuscript's numbered figures, F1-F7, into one tree.

    python experiments/paper_figures.py

The paper's figure set is a **selection**, not a new set of plots. Three of
its seven members are step figures promoted unchanged, because the picture a
step already drew is the picture the paper wants; the other four exist only
for the paper and are rendered straight into `reports/figures/paper/`.

A reader assembling the manuscript should not have to know which is which, so
this script puts all seven under one directory with one naming scheme, and
writes `reports/tables/paper/figure_manifest.csv` recording for each: the
claim it supports, the script that drew it, the step figure it was promoted
from if any, and its SHA-256.

**The hash is the point of the manifest.** A promoted figure is a copy, and a
copy can drift from its source without anyone noticing; `tests/
test_paper_figures.py` reads the manifest and asserts that each promoted file
is still byte-identical to the step figure it names. A stale copy fails the
suite instead of reaching a reviewer.

Figures that read a full sweep (F3, F4, F5) are not re-rendered here --
`s36_report.py` and `s36c_bubble_point.py` refuse to run from a partial set of
cells, which is the guard that exists because this project once overwrote
committed three-seed tables with one seed's values. This script only copies
what those scripts already produced.
"""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
from pathlib import Path

import pandas as pd

from thermotfm.reports.figures import (FIGURE_DIR, PAPER_FIGURE_DIR,
                                       PAPER_TABLE_DIR)

EXPERIMENTS = Path(__file__).resolve().parent

#: ``(id, filename, claim, source script, promoted-from)``. ``promoted_from``
#: is the step figure this is a copy of; ``None`` means it is rendered here.
FIGURES = (
    ("F1", "F1_gibbs_duhem_mechanism.png",
     "how the thermodynamic coupling actually fails: two curves pinned at the "
     "ends and inconsistent between them",
     "s36b_report.py", None),
    ("F2", "F2_shrinkage_parity.png",
     "two measurements close 64-74% of the distance to parity on D2, on a "
     "ladder paired across rungs, with NRTL and UNIFAC as controls; the "
     "cross-dataset comparison is T1_parity_by_dataset",
     "s36_report.py", None),
    ("F2-2", "F2-2_shrinkage_parity_d1.png",
     "the same parity grid on D1: the released models are on the diagonal "
     "before any measurement, and UNIFAC is at 0.62",
     "s36_report.py", None),
    ("F2-3", "F2-3_shrinkage_parity_d3.png",
     "the same parity grid on D3, where UNIFAC has no column at all because "
     "it declines every ionic liquid",
     "s36_report.py", None),
    ("F2-4", "F2-4_shrinkage_parity_random.png",
     "the same D2 grid with the k measurements drawn instead of spread: two "
     "close 46-57% of the distance to parity, against 64-74% when placed",
     "s36_report.py", None),
    ("F2-5", "F2-5_shrinkage_parity_onesided.png",
     "the same grid extrapolating: the k measurements all come from "
     "x1 <= 0.5 and every query row lies above it",
     "s36_report.py", None),
    ("F2-6", "F2-6_shrinkage_parity_onesided_T_d1.png",
     "the one-sided grid on D1, extrapolating in temperature -- the axis "
     "all three datasets share, since composition extrapolation needs a "
     "composition axis",
     "s36_report.py", None),
    ("F2-7", "F2-7_shrinkage_parity_onesided_T_d2.png",
     "the same on D2, which also has the composition version in F2-5",
     "s36_report.py", None),
    ("F2-8", "F2-8_shrinkage_parity_onesided_T_d3.png",
     "the same on D3, where UNIFAC serves 12 rows and its slope means "
     "almost nothing",
     "s36_report.py", None),
    ("F3", "F3_variant_contrast.png",
     "continued pretraining on the thermodynamic prior made the production "
     "model worse, against a matched control",
     "s36_report.py", "s36_variant_contrast.png"),
    ("F4", "F4_learning_curves.png",
     "against current practice the frozen models win from about two "
     "measurements onward",
     "s36_report.py", "s36_learning_curves.png"),
    ("F5", "F5_diagnostic_decoupling.png",
     "the consistency diagnostic and the engineering quantity move apart: the "
     "residual stays four decades high while the pressure error falls past "
     "UNIFAC",
     "s36c_bubble_point.py", "s36c_decoupling.png"),
    ("F6", "F6_accuracy_vs_coverage.png",
     "every method's intervals are in band, so coverage ranks nothing and "
     "width is what separates them",
     "s24_report.py", None),
    ("F7", "F7_curve_demo.png",
     "the activity-coefficient diagram itself, with and without two "
     "measurements of the mixture — the rung at which F2 says most of the "
     "correction has arrived",
     "s36b_report.py", None),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(script: str):
    """Import a sibling experiment script by path.

    The idiom is `s25a_report.py:70`'s, used rather than a `sys.path` insert
    so that `experiments/` stays a directory of scripts and not a package.
    """
    spec = importlib.util.spec_from_file_location(
        script.removesuffix(".py"), EXPERIMENTS / script
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render() -> list[str]:
    """Draw the four paper-only figures. Returns the ids that could not run."""
    PAPER_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    missing = []

    s36b = _load("s36b_report.py")
    if s36b.mechanism_figure() is None:
        missing.append("F1")
    if s36b.curve_demo_figure() is None:
        missing.append("F7")

    # F2 comes from S3.6, whose ladder is paired across k; S2.4's k = 0 and
    # k = 5 held out different systems, which a top-to-bottom contrast
    # cannot rest on. `load()` refuses a partial set of the 27 cells.
    s36 = _load("s36_report.py")
    try:
        s36_pred, _refusals, _cfgs, _all_rows = s36.load()
    except SystemExit:
        s36_pred = None
    if s36_pred is not None and not s36_pred.empty:
        s36_shrink = s36.shrinkage(s36_pred)
        # T1 replaced F2's lower panel, so it belongs to the paper set even
        # though it is a table: without it the "D2-specific" claim has no
        # artifact behind it.
        ptab = s36.parity_table(s36_shrink)
        PAPER_TABLE_DIR.mkdir(parents=True, exist_ok=True)
        ptab.to_csv(PAPER_TABLE_DIR / "T1_parity_by_dataset.csv", index=False)
        (PAPER_TABLE_DIR / "T1_parity_by_dataset.md").write_text(
            s36.parity_table_markdown(ptab)
        )
        for fid, kwargs in (
            ("F2", {}),
            ("F2-2", {"split": "d1_brouwer",
                      "name": "F2-2_shrinkage_parity_d1"}),
            ("F2-3", {"split": "d3_ilthermo",
                      "name": "F2-3_shrinkage_parity_d3"}),
        ):
            if s36.paper_shrinkage_figure(s36_pred, s36_shrink, **kwargs) is None:
                missing.append(fid)
        # The two shot-placement variants. Each reads its own run and draws
        # the same grid, so a missing run shows up as a missing figure
        # rather than as a figure quietly drawn from the wrong data.
        contrast = s36.shot_placement(s36_pred)
        for fid, loader, name, rule in (
            ("F2-4", lambda: s36.random_shot_predictions(s36_pred),
             "F2-4_shrinkage_parity_random", "random"),
            ("F2-5", s36.one_sided_predictions,
             "F2-5_shrinkage_parity_onesided", "one-sided"),
        ):
            frame = loader()
            if frame.empty or s36.paper_shrinkage_figure(
                frame, s36.shrinkage(frame), name=name, rule=rule,
                contrast=contrast, shrink_all=s36_shrink,
            ) is None:
                missing.append(fid)
        # The temperature axis, which all three datasets have.
        for fid, ds, lab in (("F2-6", "d1_brouwer", "d1"),
                             ("F2-7", "d2_thermoml", "d2"),
                             ("F2-8", "d3_ilthermo", "d3")):
            frame = s36.one_sided_predictions(axis="T", split=ds)
            if frame.empty or s36.paper_shrinkage_figure(
                frame, s36.shrinkage(frame), split=ds,
                name=f"{fid}_shrinkage_parity_onesided_T_{lab}",
                rule="one-sided-T", contrast=contrast, shrink_all=s36_shrink,
            ) is None:
                missing.append(fid)
    else:
        missing.extend(("F2", "F2-2", "F2-3"))

    s24 = _load("s24_report.py")
    acc_path = s24.TABLE_DIR / f"{s24.PREFIX}_accuracy.csv"
    cal_path = s24.TABLE_DIR / f"{s24.PREFIX}_calibration.csv"
    if acc_path.exists() and cal_path.exists():
        s24.paper_accuracy_coverage_figure(
            pd.read_csv(acc_path), pd.read_csv(cal_path)
        )
    else:
        missing.append("F6")
    return missing


def promote() -> list[str]:
    """Copy the three step figures into the paper tree. Returns the ids missing."""
    PAPER_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    missing = []
    for fid, name, _claim, _script, src in FIGURES:
        if src is None:
            continue
        source = FIGURE_DIR / src
        if not source.exists():
            missing.append(fid)
            continue
        shutil.copy2(source, PAPER_FIGURE_DIR / name)
    return missing


def manifest() -> pd.DataFrame:
    rows = []
    for fid, name, claim, script, src in FIGURES:
        path = PAPER_FIGURE_DIR / name
        rows.append({
            "figure": fid,
            "file": name,
            "claim": claim,
            "drawn_by": script,
            "promoted_from": src or "",
            "present": path.exists(),
            "sha256": _sha256(path) if path.exists() else "",
            "source_sha256": (
                _sha256(FIGURE_DIR / src)
                if src and (FIGURE_DIR / src).exists() else ""
            ),
        })
    return pd.DataFrame(rows)


def main() -> None:
    missing = render() + promote()
    man = manifest()
    PAPER_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    man.to_csv(PAPER_TABLE_DIR / "figure_manifest.csv", index=False)

    print(man[["figure", "file", "present", "promoted_from"]].to_string(index=False))
    drifted = man[
        (man["promoted_from"] != "")
        & (man["sha256"] != man["source_sha256"])
        & man["present"]
    ]
    if len(drifted):
        raise SystemExit(
            "a promoted figure does not match its source:\n"
            + drifted[["figure", "promoted_from"]].to_string(index=False)
        )
    if missing:
        print(
            "\nnot built: " + ", ".join(sorted(set(missing)))
            + "\n  these need results/ that are not present locally; "
              "run the owning script on the cluster, or rsync its run "
              "directories back, then re-run this."
        )
    print(f"\nfigures in {PAPER_FIGURE_DIR}")
    print(f"manifest and sidecars in {PAPER_TABLE_DIR}")


if __name__ == "__main__":
    main()
