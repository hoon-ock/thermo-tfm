"""Regenerate every S1.4 table and figure from saved results.

    python experiments/archive/s17_report.py --run s14_toy_synth

Reads only ``results/eval/<run>/`` and ``results/pretrain/``. It never calls a
model, which is the point: re-running it must reproduce the report byte for
byte from the stored predictions (plan Section 9).

Writes ``reports/tables/*.csv`` (machine-readable), ``reports/tables/<run>.md``
(the readable summary) and ``reports/figures/*.png``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.reports import figures, tables

EVAL_DIR = REPO_ROOT / "results" / "eval"
PRETRAIN_DIR = REPO_ROOT / "results" / "pretrain"
TABLE_DIR = REPO_ROOT / "reports" / "tables"

#: Read "lower is better" for every metric except coverage, which should sit
#: near its nominal level rather than be maximised.
LOWER_IS_BETTER = {
    "mae": True,
    "rmse": True,
    "nll": True,
    "nll_median": True,
    "interval_width_90": True,
    "pure_limit_max": True,
    "gd_residual_norm": True,
    "gd_integral_mismatch_norm": True,
    "ordering_gap": True,
}


def _load(run: str) -> dict:
    run_dir = EVAL_DIR / run
    if not run_dir.exists():
        raise SystemExit(
            f"{run_dir} not found. Run the evaluation first:\n"
            f"    python experiments/run_inference.py --config configs/eval/{run}.yaml"
        )
    out = {
        "dir": run_dir,
        "predictions": pd.read_parquet(run_dir / "predictions.parquet"),
        "config": json.loads((run_dir / "config.json").read_text()),
    }
    for optional in ("consistency", "curves"):
        path = run_dir / f"{optional}.parquet"
        out[optional] = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    difficulty = run_dir / "prior_difficulty.json"
    out["prior_difficulty"] = json.loads(difficulty.read_text()) if difficulty.exists() else []
    cross = run_dir / "cross_prior.json"
    out["cross_prior"] = json.loads(cross.read_text()) if cross.exists() else {}
    return out


def _curve_entries(curves: pd.DataFrame, split: str, n: int) -> list[dict]:
    """Reshape the saved curve rows into what ``figures.example_curves`` expects."""
    sub = curves[curves["split"] == split]
    entries = []
    for system_id in sorted(sub["system_id"].unique())[:n]:
        system = sub[sub["system_id"] == system_id]
        truth = system[system["method"] == "ground_truth"].sort_values("x1")
        # Real splits carry no exact curve. Fall back to any method's rows for
        # the shared grid and context points, and draw no reference line.
        anchor = truth if not truth.empty else (
            system[system["method"] == sorted(system["method"].unique())[0]].sort_values("x1")
        )
        if anchor.empty:
            continue
        predictions = {
            method: system[system["method"] == method].sort_values("x1")["ln_gamma1"].to_numpy()
            for method in sorted(system["method"].unique())
            if method != "ground_truth"
        }
        context = anchor.dropna(subset=["context_x1"])
        entries.append(
            {
                "system_id": system_id,
                "model_name": str(anchor["model_name"].iloc[0]),
                "grid": anchor["x1"].to_numpy(),
                "truth": truth["ln_gamma1"].to_numpy() if not truth.empty else None,
                "predictions": predictions,
                "context": (context["context_x1"].to_numpy(), context["context_y"].to_numpy()),
            }
        )
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="s14_toy_synth")
    args = parser.parse_args()

    data = _load(args.run)
    predictions = data["predictions"]
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    built = {
        "accuracy": tables.accuracy_table(predictions),
        "calibration": tables.calibration_table(predictions),
        "kshot": tables.kshot_table(predictions),
        "ordering_gap": tables.ordering_gap_table(predictions),
        "consistency": tables.consistency_table(data["consistency"]),
    }
    for name, table in built.items():
        if not table.empty:
            table.to_csv(TABLE_DIR / f"{args.run}_{name}.csv", index=False)

    # ---- markdown summary ------------------------------------------------ #
    lines = [
        f"# {args.run}",
        "",
        f"Seeds: {data['config'].get('seeds_run')}  |  "
        f"systems cap: {data['config'].get('max_systems')}  |  "
        f"consistency cap: {data['config'].get('max_systems_consistency')}",
        "",
        "All values are mean +/- std **over seeds**: metrics are computed per seed "
        "across systems first, then summarised. `*` marks the best method in a column; "
        "`ground_truth` is a reference row, not a competitor.",
        "",
    ]
    if data["prior_difficulty"]:
        lines += [
            "## Prior difficulty (fairness check)",
            "",
            "GP held-out error on each prior's own tables, on z-scored targets. If one "
            "prior were much easier, a lower pretraining loss would say nothing about "
            "whether physics is a useful inductive bias.",
            "",
            "| prior | GP MAE (mean) | GP MAE (median) | GP RMSE | tables |",
            "|---|---|---|---|---|",
        ]
        for row in data["prior_difficulty"]:
            lines.append(
                f"| {row['prior']} | {row['gp_mae_mean']:.4f} | {row['gp_mae_median']:.4f} "
                f"| {row['gp_rmse_mean']:.4f} | {row['n_tables']} |"
            )
        lines.append("")

    cross = data.get("cross_prior") or {}
    if cross.get("summary"):
        priors = sorted(next(iter(cross["summary"].values())))
        lines += [
            "## Specialisation: each checkpoint on both priors",
            "",
            "Head loss on held-out tables, mean +/- std over seeds. Comparable across "
            "rows **within a column only** -- different priors have different intrinsic "
            "entropy. A genuine domain prior shows a crossover: each arm wins its own "
            "column. If the thermo arm also won the general column, the thermodynamic "
            "tables would just be a better generic curriculum.",
            "",
            "| arm | " + " | ".join(priors) + " |",
            "|---|" + "---|" * len(priors),
        ]
        for arm, by_prior in sorted(cross["summary"].items()):
            cells = " | ".join(
                f"{by_prior[p]['mean']:.4f} +/- {by_prior[p]['std']:.4f}" for p in priors
            )
            lines.append(f"| {arm} | {cells} |")
        lines += ["", f"**Crossover holds: {cross.get('crossover_holds')}**", ""]

    for title, key, metric, decimals in [
        ("Accuracy: MAE of ln gamma", "accuracy", "mae", 4),
        ("Accuracy: RMSE of ln gamma", "accuracy", "rmse", 4),
        ("Calibration: coverage of the nominal 90% interval", "calibration", "coverage_90", 3),
        ("Calibration: NLL (mean)", "calibration", "nll", 3),
        ("Calibration: NLL (median, robust to tail blow-ups)", "calibration", "nll_median", 3),
        ("Component-ordering gap in MAE", "ordering_gap", "ordering_gap", 4),
    ]:
        table = built[key]
        if table.empty:
            continue
        formatted = tables.format_mean_std(
            table, metric, decimals=decimals, lower_is_better=LOWER_IS_BETTER.get(metric, True)
        )
        note = ""
        if metric == "coverage_90":
            note = (
                "\nTarget is 0.90; gate G4 asks for roughly 0.80-0.95. "
                "`*` marks closest to 0.90.\n"
            )
            formatted = tables.format_mean_std(table, metric, decimals=decimals)
        lines += [tables.to_markdown(formatted, title), note]

    if not built["consistency"].empty:
        lines += [
            "## Thermodynamic consistency of the predicted curves",
            "",
            "Median over systems within a seed, then mean +/- std over seeds. "
            "**A flat prediction satisfies Gibbs-Duhem and smoothness trivially**, so the "
            "`constant` row scores ~0 on those columns; read them alongside accuracy and "
            "`pure_limit_max`.",
            "",
        ]
        for metric in tables.CONSISTENCY_METRICS:
            lines.append(
                tables.to_markdown(
                    tables.format_mean_std(built["consistency"], metric, decimals=4), metric
                )
            )

    if not built["kshot"].empty:
        lines += [
            tables.to_markdown(
                tables.format_mean_std(built["kshot"], "mae", decimals=4),
                "k-shot learning curve: MAE by k",
            )
        ]

    (TABLE_DIR / f"{args.run}.md").write_text("\n".join(lines))

    # ---- figures --------------------------------------------------------- #
    # Figure names are prefixed with the run, because S1.4 and S1.6 produce the
    # same kinds of plot and fixed names let one run silently overwrite the
    # other's results.
    stem = args.run
    # The label every figure carries. Deriving it from the run is what keeps a
    # figure's title honest when the same plot is produced for S1.4 and S1.6.
    label = {"s14_toy_synth": "S1.4", "s16_toy_real": "S1.6"}.get(stem, stem)
    written = []
    if PRETRAIN_DIR.exists() and any(PRETRAIN_DIR.glob("toy_*_seed*")):
        written.append(
            figures.pretraining_curves(
                PRETRAIN_DIR, ["toy_thermo", "toy_general"],
                filename="s13_pretraining_curves.png",  # a property of training, not of a run
            )
        )
    if not built["kshot"].empty:
        written.append(
            figures.kshot_curves(
                built["kshot"],
                filename=f"{stem}_kshot_curves.png",
                title=f"{label}  k-shot learning curves (mean +/- 1 std over seeds)",
            )
        )
    if not built["calibration"].empty:
        written.append(
            figures.coverage_plot(
                built["calibration"],
                filename=f"{stem}_coverage.png",
                title=f"{label}  Coverage of the nominal 90% interval (shaded = gate G4 band)",
            )
        )
    if not built["accuracy"].empty:
        written.append(
            figures.accuracy_heatmap(
                built["accuracy"],
                filename=f"{stem}_accuracy_heatmap.png",
                title=f"{label}  Accuracy (mean over seeds)",
            )
        )
    for split in sorted(data["curves"]["split"].unique()) if not data["curves"].empty else []:
        entries = _curve_entries(data["curves"], split, n=6)
        if entries:
            written.append(
                figures.example_curves(
                    entries,
                    filename=f"{stem}_example_curves_{split}.png",
                    title=f"{label}  Predicted curves on a dense composition grid ({split})",
                )
            )

    print(f"tables -> {(TABLE_DIR / f'{args.run}.md').relative_to(REPO_ROOT)}")
    for name in built:
        if not built[name].empty:
            print(f"         {args.run}_{name}.csv")
    for path in written:
        print(f"figure -> {Path(path).relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
