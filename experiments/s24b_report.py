"""S2.4b: the thermodynamic-consistency half of the RQ1 diagnosis.

    python experiments/s24b_report.py

Reads ``results/eval/s24b_s{0,1,2}/`` and writes every number to
``reports/tables/``. Nothing here calls a model, so a quoted figure can always
be traced to the saved curve behind it (CLAUDE.md).

The run is split per seed because the first attempt crashed on seed 2 after
seeds 0 and 1 had finished, and results are written only at the end -- so it
wrote nothing. Three directories cost one seed when a run dies, not three.

Two comparisons are the point:

* **Framing A vs Framing B.** S2.1 measured these same four frozen TFMs on
  Framing A -- two feature columns, 1-10 context rows from the system itself,
  12 toy systems -- and found every consistency column violated, TabPFN at
  slope oscillation 29.4 against an analytic ceiling of 2.66. That is their
  worst case and the S2.1 log says so. Here they get 40 descriptor columns and
  1,000 context rows from *other* mixtures. Whether the violations survive that
  is the question S2.1 could not answer.
* **The pass rate against the analytic band.** ``slope_oscillation`` is the one
  consistency statistic with a universal bound: over ~8,900 random analytic
  NRTL/Wilson/UNIQUAC systems the maximum was 2.66 and none exceeded 3.0
  (:mod:`thermotfm.eval.consistency`). So "what fraction of predicted curves
  could have come from a valid excess-Gibbs-energy model at all?" is answerable
  per system rather than only in the aggregate -- and a median hides it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.reports import figures, tables

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
RUNS = ["s24b_s0", "s24b_s1", "s24b_s2"]

#: Maximum ``slope_oscillation`` over ~8,900 random analytic systems, with none
#: above 3.0. A curve scoring beyond this is not merely rough: no NRTL, Wilson
#: or UNIQUAC parameterisation tested produces one.
OSCILLATION_CEILING = 2.66

#: The S2.1 Framing A table, for the side-by-side.
S21_CONSISTENCY = TABLE_DIR / "s21_toy_real_frozen_consistency.csv"


def load_runs() -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Concatenate the per-seed directories that exist, and say which are missing."""
    consistency, curves, configs, missing = [], [], [], []
    for run in RUNS:
        run_dir = EVAL_DIR / run
        path = run_dir / "consistency.parquet"
        if not path.exists():
            missing.append(run)
            continue
        consistency.append(pd.read_parquet(path))
        curve_path = run_dir / "curves.parquet"
        if curve_path.exists():
            curves.append(pd.read_parquet(curve_path))
        configs.append(json.loads((run_dir / "config.json").read_text()))
    if not consistency:
        raise SystemExit(
            "no S2.4b results found. Run each seed:\n"
            + "\n".join(f"    python experiments/s14_eval.py --config configs/eval/{r}.yaml"
                        for r in RUNS)
        )
    if missing:
        # Stated rather than silently averaged over fewer seeds.
        print(f"WARNING: {', '.join(missing)} missing; reporting "
              f"{len(consistency)} of {len(RUNS)} seeds")
    return (
        pd.concat(consistency, ignore_index=True),
        pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(),
        configs,
    )


def oscillation_pass_rate(consistency: pd.DataFrame) -> pd.DataFrame:
    """Fraction of predicted curves inside the analytic ``slope_oscillation`` band.

    Per seed first, then mean +/- std across seeds, so the spread is the
    seed-to-seed spread and not a pooled-sample artefact. ``n_systems`` is the
    per-seed count, which the cap in the config fixes.
    """
    df = consistency.dropna(subset=["slope_oscillation"]).copy()
    df["inside_band"] = df["slope_oscillation"] <= OSCILLATION_CEILING
    per_seed = (
        df.groupby(["split", "method", "seed"], sort=True)
        .agg(pass_rate=("inside_band", "mean"), n_systems=("inside_band", "size"))
        .reset_index()
    )
    out = (
        per_seed.groupby(["split", "method"], sort=True)
        .agg(
            pass_rate_mean=("pass_rate", "mean"),
            pass_rate_std=("pass_rate", "std"),
            n_systems=("n_systems", "median"),
            n_seeds=("pass_rate", "size"),
        )
        .reset_index()
    )
    return out


def framing_comparison(framing_b: pd.DataFrame) -> pd.DataFrame:
    """S2.1 Framing A beside S2.4b Framing B, for the methods both ran.

    The ratio is Framing B over Framing A, so a value below 1 means the richer
    context and descriptor columns helped. Only the frozen TFMs and the cheap
    baselines appear in both; the toy TFMs and the GP did not run here.
    """
    if not S21_CONSISTENCY.exists():
        return pd.DataFrame()
    a = pd.read_csv(S21_CONSISTENCY)
    rows = []
    for metric in tables.CONSISTENCY_METRICS:
        mean_col = f"{metric}_mean"
        a_by_method = dict(zip(a["method"], a[mean_col], strict=True))
        for _, row in framing_b.iterrows():
            if row["method"] not in a_by_method:
                continue
            a_value = float(a_by_method[row["method"]])
            b_value = float(row[mean_col])
            rows.append(
                {
                    "metric": metric,
                    "method": row["method"],
                    "framing_a_toy_real": a_value,
                    "framing_b_d2": b_value,
                    # A near-zero Framing A score (the `constant` and `unifac`
                    # rows) makes the ratio meaningless rather than impressive.
                    "ratio_b_over_a": (b_value / a_value) if abs(a_value) > 1e-9 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def toy_real_overlap(consistency: pd.DataFrame) -> dict:
    """How many of the scored D2 systems are also S2.1 `toy_real` systems?

    This decides how the Framing A/B table may be read. ``toy_real`` is a
    subset of D2, so one might expect the comparison to be nearly paired. It is
    not: the systems scored here come from D2's ``pair`` hold-out, which was
    drawn without reference to Stage 1. The answer is written to the report
    rather than asserted, because it is the caveat the whole comparison rests
    on.
    """
    d2 = pd.read_parquet(REPO_ROOT / "data/splits/d2_thermoml.parquet")
    toy = pd.read_parquet(REPO_ROOT / "data/splits/toy_real.parquet")

    def key(a: object, b: object) -> frozenset:
        # Unordered, because D2 carries both orderings and toy_real names
        # components in its own order.
        return frozenset((str(a).lower(), str(b).lower()))

    names = d2[["system_id", "comp1_name", "comp2_name"]].drop_duplicates()
    names["key"] = [key(a, b) for a, b in zip(names.comp1_name, names.comp2_name, strict=True)]
    scored_ids = set(consistency["system_id"].unique())
    scored_keys = set(names.loc[names.system_id.isin(scored_ids), "key"])
    toy_keys = {key(a, b) for a, b in zip(toy.comp1, toy.comp2, strict=True)}
    return {
        "n_toy_real_systems": len(toy_keys),
        "n_scored_d2_systems": len(scored_keys),
        "n_overlap_with_scored": len(toy_keys & scored_keys),
        "n_toy_real_present_anywhere_in_d2": len(toy_keys & set(names["key"])),
    }


def _system_names() -> dict[str, str]:
    """``system_id`` -> "comp1 + comp2".

    D2 identifies systems by InChIKey pair, which is 55 characters and overlaps
    the neighbouring panel's title. The names are already in the split.
    """
    d2 = pd.read_parquet(REPO_ROOT / "data/splits/d2_thermoml.parquet")
    names = d2[[schema.SYSTEM_ID, "comp1_name", "comp2_name"]].drop_duplicates(
        subset=[schema.SYSTEM_ID]
    )
    return {
        str(sid): f"{a} + {b}"
        for sid, a, b in zip(
            names[schema.SYSTEM_ID], names["comp1_name"], names["comp2_name"], strict=True
        )
    }


def _curve_entries(curves: pd.DataFrame, n: int) -> list[dict]:
    """Saved curve rows -> what ``figures.example_curves`` expects.

    **No context points are drawn.** ``_curve_rows`` stores them as
    ``X_ctx[i, 1]``, which is ``x1`` in Framing A but a descriptor column in
    Framing B -- and the context here is 1,000 rows from *other* systems, so
    there is nothing on this system's composition axis to mark anyway. Plotting
    them would put descriptor values on an ``x1`` axis, which is the same class
    of mistake as the runner's feature-layout bug.
    """
    names = _system_names()
    entries = []
    for system_id in sorted(curves["system_id"].unique())[:n]:
        system = curves[curves["system_id"] == system_id]
        methods = sorted(system["method"].unique())
        if not methods:
            continue
        anchor = system[system["method"] == methods[0]].sort_values("x1")
        entries.append(
            {
                "system_id": names.get(system_id, system_id),
                # Real data has no generating model, so the Framing A habit of
                # labelling the panel with one says only "(experiment)".
                "model_name": "",
                "grid": anchor["x1"].to_numpy(),
                "truth": None,
                "predictions": {
                    m: system[system["method"] == m].sort_values("x1")["ln_gamma1"].to_numpy()
                    for m in methods
                },
                "context": (np.array([]), np.array([])),
            }
        )
    return entries


def main() -> None:
    consistency, curves, configs = load_runs()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    table = tables.consistency_table(consistency)
    table.to_csv(TABLE_DIR / "s24b_consistency.csv", index=False)

    pass_rate = oscillation_pass_rate(consistency)
    pass_rate.to_csv(TABLE_DIR / "s24b_oscillation_pass_rate.csv", index=False)

    comparison = framing_comparison(table)
    overlap = toy_real_overlap(consistency)
    if not comparison.empty:
        comparison.to_csv(TABLE_DIR / "s24b_framing_a_vs_b.csv", index=False)
        pd.DataFrame([overlap]).to_csv(TABLE_DIR / "s24b_framing_overlap.csv", index=False)

    seeds = [int(s) for s in sorted(consistency["seed"].unique())]
    # Not every seed scores the same systems: a system whose swapped twin has
    # too few rows on the chosen isotherm cannot support the paired grid and is
    # skipped, and which systems those are depends on the seed's partition.
    # Stated per seed rather than averaged over unequal samples.
    per_seed_systems = consistency.groupby("seed")["system_id"].nunique()
    n_systems = ", ".join(f"seed {s}: {n}" for s, n in per_seed_systems.items())
    cfg = configs[0]

    lines = [
        "# S2.4b: thermodynamic consistency of frozen TFM curves on D2",
        "",
        f"Seeds {seeds}; held-out D2 systems scored -- {n_systems} "
        f"(cap `max_systems_consistency: {cfg.get('max_systems_consistency')}`); "
        f"{len(consistency):,} scored curves in total.",
        "",
        "Seeds scoring fewer than the cap lost systems whose **swapped twin** has fewer "
        "than two rows within `max_window_K` of the chosen isotherm, so the paired grid "
        "cannot be built. Which systems those are depends on the seed's partition, which "
        "is why the counts differ.",
        "",
        "Framing B: 40 descriptor columns plus `T_K` and `x1`, with a "
        f"{cfg.get('cross_system_context', {}).get('n_context')}-row context drawn from "
        "*other* D2 systems on the same `pair` hold-out the S2.4 accuracy sweep used. "
        "The target system contributes no measurements (`k = 0`).",
        "",
        "Median over systems within a seed, then mean +/- std over seeds. "
        "**A flat prediction satisfies Gibbs-Duhem and smoothness trivially**, so read "
        "the `constant` row as a floor rather than a result, and read every consistency "
        "column alongside the S2.4 accuracy tables.",
        "",
    ]
    for metric in tables.CONSISTENCY_METRICS:
        lines.append(tables.to_markdown(tables.format_mean_std(table, metric, decimals=4), metric))

    lines += [
        "## Could these curves have come from a valid GE model?",
        "",
        f"`slope_oscillation` is the one consistency statistic with a universal bound: "
        f"over ~8,900 random analytic NRTL/Wilson/UNIQUAC systems the maximum was "
        f"{OSCILLATION_CEILING} and none exceeded 3.0. The fraction of curves at or below "
        "it is therefore a pass rate, not a comparison -- and a median over systems hides "
        "it entirely.",
        "",
        pass_rate.to_markdown(index=False),
        "",
        "`constant` has no row: a flat curve has no slope range to normalise by, so its "
        "`slope_oscillation` is undefined rather than perfect. `n_systems` differs per "
        "method because UNIFAC cannot serve every system, and a pass rate over a smaller "
        "denominator is not the same measurement.",
        "",
    ]

    if not comparison.empty:
        lines += [
            "## Framing A (S2.1, toy-real) vs Framing B (S2.4b, D2)",
            "",
            "S2.1 measured the same frozen TFMs with two feature columns and 1-10 context "
            "rows from the target system itself -- their worst case. `ratio_b_over_a` below "
            "1 means the descriptor columns and the 1,000-row cross-system context helped. "
            "Rows whose Framing A score is ~0 (`constant`, `unifac`) have no meaningful "
            "ratio and are blank.",
            "",
            "**This is not a clean framing ablation, and the ratios should not be read as "
            "one.** Three things change at once between the columns: the feature set "
            "(2 columns -> 42), the context (1-10 rows from the target system -> "
            f"{cfg.get('cross_system_context', {}).get('n_context')} rows from other "
            "systems, none from the target), and **the systems themselves**. "
            f"Of toy_real's {overlap['n_toy_real_systems']} systems, "
            f"{overlap['n_toy_real_present_anywhere_in_d2']} appear somewhere in D2 but "
            f"**{overlap['n_overlap_with_scored']} are among the "
            f"{overlap['n_scored_d2_systems']} scored here** -- D2's `pair` hold-out was "
            "drawn without reference to Stage 1. The comparison therefore bounds the "
            "direction and rough size of the effect; isolating the framing would need "
            "Framing A re-run on these same systems, which was not done.",
            "",
            comparison.to_markdown(index=False),
            "",
        ]

    (TABLE_DIR / "s24b.md").write_text("\n".join(lines))

    written = [
        TABLE_DIR / "s24b_consistency.csv",
        TABLE_DIR / "s24b_oscillation_pass_rate.csv",
        TABLE_DIR / "s24b.md",
    ]
    if not comparison.empty:
        written.append(TABLE_DIR / "s24b_framing_a_vs_b.csv")

    if not curves.empty:
        entries = _curve_entries(curves, n=6)
        if entries:
            written.append(
                figures.example_curves(
                    entries,
                    filename="s24b_d2_consistency_curves.png",
                    title="S2.4b: predicted ln gamma1 on held-out D2 systems "
                          "(Framing B, k = 0, 1000-row cross-system context)",
                )
            )

    for path in written:
        print(f"wrote {Path(path).relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
