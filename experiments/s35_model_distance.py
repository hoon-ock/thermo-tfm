"""S3.5: how far apart are the activity-coefficient model forms?

    python experiments/s35_model_distance.py

Writes `reports/tables/s35_model_distance.csv` (every ordered pair over the
three model forms plus the lambda ladder and the magnitude controls) and
`reports/tables/s35_distance_guards.csv` (the checks that say whether the
table means anything).

This is the x-axis of S3.5's headline figure, computed before any model is
run, so the axis cannot be chosen after seeing which choice helps.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.eval import model_distance as md
from thermotfm.generators import base

TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s35"

#: 400 systems puts the median's own scatter well below the gaps being
#: measured; the guard table reports it rather than assuming it.
N_SYSTEMS = 400

LADDER = (0.0, 0.25, 0.5, 0.75, 1.0)
SCALES = (0.5, 1.5)


def specs() -> list[md.ModelSpec]:
    out = [
        md.ModelSpec("nrtl", "nrtl"),
        md.ModelSpec("wilson", "wilson"),
        md.ModelSpec("uniquac", "uniquac"),
    ]
    out += [
        md.ModelSpec(
            f"uniquac_rq{int(round(s * 100)):02d}", "uniquac",
            base.GeneratorConfig(size_shrink=s),
        )
        for s in LADDER
        if s != 1.0  # rq100 is `uniquac` itself; a duplicate label would lie
    ]
    # The magnitude control: in-distribution by model form, shifted in
    # difficulty. Without these the degradation trend cannot be separated from
    # "harder data is harder".
    out += [
        md.ModelSpec(
            f"{name}_scale{int(round(c * 100)):03d}", name,
            base.GeneratorConfig(interaction_scale=c),
        )
        for name in ("nrtl", "wilson")
        for c in SCALES
    ]
    return out


def guards(table: pd.DataFrame) -> pd.DataFrame:
    """The checks that decide whether the distance column is readable."""
    rows: list[dict] = []

    diag = table[table["is_diagonal"]]
    rows.append({
        "guard": "self_distance_is_zero",
        "value": float(diag["d_abs"].abs().max()),
        "passes": bool((diag["d_abs"] == 0.0).all()),
        "meaning": "a nonzero diagonal means the matched draw is not matched",
    })

    def gap(label: str) -> float:
        sub = table[(table["model_a"] == label) & (table["model_b"] == "wilson")]
        return float(sub["d_abs"].iloc[0])

    ladder = [gap(f"uniquac_rq{int(round(s * 100)):02d}") if s != 1.0 else gap("uniquac")
              for s in LADDER]
    rows.append({
        "guard": "ladder_is_monotone_toward_wilson",
        "value": float(np.min(np.diff(ladder))),
        "passes": bool(all(a < b for a, b in zip(ladder, ladder[1:], strict=False))),
        "meaning": "smallest step along the ladder; must be positive",
    })
    rows.append({
        "guard": "ladder_floor",
        "value": ladder[0],
        "passes": True,
        "meaning": (
            "distance to Wilson at shrink 0, where the functional forms "
            "coincide: the generators' parameter-mapping difference, not model form"
        ),
    })
    rows.append({
        "guard": "ladder_span_over_floor",
        "value": (ladder[-1] - ladder[0]) / ladder[0] if ladder[0] else float("nan"),
        "passes": bool(ladder[-1] - ladder[0] > 0.25 * ladder[0]),
        "meaning": "how much of the x-axis is sweep rather than floor",
    })

    # The median's own noise, from splitting the sample in half. This is the
    # error bar every distance in the table carries.
    half = N_SYSTEMS // 2
    a = md.distance(md.ModelSpec("nrtl", "nrtl"), md.ModelSpec("wilson", "wilson"),
                    n_systems=half, seed=0)
    b = md.distance(md.ModelSpec("nrtl", "nrtl"), md.ModelSpec("wilson", "wilson"),
                    n_systems=half, seed=1)
    rows.append({
        "guard": "estimator_noise_half_sample",
        "value": abs(a["d_abs"] - b["d_abs"]),
        "passes": True,
        "meaning": "|d_abs| difference between two independent half-samples",
    })
    return pd.DataFrame(rows)


def main() -> None:
    table = md.distance_table(specs(), n_systems=N_SYSTEMS)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    path = TABLE_DIR / f"{PREFIX}_model_distance.csv"
    table.to_csv(path, index=False)
    print(f"wrote {path.relative_to(REPO_ROOT)} ({len(table)} rows)")

    g = guards(table)
    gpath = TABLE_DIR / f"{PREFIX}_distance_guards.csv"
    g.to_csv(gpath, index=False)
    print(f"wrote {gpath.relative_to(REPO_ROOT)} ({len(g)} rows)")

    print("\nguards:")
    for r in g.itertuples():
        mark = "ok  " if r.passes else "FAIL"
        print(f"  {mark} {r.guard:34s} {r.value: .6f}")

    core = table[table["model_a"].isin(["nrtl", "wilson", "uniquac"])
                 & table["model_b"].isin(["nrtl", "wilson", "uniquac"])]
    print("\nmodel-form distances (d_abs, ln gamma units):")
    print(core.pivot(index="model_a", columns="model_b", values="d_abs").to_string())


if __name__ == "__main__":
    main()
