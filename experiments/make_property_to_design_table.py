r"""The manuscript table of property-to-design correlations.

Usage:
    python experiments/make_property_to_design_table.py

Writes a LaTeX ``tabular`` body to
``reports/tables/paper/t3_property_to_design.tex`` and copies it to
``paper/tables/``. The manuscript ``\input``s the copy, so the 60 coefficients
are never retyped.

Reads `reports/tables/process/property_to_design_correlations_<tag>.csv`, which
`report_property_to_design.py` wrote from the saved grids and the committed
design metrics. Nothing is computed here but the formatting.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/tables/paper/t3_property_to_design.tex"
COPY = ROOT / "paper/tables/t3_property_to_design.tex"

#: Rows, in the order the results section introduces the methods.
METHODS = (
    ("tabpfn", "TabPFN"),
    ("tabicl", "TabICL"),
    ("causilo", "Causilo"),
    ("tabdpt", "TabDPT"),
    ("unifac", "UNIFAC"),
    ("practice", "NRTL fit"),
)

#: Columns, as ``(metric_a, metric_b)``. Grouped by the design outcome rather
#: than by the property, so the two property columns of a group sit side by
#: side and the reader compares them without crossing the table.
PAIRS = (
    ("ln_gamma_mae", "ln_alpha_mae"),
    ("ln_gamma_mae", "rel_r_min"),
    ("ln_alpha_mae", "rel_r_min"),
    ("ln_gamma_mae", "purity_excess"),
    ("ln_alpha_mae", "purity_excess"),
    ("ln_gamma_mae", "duty_error"),
    ("ln_alpha_mae", "duty_error"),
    ("rel_r_min", "purity_excess"),
    ("rel_r_min", "duty_error"),
    ("purity_excess", "duty_error"),
)
GAMMA, ALPHA = r"$|\Delta\lng|$", r"$|\Delta\ln\alpha|$"
#: ``(group header, span, sub-headers)``.
#:
#: **Every column names both of its quantities, and a pair is written with
#: "vs."** The first version grouped three columns under the design outcome
#: they share and let the group header supply the second quantity, so a
#: sub-header read as one symbol in the middle of the table and as a pair at
#: either end -- where the comma in "$\varepsilon_R$, $\varepsilon_Q$" was
#: doing work that the same comma did not do three columns to its left. One
#: reader asked what the single-valued "Property" column's two symbols meant,
#: which is the question a header should never provoke.
#: The pair is stacked over two lines so a full label costs the width of its
#: wider symbol rather than the width of both plus "vs.".
def pair(first: str, second: str) -> str:
    return (r"\begin{tabular}[b]{@{}c@{}}" + first
            + r" \\ vs.\ " + second + r"\end{tabular}")


R, X, Q = r"$\varepsilon_R$", r"$\varepsilon_x$", r"$\varepsilon_Q$"
GROUPS = (
    ("Property", 1, (pair(GAMMA, ALPHA),)),
    ("Reflux", 2, (pair(GAMMA, R), pair(ALPHA, R))),
    ("Purity", 2, (pair(GAMMA, X), pair(ALPHA, X))),
    ("Duty", 2, (pair(GAMMA, Q), pair(ALPHA, Q))),
    ("Between design outcomes", 3, (pair(R, X), pair(R, Q), pair(X, Q))),
)


def cell(value: float) -> str:
    """Two decimals without the leading zero, which is what fits the width."""
    if pd.isna(value):
        return "--"
    text = f"{value:.2f}"
    return text.replace("0.", ".", 1) if text.startswith(("0.", "-0.")) else text


def build(frame: pd.DataFrame) -> str:
    lookup = {
        (r.method, r.metric_a, r.metric_b): r.pearson_r
        for r in frame.itertuples()
    }
    width = len(PAIRS)
    lines = [
        rf"\begin{{tabular}}{{l {'c' * width}}}",
        r"  \toprule",
    ]

    header, sub, rules, start = [""], ["Method"], [], 2
    for name, span, labels in GROUPS:
        header.append(rf"\multicolumn{{{span}}}{{c}}{{{name}}}")
        sub.extend(labels)
        rules.append(rf"\cmidrule(lr){{{start}-{start + span - 1}}}")
        start += span
    if len(sub) != width + 1:
        raise SystemExit("the group headers do not span the pairs")
    lines.append("  " + " & ".join(header) + r" \\")
    lines.append("  " + " ".join(rules))
    lines.append("  " + " & ".join(sub) + r" \\")
    lines.append(r"  \midrule")

    for key, label in METHODS:
        values = [cell(lookup.get((key, a, b), float("nan"))) for a, b in PAIRS]
        lines.append(f"  {label:<9}& " + " & ".join(f"{v:>5}" for v in values)
                     + r" \\")
    lines += [r"  \bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="process_tiera")
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--placement", default="spread")
    parser.add_argument("--subset", default="tier_a")
    parser.add_argument("--unit", default="per_mixture")
    parser.add_argument("--scale", default="resolution")
    args = parser.parse_args()

    source = (ROOT / "reports/tables/process"
              / f"property_to_design_correlations_{args.tag}.csv")
    if not source.exists():
        raise SystemExit(
            f"{source.name} is missing; run "
            "experiments/report_property_to_design.py first"
        )
    corr = pd.read_csv(source)
    here = corr[(corr["k"] == args.k) & (corr["placement"] == args.placement)
                & (corr["subset"] == args.subset) & (corr["unit"] == args.unit)
                & (corr["scale"] == args.scale)]
    if here.empty:
        raise SystemExit("that cell of the correlation table is empty")

    missing = {m for m, _ in METHODS} - set(here["method"])
    if missing:
        raise SystemExit(f"no correlation row for {sorted(missing)}")

    OUT.write_text(build(here))
    shutil.copyfile(OUT, COPY)
    counts = here["n"]
    print(f"wrote {OUT.relative_to(ROOT)} and {COPY.relative_to(ROOT)}")
    print(f"  k = {args.k}, {args.placement}, {args.subset}, {args.unit}, "
          f"{args.scale}; n = {counts.min()}-{counts.max()} mixtures")


if __name__ == "__main__":
    main()
