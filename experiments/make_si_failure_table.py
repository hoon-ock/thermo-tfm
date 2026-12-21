r"""The Supporting Information tables of design failures.

Usage:
    python experiments/make_si_failure_table.py

Two artifacts, both regenerated from committed tables and never retyped:

``reports/tables/process/s4_failure_modes.csv``
    How often each named failure of the McCabe--Thiele construction actually
    fired, over every design the Tier A run attempted. It is what lets the
    failure-mode table say which of its rows are hypothetical.

``reports/tables/paper/si_failure_rate_table.tex``
    The rate at which each method fails to produce a design, by ``k``, with
    ``reports/tables/process/s4_failure_rate_by_method.csv`` beside it
    carrying the counts it was computed from.

**The rate is the one the figures already report.** It comes from
``process_viability_<tag>.csv``, where a cell's ``n_designs`` expands the
stored draws by their multiplicity -- `score_process_designs` drops a draw
that lands on the same measurements as an earlier one, and the viability
report puts it back, because a median over *stored* draws is not a median
over the distribution a practitioner samples from. Counting the stored rows
instead moves `tabdpt` at ``k = 1`` from 7.9% to 6.8%, so the choice is
visible and is made here rather than inherited.

A design counts as produced when the construction returns a minimum reflux.
That includes the one case the failure-mode table marks with a dagger: a feed
vapour already at the distillate specification has ``R_min = 0``, which is a
prediction and a wrong one, so it is scored rather than dropped here.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from thermotfm.process import scope

ROOT = Path(__file__).resolve().parents[1]
PROCESS = ROOT / "reports/tables/process"
DESIGNS = PROCESS / "s4_designs_process_s4.csv"
VIABILITY = PROCESS / "process_viability_process_tiera.csv"
MODES_OUT = PROCESS / "s4_failure_modes.csv"
RATES_OUT = PROCESS / "s4_failure_rate_by_method.csv"
TEX_OUT = ROOT / "reports/tables/paper/si_failure_rate_table.tex"
TEX_COPY = ROOT / "paper/tables/si_failure_rate_table.tex"

#: The one shot placement the paper uses. The table pooled all three until
#: 2026-12-18, which contradicted the main text's spread-only design rates.
PLACEMENT = "spread"

#: The nine named outcomes of `mccabe.design_column`, in the order the
#: Supporting Information table lists them: the eight counted as design
#: failures, then the one removed from the error comparison.
MODES = (
    "spec_not_ordered",
    "azeotrope_inside_spec",
    "curve_undefined_at_feed",
    "no_enrichment_at_feed",
    "no_finite_minimum_reflux",
    "operating_line_below_diagonal",
    "stepping_pinched",
    "stage_limit_reached",
    "feed_vapour_meets_distillate_spec",
)

#: Rows of the rate table: the four released models on the direct path, then
#: the two baselines. `tfm_direct` and `("practice", "nrtl_k")` are the pairs
#: `report_process_viability.py` reports its headline on, so this table and
#: the design figures count the same designs.
ROWS = (
    ("tabpfn", "tfm_direct", "TabPFN"),
    ("tabicl", "tfm_direct", "TabICL"),
    ("causilo", "tfm_direct", "Causilo"),
    ("tabdpt", "tfm_direct", "TabDPT"),
    ("unifac", "tfm_direct", "UNIFAC"),
    ("practice", "nrtl_k", "NRTL fit ($k$ points)"),
)

RUNGS = (0, 1, 2)


def failure_modes() -> pd.DataFrame:
    """Each named failure, with how many designs and mixtures it took."""
    designs = scope.in_scope(pd.read_csv(DESIGNS, low_memory=False))
    failed = designs[~designs["feasible"].astype(bool)]
    seen = (
        failed.groupby("reason")
        .agg(n_designs=("system_id", "size"),
             n_mixtures=("system_id", "nunique"),
             n_methods=("method", "nunique"))
    )
    rows = []
    for position, mode in enumerate(MODES, start=1):
        hit = seen.loc[mode] if mode in seen.index else None
        rows.append({
            "position": position,
            "reason": mode,
            "observed": hit is not None,
            "n_designs": int(hit["n_designs"]) if hit is not None else 0,
            "n_mixtures": int(hit["n_mixtures"]) if hit is not None else 0,
            "n_methods": int(hit["n_methods"]) if hit is not None else 0,
        })
    # Anything the construction emitted that the table does not list. At the
    # time of writing this is `no_measurements`, which is the k-point fit
    # having nothing to fit at k = 0 rather than a failure of the
    # construction -- a reader counting failures will not find it in the
    # table, so it is counted here.
    for reason in sorted(set(seen.index) - set(MODES)):
        hit = seen.loc[reason]
        rows.append({
            "position": 0,
            "reason": reason,
            "observed": True,
            "n_designs": int(hit["n_designs"]),
            "n_mixtures": int(hit["n_mixtures"]),
            "n_methods": int(hit["n_methods"]),
        })
    return pd.DataFrame(rows)


def failure_rates() -> pd.DataFrame:
    """Designs not produced, per method and rung, on the paper's placement."""
    via = scope.in_scope(pd.read_csv(VIABILITY))
    via = via[(via["subset"] == "all") & (via["placement"] == PLACEMENT)].copy()
    via["n_no_column"] = via["n_designs"] - via["n_with_column"]
    wanted = {(m, p) for m, p, _label in ROWS}
    via = via[[(m, p) in wanted
               for m, p in zip(via["method"], via["path"], strict=True)]]

    by_rung = (
        via.groupby(["method", "path", "k"])
        .agg(n_designs=("n_designs", "sum"), n_no_column=("n_no_column", "sum"))
        .reset_index()
    )
    pooled = (
        via.groupby(["method", "path"])
        .agg(n_designs=("n_designs", "sum"), n_no_column=("n_no_column", "sum"))
        .reset_index()
        .assign(k="all")
    )
    out = pd.concat([by_rung, pooled], ignore_index=True)
    out["frac_no_design"] = out["n_no_column"] / out["n_designs"]
    return out


def tex_table(rates: pd.DataFrame) -> str:
    """The tabular body, one row per method and one column per rung."""
    indexed = rates.set_index(["method", "path", "k"])

    def cell(method: str, path: str, rung) -> str:
        key = (method, path, rung)
        if key not in indexed.index:
            return "--"
        return f"{100 * float(indexed.loc[key, 'frac_no_design']):.1f}"

    lines = []
    for method, path, label in ROWS:
        values = [cell(method, path, rung) for rung in (*RUNGS, "all")]
        lines.append(f"  {label} & " + " & ".join(values) + r" \\")
        if label == "TabDPT":
            lines.append(r"  \midrule")

    attempts = {
        rung: int(indexed.loc[(ROWS[0][0], ROWS[0][1], rung), "n_designs"])
        for rung in RUNGS
    }
    return (
        "% Generated by experiments/make_si_failure_table.py -- do not edit by hand.\n"
        f"% Source: {VIABILITY.relative_to(ROOT)} (subset = all, n_designs, n_with_column),\n"
        f"% placement = {PLACEMENT} only. Counts in {RATES_OUT.relative_to(ROOT)}.\n"
        f"% Designs attempted per method: {attempts[0]} at k = 0, "
        f"{attempts[1]} at k = 1, {attempts[2]} at k = 2.\n"
        "%\n"
        "% The whole tabular is emitted here, header and rules included, so the\n"
        "% manuscript's \\input never lands inside the alignment.\n"
        "\\begin{tabular}{lrrrr}\n"
        "  \\toprule\n"
        "  & \\multicolumn{3}{c}{Measurements of the mixture} & \\\\\n"
        "  \\cmidrule(lr){2-4}\n"
        "  Method & $k = 0$ & $k = 1$ & $k = 2$ & All \\\\\n"
        "  \\midrule\n"
        + "\n".join(lines)
        + "\n  \\bottomrule\n"
        "\\end{tabular}\n"
    )


def main() -> None:
    modes = failure_modes()
    MODES_OUT.parent.mkdir(parents=True, exist_ok=True)
    modes.to_csv(MODES_OUT, index=False)

    rates = failure_rates()
    rates.to_csv(RATES_OUT, index=False)

    TEX_OUT.parent.mkdir(parents=True, exist_ok=True)
    TEX_OUT.write_text(tex_table(rates))
    TEX_COPY.write_text(TEX_OUT.read_text())

    listed = modes[modes["position"] > 0]
    never = listed[~listed["observed"]]["reason"].tolist()
    extra = modes[modes["position"] == 0]["reason"].tolist()
    print(f"wrote {MODES_OUT.relative_to(ROOT)}")
    print(f"  observed {int(listed['observed'].sum())} of {len(listed)} listed modes; "
          f"never observed: {', '.join(never) if never else 'none'}")
    if extra:
        print(f"  emitted but not listed in the table: {', '.join(extra)}")
    print(f"wrote {RATES_OUT.relative_to(ROOT)}")
    print(f"wrote {TEX_OUT.relative_to(ROOT)}")
    wide = (rates[rates["k"] != "all"]
            .assign(pct=lambda d: (100 * d["frac_no_design"]).round(1))
            .pivot_table(index="method", columns="k", values="pct"))
    print(wide.to_string())


if __name__ == "__main__":
    main()
