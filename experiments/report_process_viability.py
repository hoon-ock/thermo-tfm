"""Can a distillation column be built from a TFM's prediction? Three metrics, two numbers each.

    PYTHONPATH=src python experiments/report_process_viability.py --tag process_quick5

**This replaces the first-pass reporting, which asked a different question.**
`archive/process_v1/` scored every method against current practice and counted
wins. The question here is absolute (user, 2026-11-29): *is a column designed
on a TFM prediction usable at all?* It does not have to beat NRTL or UNIFAC.
Those two are still computed and drawn, as the scale a reader already knows,
but nothing is scored against them.

An absolute question needs an absolute standard, and all three come from
something already measured rather than chosen here -- the **reference design's
own resolution**. A model-free reference design built from the measurements
has a bootstrap spread of its own (median 1.5% of `R_min`), and simulated in a
rigorous column it misses its own spec by a median 0.0105 in mole fraction
because constant molar overflow is not an energy balance. A design that lands
inside those bands is *indistinguishable from one built on the right answer*,
which is the strongest thing this data can say about any method.

## The three metrics

``|dR_min| / R_min``
    The design error. Diagnostic: the reflux a design specifies, against the
    reference's. Needs step 4 only.
``purity reachability``
    ``excess_shortfall`` -- how much further than the reference design this
    design falls short of the distillate spec when both are simulated in the
    same MESH column under the same reference thermodynamics. Needs step 5.
    **The gate**: a design that does not reach its spec has not worked,
    whatever it cost.
``reboiler duty``
    ``Q / Q_ref - 1``. The operating cost, read directly as "this column boils
    7% more than one built on the right answer". Needs step 5.

**The first and third are the same error in two units**, and the report says
so rather than letting a reader count them twice. The spec fixes the
distillate flow, so the reboiler boils ``V' = (R + 1) D`` and duty is affine
in reflux: the closed form reproduces the simulated duty ratio to a median
3.8e-04. What the duty adds is not independent evidence but **scale** -- a
643% reflux error is a 132% duty error, and only the second is a number an
engineer can price. The script computes both and refuses if they disagree by
more than it can explain.

The independent axes are therefore two: *does it reach the spec*, and *what
does it cost to get there*. A fourth number bounds both, and it is the one
that most directly answers the question in the title: how often a method
produces **no column at all**, because its curve puts an azeotrope inside the
required span.

## Median and uncertainty, and which uncertainty

Each metric gets a median and **two** bands, drawn as two tiers of one error
bar and kept as separate columns:

* the **median**, reduced within a system before across systems -- the order
  CLAUDE.md records three past errors from getting wrong;
* the **shot-luck band** (thick), the p10-p90 over one system's (seed, draw)
  replicates, median over systems. *"How much does my design depend on which
  k points I happen to measure?"*
* the **between-mixture band** (thin), the p10-p90 of the per-system values.
  *"My mixture is not the median mixture; how different could this be?"*

The first version carried only the shot band (user, 2026-11-29), and the
figure showed why that could not stand alone: the plotted point is a median
*over systems*, so a bar that measures only within-system variation does not
describe it. UNIFAC reads no measurement, so its shot band is exactly zero --
and a zero-length bar read as "no uncertainty" for a method whose error spans
a factor of 30 across the five mixtures.

They stay separate rather than being added, because they answer different
questions: one shrinks if you choose your measurements better, the other does
not shrink at all, since your mixture is the one you have.

## What is written

``process_metrics_<tag>.csv``
    The joined per-design table everything else reads.
``process_viability_<tag>.csv``
    The headline, in two subsets: `all` and `corroborated` -- the mixtures
    whose reference two independent re-derivations agree with. See
    :func:`_join_corroboration` for why the second exists.
``process_paired_<tag>.csv``
    Each method against UNIFAC and against the k-point NRTL fit **on the
    same mixture**. The comparison that survives the reference's own
    uncertainty, which the pass rates do not.
``process_by_system_<tag>.csv``
    One row per mixture, nothing pooled.
``process_viability_checks_<tag>.csv``
    Every gate's own measurement, so a log can quote it.

**Columns in the tables that no figure draws**, kept because a reader of
the CSV should not have to recompute them and because the gap between them
and what is drawn is informative: ``<metric>_mean`` / ``<metric>_std`` (the
pooled summary, well above the median on these right-tailed distributions),
``<metric>_system_low`` / ``_high`` / ``_system_band`` (the spread between
mixtures, which is a description of the *set* and not an error bar on a
method -- see :mod:`thermotfm.process.aggregate`), and
``frac_tangent_pinched``.

Calls no model and solves no column.
"""

from __future__ import annotations

import argparse
import json

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thermotfm.config import REPO_ROOT
from thermotfm.process import aggregate, spec
from thermotfm.reports import figures

TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"
FIGURE_DIR = REPO_ROOT / "reports" / "figures" / "process"
CONFIG_DIR = REPO_ROOT / "configs" / "eval"

CELL = ["k", "placement", "method", "path"]

#: Type sizes for these figures, set for a printed page rather than a
#: screen (user, 2026-12-02). They sit above the repository default in
#: :data:`thermotfm.reports.figures.FONT_SIZES`, which these scripts used to
#: override *downward* to 10-12 pt -- readable in a browser at full width
#: and not in a two-column paper.
#:
#: **Explanatory text is not in the image.** The notes that used to sit
#: under each panel and in the suptitles belong in the figure caption of
#: whatever document the figure lands in; repeating them inside the axes
#: costs the space the data needs and cannot be edited by the person
#: writing the caption.
#: Derived from the one scale in `figures.TYPE` (user, 2026-12-05).
TYPE = dict(figures.TYPE, mono=13.5)

#: Fraction of the designs a cell asked for that produced a column at all.
FEASIBLE = "frac_with_column"

#: How far the closed-form duty ratio may sit from the simulated one before
#: this script stops, as ``atol + rtol * |closed form|``.
#:
#: **Relative as well as absolute**, because the quantity checked is a ratio
#: that reaches 20 on a badly over-refluxed design. A purely absolute
#: tolerance called a 7.6% agreement at a duty ratio of 19.8 a failure, which
#: is the mirror of the defect S3.6d's gate had in the other direction.
DUTY_ATOL, DUTY_RTOL = 0.02, 0.10

#: How far the simulated distillate split may sit from the reference design's
#: before the closed-form duty stops being a comparable quantity. See
#: :func:`_check_duty`; 99% of two-product designs are within 1.3%.
SPLIT_TOL = 0.10

#: The share of delivered-split designs allowed outside the affine duty form
#: before the duty column stops being trustworthy as energy. Measured 0.04%
#: on the quick-check set.
DUTY_EXCEEDANCE = 0.005

#: The three metrics, each as (column, is_signed, label). ``signed`` columns
#: have a meaningful direction -- short of the spec versus past it, cheaper
#: versus dearer -- so the band is taken on the signed value while the central
#: number is the median of its magnitude.
#: The fourth entry is whether the metric needs a column that produced two
#: products. The reflux error does not -- it is read off the design, before
#: any simulation -- while purity and duty are meaningless on a column that
#: sent everything out one end, and including them there would score a total
#: failure as a success: no distillate means ``x_D`` is reported as 1.000.
#: Each title names what the metric means and then writes it, in one
#: register for all three.
#:
#: The purity one looked at first as though it had no short formula -- it is
#: a shortfall measured against the reference design's own shortfall. It
#: does: the spec cancels exactly, since
#: ``(x_D^spec - x_D) - (x_D^spec - x_D^ref) = x_D^ref - x_D``, which is
#: confirmed to 0.0e+00 over all 4,947 simulated designs. So the metric is
#: simply how far this design's column lands from the reference design's
#: column in distillate purity, and that is what the title says.
#: **Short first lines** (user, 2026-12-05). The formula underneath says
#: which quantity it is, so the word above it only has to name the axis;
#: at four panels across a page the long form ran one title into the next.
METRICS = (
    ("rel_r_min", "rel_r_min_resolution",
     "Reflux error\n$|\\Delta R_{min}|\\,/\\,R_{min}$", False),
    ("purity_excess", "purity_resolution",
     "Purity shortfall\n$|x_D^{\\mathrm{ref}}-x_D|$", True),
    ("duty_error", "duty_resolution",
     "Duty excess\n$|Q/Q_{\\mathrm{ref}}-1|$", True),
)

#: Row labels, which are the shot placements.
#: How far each method is shifted from its rung, as a fraction of the rung
#: spacing. Large enough to separate six whiskers, small enough that a point
#: still reads as belonging to its k.
DODGE = 0.22

PLACEMENT_LABELS = {
    "spread": "Spread",
    "onesided_low": "One-sided low",
    "onesided_high": "One-sided high",
}

#: The two forms of current practice a method is paired against in
#: :func:`paired`: UNIFAC reads no measurement, the k-point NRTL fit does.
BASELINES = (("unifac", "tfm_direct"), ("practice", "nrtl_k"))

#: Drawn as context, never scored against. ``constant`` is the floor that
#: makes a number mean something; the other two are current practice.
CONTEXT = {"unifac", "practice"}

#: Dropped from every table and figure (user, 2026-11-29). ``fb_three`` is
#: this project's toy TFM carrying the thermodynamic prior and ``constant`` is
#: the flat-prediction floor; both were carried through the first pass as
#: controls on a comparison that no longer runs. Their designs are still in
#: `s4_designs_*.csv` and `mesh_methods_*.csv`, so nothing is lost -- they are
#: filtered at the report, not at the source.
EXCLUDED = {"fb_three", "constant"}

#: ``practice`` here is NRTL fitted to the k measurements, which the rest of
#: the repository calls ``nrtl_fit_target``. Borrowing that colour and label
#: keeps one method one appearance across every figure in the project.
ALIAS = {"practice": "nrtl_fit_target"}


def load_config(name: str) -> dict:
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise SystemExit(f"{path.relative_to(REPO_ROOT)} not found")
    return yaml.safe_load(path.read_text())


def _purity_resolution() -> float:
    """The reference designs' own absolute shortfall, from the whole-set profile.

    Read from `mesh_profile.csv` rather than written here: it is a measured
    property of 159 reference designs, and a five-system run would estimate it
    from five. CLAUDE.md's rule that a quoted number must exist in a committed
    file applies to the thresholds as much as to the results.
    """
    path = TABLE_DIR / "mesh_profile.csv"
    if not path.exists():
        raise SystemExit(
            f"{path.name} is missing; run step 5 on the reference designs "
            "first (experiments/verify_process_designs.py)"
        )
    profile = pd.read_csv(path).set_index("quantity")["value"]
    return float(profile.loc["abs_shortfall_median"])


def load(base_run: str, tag: str, patterns: list[str]) -> pd.DataFrame:
    """Join step 4's reflux errors to step 5's purity and duty, one row per design.

    The join is the point of this script: before it, `R_min` lived in
    `s4_designs_<run>.csv` and purity and duty in `mesh_methods_<tag>.csv`,
    and no table carried both, so the diagnostic error and its engineering
    consequence could not be read on the same line.
    """
    designs = pd.read_csv(TABLE_DIR / f"s4_designs_{base_run}.csv")
    designs = designs[~designs["method"].isin(EXCLUDED)].copy()
    if patterns:
        keep = designs.apply(
            lambda r: any(
                p in f"{r.comp1_name} {r.comp2_name} {r.system_id}".lower()
                for p in patterns
            ),
            axis=1,
        )
        designs = designs[keep].copy()
        missing = [
            p for p in patterns
            if not designs.apply(
                lambda r, p=p: p in f"{r.comp1_name} {r.comp2_name} "
                                    f"{r.system_id}".lower(), axis=1).any()
        ]
        if missing:
            raise SystemExit(f"the config names systems with no designs: {missing}")

    mesh_path = TABLE_DIR / f"mesh_methods_{tag}.csv"
    if not mesh_path.exists():
        raise SystemExit(
            f"{mesh_path.name} not found. Run step 5 on the method designs:\n"
            f"  experiments/verify_process_designs.py --methods --run "
            f"{base_run} --tag {tag} ..."
        )
    mesh = pd.read_csv(mesh_path)
    key = ["system_id", "method", "path", "k", "placement", "seed", "draw"]
    carried = ["mesh_converged", "mesh_separated", "mesh_products",
               "excess_shortfall",
               "duty_vs_reference", "reboiler_duty", "x_distillate_reached",
               "x_distillate_spec", "distillate_split", "recovery"]
    merged = designs.merge(mesh[key + carried], on=key, how="left")
    if len(merged) != len(designs):
        raise SystemExit(
            f"the join changed the row count, {len(designs)} -> {len(merged)}: "
            "the step 5 table has duplicate keys and the metrics would be "
            "silently re-weighted."
        )

    reference_path = TABLE_DIR / f"mesh_reference_{tag}.csv"
    if reference_path.exists():
        reference = pd.read_csv(reference_path).set_index("system_id")
        merged["reference_split"] = merged["system_id"].map(
            reference["distillate_split"])
        merged["split_ratio"] = (
            merged["distillate_split"] / merged["reference_split"])
        # **Whether the standard itself is usable.** Purity and duty are
        # both measured against the reference design *simulated in the same
        # column*, so a reference run that did not converge or did not
        # separate leaves them undefined. `1-hexene + hexane` is the case:
        # its reference column returns the feed composition, 0.500 against a
        # 0.95 spec, so the purity floor subtracted from every method there
        # is 0.4500 and a method that reached the spec would score a 0.45
        # "shortfall". Reflux is unaffected -- it comes from the model-free
        # design, which never touches the simulator.
        usable = (reference["mesh_converged"].astype("boolean").fillna(False)
                  & reference["mesh_separated"].astype("boolean").fillna(False))
        merged["reference_usable"] = (
            merged["system_id"].map(usable).astype("boolean").fillna(False))
        unusable = sorted(set(
            reference.index[~usable].map(
                lambda sid: f"{reference.loc[sid, 'comp1_name']} + "
                            f"{reference.loc[sid, 'comp2_name']}")))
        if unusable:
            print(f"  {len(unusable)} system(s) have no usable reference "
                  f"column, so no purity or duty: {unusable}")

    merged["purity_excess"] = merged["excess_shortfall"]
    merged["duty_error"] = merged["duty_vs_reference"] - 1.0
    merged["duty_ratio_closed"] = aggregate.duty_ratio_from_reflux(
        merged["r_min"], merged["ref_r_min"], spec.REFLUX_FACTOR)

    merged = _join_corroboration(merged)
    merged = _join_reference_flags(merged)
    bands = aggregate.resolution(merged, spec.REFLUX_FACTOR, _purity_resolution())
    merged = merged.merge(bands.drop(columns=["ref_r_min", "boot_r_min_sd"]),
                          on="system_id", how="left")
    _count_products(merged)
    _count_tangent_pinch(merged)
    _check_duty(merged)
    _check_resolution(merged)
    return merged


def _join_corroboration(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mark the mixtures whose reference two other routes agree with.

    **The pass band is narrower than the reference's real uncertainty, and
    this is the column that says so.** The band is a bootstrap of the
    measurement scatter around a chosen smoothing polynomial; it does not
    contain the choice of smoothing. Step 3 measured that separately by
    re-deriving the same design from a full-data NRTL and from a
    temperature-dependent Redlich-Kister, and on the 33 Tier A mixtures the
    two disagree with the model-free reference by a median 4.4% and 2.6% of
    `R_min` against a bootstrap band of 2.4% -- larger than the band on 25
    of the 33, by a median factor of 3.

    `corroborated` is step 3's own flag: both re-derivations within 10% of
    `R_min`, within one stage, and agreeing on whether there is an
    azeotrope. It holds on **17 of the 33**. The headline is reported on
    the whole set and repeated on those 17, which is what
    `reference_design.CORROBORATION_R_MIN_RTOL`'s own docstring says step 4
    should do and what it was not doing.
    """
    path = TABLE_DIR / "reference_agreement.csv"
    if not path.exists():
        print("  (no reference_agreement.csv; the corroborated subset is skipped)")
        metrics["reference_corroborated"] = pd.NA
        return metrics
    agreement = pd.read_csv(path).set_index("system_id")["corroborated"]
    metrics["reference_corroborated"] = (
        metrics["system_id"].map(agreement).astype("boolean"))
    seen = metrics.drop_duplicates("system_id")["reference_corroborated"]
    print(f"  reference corroborated by both re-derivations on "
          f"{int(seen.fillna(False).sum())} of {len(seen)} mixtures")
    return metrics


def _join_reference_flags(metrics: pd.DataFrame) -> pd.DataFrame:
    """Whether each mixture's own reference design is tangent-pinched.

    Carried so that the asymmetry can be counted rather than assumed: a
    method's optimistic `R_min` matters differently depending on whether
    the reference it is scored against is optimistic in the same way.
    """
    path = REPO_ROOT / "data" / "splits" / "process_d1_reference.json"
    if not path.exists():
        return metrics
    flag = {d["system_id"]: bool(d.get("ref_tangent_pinched", False))
            for d in json.loads(path.read_text())["designs"]}
    metrics["ref_tangent_pinched"] = (
        metrics["system_id"].map(flag).astype("boolean"))
    return metrics


def _count_products(metrics: pd.DataFrame) -> None:
    """How many simulated columns delivered no second stream, and how many
    the older `separated` flag let through.

    The gap between the two is the defect `mesh.PRODUCT_TOL` was added for
    (2026-11-29), and it is recorded as a number rather than described, so a
    later run can tell whether it has reappeared.
    """
    if "mesh_products" not in metrics or "mesh_separated" not in metrics:
        return
    simulated = metrics[metrics["mesh_converged"].astype("boolean").fillna(False)]
    if simulated.empty:
        return
    no_products = ~simulated["mesh_products"].astype("boolean").fillna(False)
    missed = no_products & simulated["mesh_separated"].astype("boolean").fillna(False)
    CHECKS.extend([
        ("n_simulated_converged", float(len(simulated))),
        ("n_no_products", float(no_products.sum())),
        ("n_no_products_missed_by_separated", float(missed.sum())),
    ])
    print(f"  {int(no_products.sum())} converged column(s) of "
          f"{len(simulated):,} delivered one product only; "
          f"{int(missed.sum())} of those pass the older `separated` flag")


#: Filled by the two checks below so the log can quote them. CLAUDE.md
#: requires every number in `docs/log/` to exist in a committed file under
#: `reports/`, and a gate's own measurement is a number like any other.
CHECKS: list[tuple[str, float]] = []


def _count_tangent_pinch(metrics: pd.DataFrame) -> None:
    """How many designs report an optimistic `R_min`, and how many references.

    `minimum_reflux` returns the q-line value, which is what BioSTEAM
    computes and what this project matches on purpose. On an S-shaped curve
    the tangent pinch is larger: the column pinches before reaching the
    spec, so the reported reflux is too small and the design would not
    work at it.

    The asymmetry is the thing to count, and it is smaller than it looks.
    Pinching is a property of the curve's shape, so it is largely a
    property of the *mixture*: on the two Tier A mixtures whose reference
    is itself pinched, 44.3% of the method designs are, against 3.9% on
    the other 31. Where both sides are pinched the optimism is shared and
    cancels in the comparison.

    What is left is the 3.9% -- designs whose reflux is optimistic while
    the reference they are scored against is not, so their error is
    understated. ``n_designs_tangent_pinched_vs_clean_reference`` counts
    exactly those.
    """
    if "tangent_pinched" not in metrics:
        return
    scored = metrics[metrics["rel_r_min"].notna()]
    if scored.empty:
        return
    flagged = scored["tangent_pinched"].astype("boolean").fillna(False)
    references = (metrics.drop_duplicates("system_id")
                  .get("ref_tangent_pinched"))
    CHECKS.extend([
        ("n_designs_with_reflux", float(len(scored))),
        ("n_designs_tangent_pinched", float(flagged.sum())),
        ("frac_designs_tangent_pinched", float(flagged.mean())),
    ])
    note = ""
    if references is not None and "ref_tangent_pinched" in scored:
        n_ref = int(references.astype("boolean").fillna(False).sum())
        clean = ~scored["ref_tangent_pinched"].astype("boolean").fillna(False)
        asymmetric = int((flagged & clean).sum())
        CHECKS.extend([
            ("n_references_tangent_pinched", float(n_ref)),
            ("n_designs_tangent_pinched_vs_clean_reference",
             float(asymmetric)),
            ("frac_tangent_pinched_on_clean_references",
             float(flagged[clean].mean()) if clean.any() else float("nan")),
        ])
        note = (f"; {n_ref} of the references are too, and {asymmetric:,} "
                f"({flagged[clean].mean():.1%}) are pinched where their "
                "reference is not")
    print(f"  {int(flagged.sum()):,} of {len(scored):,} designs "
          f"({flagged.mean():.1%}) report a tangent-pinched R_min, which is "
          f"optimistic{note}")


def _check_duty(metrics: pd.DataFrame) -> None:
    """Refuse if the closed-form duty disagrees with the simulated one.

    Nothing downstream uses the closed form -- the reported duty is the
    simulator's. It is computed anyway because it is an independent route to
    the same quantity, and a disagreement would mean the affine relation the
    docstring leans on has broken for these mixtures.
    """
    both = metrics[_has_products(metrics)].dropna(
        subset=["duty_vs_reference", "duty_ratio_closed"])
    if both.empty:
        print("  (no simulated duty to check the closed form against)")
        return
    # The closed form assumes the column delivered the split the spec fixed,
    # because that is what pins `D` in `V' = (R + 1) D`. Reflux and boilup are
    # both specified in step 5, which over-determines the column, so the split
    # comes out of the energy balance and can drift. Where it has drifted the
    # two routes are not computing the same thing and comparing them says
    # nothing -- 4 of 4,935 designs on the quick-check set, which are reported
    # rather than quietly tolerated.
    #
    # **The duty metric itself keeps them.** The simulator is the truth about
    # what a column consumes, and a design that recovers 9% of its light key
    # really does cost what it costs. Only the cross-check steps aside.
    if "split_ratio" in both:
        delivered = (both["split_ratio"] - 1.0).abs() <= SPLIT_TOL
        skipped = int((~delivered).sum())
        CHECKS.append(("n_split_not_delivered", float(skipped)))
        if skipped:
            print(f"  {skipped} design(s) did not deliver the specified split "
                  f"and are outside the closed-form check (kept in the metric)")
        both = both[delivered]
        if both.empty:
            return
    gap = (both["duty_vs_reference"] - both["duty_ratio_closed"]).abs()
    allowed = DUTY_ATOL + DUTY_RTOL * both["duty_ratio_closed"].abs()
    over = gap > allowed
    worst = float((gap / allowed).max())
    CHECKS.extend([
        ("n_two_product_designs", float(len(both))),
        ("duty_closed_form_gap_median", float(gap.median())),
        ("duty_closed_form_worst_over_allowance", worst),
        ("n_outside_affine_duty", float(over.sum())),
        ("frac_outside_affine_duty", float(over.mean())),
    ])
    print(f"  duty, closed form vs simulator: median gap "
          f"{gap.median():.2e}, worst {worst:.2f}x the allowance, over "
          f"{len(both):,} two-product designs")
    # **The claim checked here is about the population, not about each row.**
    # "Duty is affine in reflux, so the duty column means energy" is a
    # statement about how this set of columns behaves; it has a domain, and a
    # design whose internals differ sharply from the reference's is outside
    # it. Boilup is specified from the design's own stage count and reflux, so
    # a column with three times the reference's stages has different internal
    # flows at the same reflux and the affine form does not describe it.
    #
    # Failing on any single row would therefore mean adding conditions until
    # the check passes, which is the opposite of a check. The exceedances are
    # named instead, and the gate is on their rate.
    if over.any():
        print(f"  {int(over.sum())} design(s) of {len(both):,} "
              f"({100 * over.mean():.2f}%) sit outside the affine form:")
        for _, bad in both[over].nlargest(3, "duty_vs_reference").iterrows():
            print(f"    {bad['comp1_name']} + {bad['comp2_name']}, "
                  f"{bad['method']} {bad['path']}, k={int(bad['k'])} "
                  f"{bad['placement']}: simulated {bad['duty_vs_reference']:.3f} "
                  f"against {bad['duty_ratio_closed']:.3f} at "
                  f"{int(bad['n_stages'])} stages "
                  f"(reference {int(bad['ref_n_stages'])})")
    if float(over.mean()) > DUTY_EXCEEDANCE or float(gap.median()) > DUTY_ATOL:
        raise SystemExit(
            f"the closed form and the simulator disagree on "
            f"{100 * over.mean():.2f}% of designs (median gap "
            f"{gap.median():.2e}), past the {100 * DUTY_EXCEEDANCE:.1f}% / "
            f"{DUTY_ATOL} this script accepts. The duty column would not be "
            "reporting energy."
        )


def _has_products(metrics: pd.DataFrame) -> pd.Series:
    """Designs whose simulated column actually delivered two product streams.

    Everything downstream of the simulator is read only on these. A column
    that converged but sent the whole feed out one end reports a distillate
    composition on a stream of no flow -- 1.000, which would score as having
    cleared the purity spec -- and its duty is not ``(R + 1) D`` for any ``D``
    the spec fixed. Such designs are counted as failures in `frac_no_products`
    rather than averaged in.
    """
    if "mesh_products" not in metrics:
        return pd.Series(True, index=metrics.index)
    ok = metrics["mesh_products"].astype("boolean").fillna(False)
    if "reference_usable" in metrics:
        # A design cannot be scored against a standard that does not exist;
        # see the `reference_usable` note in :func:`load`.
        ok &= metrics["reference_usable"].astype("boolean").fillna(False)
    return ok


def _check_resolution(metrics: pd.DataFrame) -> None:
    """Cross-check the reflux band against the flag step 4 already wrote.

    `s4_designs` carries `d_r_min_in_boot_sd`, which is the reflux error in
    units of the reference's own bootstrap spread -- a **multiple**, not a
    flag, despite the name. A design is indistinguishable from the reference
    when that multiple is at most one, and the band this script builds from
    `boot_r_min_sd / ref_r_min` has to agree with it exactly, since both are
    the same inequality divided through by a different constant.

    Recomputing and comparing is free, and it catches the case where the two
    steps disagree about what "indistinguishable from the reference" means.
    """
    if "d_r_min_in_boot_sd" not in metrics:
        return
    scored = metrics.dropna(subset=["d_r_min_in_boot_sd", "rel_r_min"])
    here = scored["rel_r_min"].abs() <= scored["rel_r_min_resolution"]
    there = scored["d_r_min_in_boot_sd"].abs() <= 1.0
    disagree = int((here != there).sum())
    CHECKS.extend([
        ("n_reflux_band_compared", float(len(scored))),
        ("n_reflux_band_disagreements", float(disagree)),
    ])
    print(f"  reflux band vs step 4's own flag: {disagree} disagreement(s) "
          f"of {len(scored):,}")
    if disagree:
        raise SystemExit(
            "this script and step 4 disagree about which designs are "
            "indistinguishable from the reference. One of the two reads "
            "`boot_r_min_sd` wrongly."
        )


def viability(metrics: pd.DataFrame, subset: str = "all") -> pd.DataFrame:
    """The headline: three metrics x (median, shot band, pass rate), per cell.

    Three row counts bound every number in it, and they are not the same:

    ``n_designs``      every design the cell asked for, feasible or not.
    ``n_with_column``  those that stepped a column, so have an `R_min` error.
    ``n_simulated``    those step 5 also ran, so have a purity and a duty.

    ``frac_no_column`` is the first metric a reader should look at. A method
    that declines the hard configurations would otherwise post an excellent
    median on the easy ones, and nothing else in the table would show it.
    """
    scored = metrics[metrics["rel_r_min"].notna()].copy()
    expanded = aggregate.expand_draws(scored)
    attempted = aggregate.expand_draws(metrics)

    counts = (
        attempted
        .groupby(CELL, dropna=False)
        .agg(n_designs=("system_id", "size"),
             n_systems=("system_id", "nunique"))
        .reset_index()
    )
    with_column = (
        expanded.groupby(CELL, dropna=False)
        .agg(n_with_column=("system_id", "size"))
        .reset_index()
    )
    simulated = (
        expanded[expanded["mesh_converged"].astype("boolean").fillna(False)]
        .groupby(CELL, dropna=False)
        .agg(n_simulated=("system_id", "size"))
        .reset_index()
    )
    products = (
        expanded[_has_products(expanded)]
        .groupby(CELL, dropna=False)
        .agg(n_products=("system_id", "size"))
        .reset_index()
    )
    out = (counts.merge(with_column, on=CELL, how="left")
                 .merge(simulated, on=CELL, how="left")
                 .merge(products, on=CELL, how="left")
                 .fillna({"n_with_column": 0, "n_simulated": 0,
                          "n_products": 0}))
    # The two ways a design can fail before any metric is read, kept apart
    # because they happen for different reasons. The first is the prediction
    # -- an azeotrope put inside the required span leaves no column to step.
    # The second is the column -- it was stepped, it converged, and it did
    # not separate the feed into two streams.
    out["frac_no_column"] = 1.0 - out["n_with_column"] / out["n_designs"]
    # **Where the reported R_min is optimistic.** `minimum_reflux` returns
    # the q-line value, which BioSTEAM also computes and which this project
    # matches on purpose; on an S-shaped curve the tangent pinch is larger
    # and the column pinches before the spec. No Tier A *reference* is
    # flagged and 5.1% of the method designs are, so the asymmetry runs one
    # way: on those designs a method's error against the reference is
    # understated. Reported rather than corrected, because correcting it
    # would stop reproducing BioSTEAM.
    if "tangent_pinched" in attempted:
        pinched = (
            attempted.assign(
                _p=attempted["tangent_pinched"].astype("boolean").fillna(False))
            .groupby(CELL, dropna=False).agg(n_pinched=("_p", "sum"))
            .reset_index()
        )
        out = out.merge(pinched, on=CELL, how="left").fillna({"n_pinched": 0})
        out["frac_tangent_pinched"] = np.where(
            out["n_with_column"] > 0,
            out["n_pinched"] / out["n_with_column"].replace(0, np.nan), np.nan)
    # The same thing the other way up, because that is what gets plotted and
    # a figure should not be computing its own quantities.
    out[FEASIBLE] = out["n_with_column"] / out["n_designs"]
    out["frac_no_products"] = np.where(
        out["n_simulated"] > 0,
        1.0 - out["n_products"] / out["n_simulated"].replace(0, np.nan),
        np.nan,
    )

    for column, band_column, _, needs_products in METRICS:
        if column not in expanded:
            continue
        eligible = (expanded[_has_products(expanded)] if needs_products
                    else expanded)
        present = eligible[eligible[column].notna()].copy()
        if present.empty:
            continue
        # **The band is taken on the same quantity as the median.** Reporting
        # a median of magnitudes beside a band of signed values puts an error
        # bar that crosses zero on an axis that cannot go below it, and the
        # two numbers then describe different things. The signed median is
        # carried separately, because the *direction* is worth reading -- a
        # design short of the spec and one past it are not the same mistake.
        present["_abs"] = present[column].abs()
        # The plain pooled mean and standard deviation over every design in
        # the cell. **Table columns only** -- the figure that drew them was
        # added and removed (user, 2026-12-01). They are kept because a
        # reader who wants the familiar summary should not have to recompute
        # it, and because the gap between them and the median is worth
        # seeing: the mean is
        # pulled well above the median by a heavy right tail (TabICL at
        # `spread`, k = 0 reads 1.33 against a median of 0.51), and the
        # pooling weights each mixture by how many designs it produced.
        # On this run that weighting is harmless at k >= 1, where every
        # mixture contributes exactly 15 -- the two agree to the digit --
        # and bites only at k = 0, where one mixture contributes 2.
        pooled = (
            present.groupby(CELL, dropna=False)
            .agg(**{f"{column}_mean": ("_abs", "mean"),
                    f"{column}_std": ("_abs", "std")})
            .reset_index()
        )
        out = (
            out.merge(pooled, on=CELL, how="left")
               .merge(aggregate.central(present, CELL, "_abs")
                      .rename(columns={"_abs": f"{column}_median"})
                      .drop(columns=["n_systems"]), on=CELL, how="left")
               .merge(aggregate.central(present, CELL, column)
                      .rename(columns={column: f"{column}_signed_median"})
                      .drop(columns=["n_systems"]), on=CELL, how="left")
               .merge(aggregate.shot_band(present, CELL, "_abs",
                                          prefix=column)
                      .rename(columns={"n_systems_band":
                                       f"{column}_n_systems_band"}),
                      on=CELL, how="left")
               .merge(aggregate.system_band(present, CELL, "_abs",
                                            prefix=column),
                      on=CELL, how="left")
               .merge(aggregate.pass_rate(present, CELL, column, band_column,
                                          name=f"{column}_pass")
                      .drop(columns=[f"{column}_pass_n"]), on=CELL, how="left")
               .merge(_pass_of_attempts(attempted, present, column,
                                        band_column), on=CELL, how="left")
        )
    out.insert(0, "subset", subset)
    return out.sort_values(CELL).reset_index(drop=True)


def _pass_of_attempts(attempted: pd.DataFrame, present: pd.DataFrame,
                      column: str, band_column: str) -> pd.DataFrame:
    """Pass rate over **every design the cell asked for**, not just the scored ones.

    ``<metric>_pass`` divides by the designs that produced something to
    score, which rewards declining the hard configurations: a method whose
    curve puts an azeotrope inside the required span contributes no design
    and so cannot fail. That was tolerable while the pass rate sat in a
    table beside `frac_no_column`; it is not tolerable once the pass rate is
    the headline figure (user, 2026-12-01).

    Here a design that produced no column, or whose simulated column
    delivered one product, counts as **not passing**. The denominator is
    every requested draw of every mixture in the cell, so the two failure
    modes the pipeline separates -- a bad design and no design -- land in
    one number a practitioner can read as "how often this works".
    """
    inside = present[present[column].abs() <= present[band_column].abs()]
    hits = (inside.groupby(CELL, dropna=False)
            .size().rename("hits").reset_index())
    tries = (attempted.groupby(CELL, dropna=False)
             .size().rename("tries").reset_index())
    out = tries.merge(hits, on=CELL, how="left").fillna({"hits": 0})
    out[f"{column}_pass_all"] = out["hits"] / out["tries"]
    return out.drop(columns=["hits", "tries"])


def paired(metrics: pd.DataFrame, subset: str = "all") -> pd.DataFrame:
    """Each method against each baseline, **on the same mixture**.

    **The comparison that survives the reference's own uncertainty.** Every
    method faces the same mixtures and is scored against the same reference,
    so whatever is wrong with that reference -- the smoothing choice the
    bootstrap band does not contain, the `Psat` route the model-free curve
    never takes -- is common to both sides of a paired difference and
    largely cancels. The pass rates in `process_viability_*.csv` do not
    have that property: they are measured against a band that is narrower
    than the disagreement between equally defensible references.

    One row per (subset, placement, k, method, path, baseline, metric):

    ``win_fraction``
        Share of mixtures where the method's error is the smaller one. 0.5
        is a coin flip; it is the statistic to read first.
    ``median_difference``
        Median over mixtures of ``method - baseline``. Negative favours the
        method.
    ``p10_difference`` / ``p90_difference``
        The same difference across mixtures. Wide and straddling zero means
        the ranking reverses between mixtures, which on this set it does.
    ``n_systems``
        Mixtures where both sides produced a value. A method that declines
        where the baseline does not is compared on fewer, and this says so.

    Baselines are the two forms of current practice: UNIFAC, which reads no
    measurement, and NRTL fitted to the k points, which reads them.
    """
    expanded = aggregate.expand_draws(metrics)
    rows = []
    for column, _band, _label, needs_products in METRICS:
        if column not in expanded:
            continue
        eligible = (expanded[_has_products(expanded)] if needs_products
                    else expanded)
        present = eligible[eligible[column].notna()].copy()
        if present.empty:
            continue
        present["_abs"] = present[column].abs()
        per = (present.groupby(["placement", "k", "method", "path",
                                "system_id"], dropna=False)
               ._abs.median().rename("value").reset_index())
        for baseline, base_path in BASELINES:
            base = per[(per["method"] == baseline) & (per["path"] == base_path)]
            if base.empty:
                continue
            base = base.set_index(["placement", "k", "system_id"])["value"]
            for (placement, k, method, path), g in per.groupby(
                    ["placement", "k", "method", "path"], dropna=False):
                if (method, path) == (baseline, base_path):
                    continue
                mine = g.set_index(["placement", "k", "system_id"])["value"]
                joined = pd.concat([mine.rename("m"), base.rename("b")],
                                   axis=1, join="inner").dropna()
                if len(joined) < 3:
                    continue
                diff = joined["m"] - joined["b"]
                rows.append({
                    "subset": subset, "placement": placement, "k": k,
                    "method": method, "path": path,
                    "baseline": baseline, "metric": column,
                    "n_systems": int(len(joined)),
                    "win_fraction": float((diff < 0).mean()),
                    "median_difference": float(diff.median()),
                    "p10_difference": float(diff.quantile(aggregate.LOW)),
                    "p90_difference": float(diff.quantile(aggregate.HIGH)),
                    "method_median": float(joined["m"].median()),
                    "baseline_median": float(joined["b"].median()),
                })
    return (pd.DataFrame(rows)
            .sort_values(["subset", "metric", "placement", "k", "baseline",
                          "method", "path"])
            .reset_index(drop=True))


def by_system(metrics: pd.DataFrame) -> pd.DataFrame:
    """One row per (mixture, cell, metric): its median and its shot-luck band.

    **The table the comparison actually lives in** (user, 2026-11-29). A
    median over mixtures answers a question nobody asks: every method faces
    the same five, so mixture difficulty is common mode, and the aggregate
    hides reversals rather than summarising them. On `spread`, k = 2, the
    reflux error puts UNIFAC at 0.043 against TabICL's 0.252 on methyl
    acetate + methanol and at 0.191 against 0.106 on water +
    2-methoxyethanol -- a six-fold win and a two-fold loss, which the median
    over five mixtures reports as neither.

    Inside one mixture the quantiles *are* a clean statement, because the
    only thing varying is which measurements were drawn. So the band here is
    the p10-p90 over that mixture's own replicates, not a median of
    anything, and the resolution band is that mixture's own.
    """
    expanded = aggregate.expand_draws(metrics[metrics["rel_r_min"].notna()])
    rows = []
    for column, band_column, _label, needs_products in METRICS:
        if column not in expanded:
            continue
        eligible = (expanded[_has_products(expanded)] if needs_products
                    else expanded)
        present = eligible[eligible[column].notna()].copy()
        if present.empty:
            continue
        present["_abs"] = present[column].abs()
        grouped = (
            present.groupby([*CELL, "system_id", "comp1_name", "comp2_name"],
                            dropna=False)
            .agg(value=("_abs", "median"),
                 low=("_abs", lambda v: v.quantile(aggregate.LOW)),
                 high=("_abs", lambda v: v.quantile(aggregate.HIGH)),
                 resolution=(band_column, "first"),
                 ref_r_min=("ref_r_min", "first"),
                 n_designs=("_abs", "size"))
            .reset_index()
        )
        grouped.insert(0, "metric", column)
        rows.append(grouped)
    return (pd.concat(rows, ignore_index=True)
            .sort_values(["metric", *CELL, "ref_r_min"])
            .reset_index(drop=True))


def systems_figure(by_sys: pd.DataFrame, tag: str, placement: str,
                   k: int) -> bool:
    """One row per mixture, three columns of metric, every method on the row.

    Nothing is aggregated across mixtures. The shaded band on each row is
    **that mixture's own** reference resolution, so a marker inside it is a
    design indistinguishable from one built on the right answer *for that
    mixture* -- and the rows have wildly different bands, which is itself
    the reason a pooled pass rate needs reading with care.

    Rows are ordered by the reference design's ``R_min``, a property of the
    mixture, never by any method's score.
    """
    cell = by_sys[(by_sys["placement"] == placement) & (by_sys["k"] == k)
                  & ((by_sys["path"] == "tfm_direct")
                     | ((by_sys["method"] == "practice")
                        & (by_sys["path"] == "nrtl_k")))]
    if cell.empty:
        return False
    order = by_sys[by_sys["metric"] == METRICS[0][0]]
    order = (order[(order["placement"] == placement) & (order["k"] == k)]
             .drop_duplicates("system_id").sort_values("ref_r_min"))
    systems = list(order["system_id"])
    names = dict(zip(order["system_id"],
                     [figures.mixture_label(a, b) for a, b in
                      zip(order["comp1_name"], order["comp2_name"],
                          strict=True)],
                     strict=True))
    methods = _order(cell)
    offsets = np.linspace(0.30, -0.30, len(methods))

    fig, axes = plt.subplots(
        1, len(METRICS), sharey=True,
        figsize=(6.0 * len(METRICS), 2.0 + 0.62 * len(systems)),
        squeeze=False)
    for col, (column, _band, label, _needs) in enumerate(METRICS):
        ax = axes[0][col]
        here = cell[cell["metric"] == column]
        # **The x range is set from the data, not left to matplotlib.** A log
        # axis asked to span from the smallest resolution band to the largest
        # whisker covers five decades, and then three ticks per decade run
        # together into one unreadable string along the bottom -- and the
        # shaded bands, which start at the left edge, look as though they
        # cover most of the panel.
        finite = pd.concat([here["value"], here["low"], here["high"],
                            here["resolution"]]).replace(0.0, np.nan).dropna()
        if len(finite):
            lo, hi = float(finite.min()), float(finite.max())
            ax.set_xlim(lo / 1.6, hi * 1.6)
        for row, sid in enumerate(systems):
            band = here[here["system_id"] == sid]["resolution"]
            left = ax.get_xlim()[0]
            if len(band) and float(band.iloc[0]) > left:
                ax.add_patch(plt.Rectangle(
                    (left, row - 0.44), float(band.iloc[0]) - left, 0.88,
                    color="#8c9ec4", alpha=0.26, lw=0, zorder=0))
            if row % 2:
                ax.axhspan(row - 0.5, row + 0.5, color="#000000", alpha=0.025,
                           lw=0, zorder=-1)
        for shift, method in zip(offsets, methods, strict=True):
            line = here[here["method"] == method]
            if line.empty:
                continue
            ys = np.array([systems.index(s) for s in line["system_id"]],
                          dtype=float) + shift
            colour = figures.METHOD_COLORS.get(
                ALIAS.get(method, method), "#555555")
            value = line["value"].to_numpy(dtype=float)
            low = np.where(line["low"] > 0, line["low"], value * 0.05)
            ax.hlines(ys, low, line["high"], color=colour, lw=1.3, alpha=0.55,
                      zorder=2)
            ax.plot(value, ys, "o", ms=5.5, color=colour,
                    mec="white", mew=0.6, zorder=3,
                    label=figures.method_label(ALIAS.get(method, method))
                    if col == 0 else None)
        ax.set_xscale("log")
        decades = np.log10(ax.get_xlim()[1] / ax.get_xlim()[0])
        if decades > 3.0:
            # Over three decades a decimal label runs to "0.00001" and the
            # ticks collide at publication type. Powers of ten are short
            # enough to fit, and every other decade is enough of them.
            ax.xaxis.set_major_locator(
                matplotlib.ticker.LogLocator(base=100.0))
            ax.xaxis.set_minor_locator(
                matplotlib.ticker.LogLocator(base=10.0, subs=(1.0,)))
            ax.xaxis.set_major_formatter(
                matplotlib.ticker.LogFormatterMathtext(base=10.0))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        else:
            figures.plain_log_ticks(ax, axis="x", subs=(1.0, 2.0, 5.0))
        ax.tick_params(axis="both", labelsize=TYPE["tick"])
        ax.set_xlabel(label, fontsize=TYPE["axis"])
        ax.grid(alpha=0.2, axis="x")
        ax.set_ylim(len(systems) - 0.5, -0.5)
    axes[0][0].set_yticks(range(len(systems)))
    axes[0][0].set_yticklabels([names[s] for s in systems],
                               fontsize=TYPE["tick"])

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               frameon=False, bbox_to_anchor=(0.5, -0.02),
               fontsize=TYPE["legend"], handlelength=2.4, columnspacing=1.8)
    # **No suptitle** (user, 2026-12-05). The placement and the rung are in
    # the file name -- `process_systems_{placement}_k{k}.png` -- and the
    # paper's copy carries them there too, so a title line repeating them
    # spends the figure's first inch on something the caption says anyway.
    fig.tight_layout(rect=(0, 0.03, 1, 1.0))
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / f"process_systems_{placement}_k{k}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure -> {path.relative_to(REPO_ROOT)}")
    return True


def _order(frame: pd.DataFrame) -> list[str]:
    learned = [m for m in frame["method"].unique() if m not in CONTEXT]
    return figures.order_methods(learned) + [
        m for m in ("practice", "unifac") if m in set(frame["method"])
    ]


def _share_k0(frame: pd.DataFrame, placements: list[str]) -> pd.DataFrame:
    """Copy the k = 0 rung into every placement.

    With no measurements there is nowhere to place them, so step 4 scores
    k = 0 once. Without this each one-sided panel starts at k = 1 and the
    reader cannot see what the measurement bought, which is the whole content
    of a one-sided placement.
    """
    zero = frame[frame["k"] == 0]
    if zero.empty:
        return frame
    shared = pd.concat(
        [zero.assign(placement=p) for p in placements], ignore_index=True)
    return pd.concat([frame[frame["k"] != 0], shared], ignore_index=True)


def figure(head: pd.DataFrame, tag: str, *, subset: str = "all") -> None:
    """How often a design lands inside the reference's own resolution, against k.

    **A pass rate, not a median with error bars** (user, 2026-12-01). The
    earlier version plotted the median of each metric on a log axis with two
    tiers of whisker per method; with six methods on three rungs the
    whiskers overlapped into a smear and no ordering could be read out of
    it. What the step is asking is not "how large is the error" but "how
    often is a design indistinguishable from one built on the right answer",
    and that is a single number between 0 and 1.

    It needs no error bar, and is drawn without one on purpose. The
    proportion is over every requested design in the cell -- roughly 500 --
    but those designs are **not independent**: fifteen of them share a
    mixture. A binomial band would therefore be far too narrow, and a band
    over mixtures is the thing the per-mixture companion figure draws
    properly. The count behind each point is in the table.

    The denominator is every design the cell **asked for**, so a
    configuration that produced no column at all counts against the method
    rather than vanishing from the denominator.

    **That merges two failures, so the first column separates them again**
    (user, 2026-12-02). "A design came out but missed the band" and "no
    design came out" are different problems with different fixes, and a
    single pass rate cannot be read back into them. The leftmost panel is
    the fraction of attempts that produced a column at all; the three to its
    right are the fraction that also landed inside the reference's band.
    Multiply the first by nothing -- it is a gate, and the three pass rates
    already include it.
    """
    placements = [p for p in ("spread", "onesided_low", "onesided_high")
                  if p in set(head["placement"])]
    direct = head[(head["path"] == "tfm_direct")
                  | ((head["method"] == "practice")
                     & (head["path"] == "nrtl_k"))]
    direct = _share_k0(direct, placements)
    methods = _order(direct)
    # The feasibility gate, then the three metrics. It is first because a
    # design has to exist before it can be scored.
    panels = [(FEASIBLE, "Design produced")] + [
        (f"{column}_pass_all", label) for column, _b, label, _n in METRICS]
    fig, axes = plt.subplots(len(placements), len(panels), sharey=False,
                             figsize=(5.2 * len(panels), 3.5 * len(placements)),
                             squeeze=False)

    for row, placement in enumerate(placements):
        for col, (key, label) in enumerate(panels):
            ax = axes[row][col]
            cell = direct[direct["placement"] == placement]
            if key not in cell:
                ax.set_visible(False)
                continue
            for method in methods:
                line = cell[cell["method"] == method].sort_values("k")
                if line.empty or line[key].isna().all():
                    continue
                context = method in CONTEXT
                ax.plot(
                    line["k"], line[key],
                    color=figures.METHOD_COLORS.get(
                        ALIAS.get(method, method), "#555555"),
                    marker="o", ms=6.0, lw=1.2 if context else 2.1,
                    ls=":" if context else "-",
                    label=figures.method_label(ALIAS.get(method, method))
                    if row == 0 and col == 0 else None,
                )
            rungs = sorted(cell["k"].unique())
            ax.set_xticks(rungs)
            ax.set_xlim(min(rungs) - 0.15, max(rungs) + 0.15)
            # All four panels share 0-1, so a reader can compare across
            # them. The feasibility panel was briefly given its own
            # zoomed scale -- the learned methods sit between 0.87 and
            # 1.00 there -- but the k-point NRTL fit is at exactly 0 with
            # no measurements, which is the most important thing the panel
            # has to say, and a zoomed axis either hides it or is dragged
            # back to zero by it anyway.
            ax.set_ylim(0.0, 1.02)
            ax.grid(alpha=0.25)
            if row == 0:
                ax.set_title(label, fontsize=TYPE["title"])
            if row == len(placements) - 1:
                ax.set_xlabel("Number of measurements, $k$", fontsize=TYPE["axis"])
            if col == 0:
                ax.set_ylabel(f"{PLACEMENT_LABELS.get(placement, placement)}\n"
                              "Fraction of attempts", fontsize=TYPE["axis"])

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               frameon=False, bbox_to_anchor=(0.5, -0.02),
               fontsize=TYPE["legend"], handlelength=2.4, columnspacing=1.8)
    fig.tight_layout(rect=(0, 0.04, 1, 1.0))
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    # **The run tag is not in the figure name.** It is in the name of
    # every table, which is where provenance has to live -- CLAUDE.md
    # binds quoted numbers to committed files, not to pictures. Repeating
    # it in the picture only made `process_viability_process_tiera.png`.
    # The cost is that a second run's figures overwrite the first's; the
    # tables do not, so the earlier run stays reproducible.
    name = ("process_viability.png" if subset == "all"
            else f"process_viability_{subset}.png")
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure -> {path.relative_to(REPO_ROOT)}")


def paper_ladder_figure(head: pd.DataFrame, *, subset: str = "all",
                        axes=None, legend: bool = True,
                        xlabel: bool = True, letter_from: int | None = None):
    """The manuscript's design ladder: the spread placement, on one row.

    :func:`figure` draws the same four panels for all three shot placements,
    because the step's own question is whether placement decides the result.
    The paper's R6 (its F6) makes one claim -- *one measurement spread across the
    composition range makes the column buildable* -- and the two one-sided
    rows are the condition stated beside it, not part of the claim. So this
    is the top row of that figure and nothing else, at a page's aspect ratio
    rather than a screen's.

    Nothing is recomputed here. The frame is the committed
    ``process_viability_<tag>.csv``, and every plotted value is written back
    out beside the figure so the picture can be checked against the table it
    came from without re-running step 5.
    """
    cell = head[(head["subset"] == subset) & (head["placement"] == "spread")]
    cell = cell[(cell["path"] == "tfm_direct")
                | ((cell["method"] == "practice") & (cell["path"] == "nrtl_k"))]
    if cell.empty:
        return None, pd.DataFrame()
    methods = _order(cell)
    panels = [(FEASIBLE, "Design produced")] + [
        (f"{column}_pass_all", label) for column, _b, label, _n in METRICS]

    # `axes` lets the combined design figure own the canvas; the row content
    # stays here so the standalone ladder and the combined one cannot drift.
    embedded = axes is not None
    if embedded:
        if len(axes[0]) != len(panels):
            return None, pd.DataFrame()
        fig = axes[0][0].get_figure()
    else:
        fig, axes = plt.subplots(1, len(panels),
                                 figsize=(5.2 * len(panels), 4.7),
                                 squeeze=False)
    drawn = []
    for col, (key, label) in enumerate(panels):
        ax = axes[0][col]
        for method in methods:
            line = cell[cell["method"] == method].sort_values("k")
            if line.empty or line[key].isna().all():
                continue
            context = method in CONTEXT
            ax.plot(
                line["k"], line[key],
                color=figures.METHOD_COLORS.get(ALIAS.get(method, method),
                                                "#555555"),
                marker="o", ms=6.0, lw=1.2 if context else 2.1,
                ls=":" if context else "-",
                label=figures.method_label(ALIAS.get(method, method))
                if col == 0 else None,
            )
            for _, row in line.iterrows():
                drawn.append({"figure": "F6_design_ladder", "subset": subset,
                              "placement": "spread", "panel": key,
                              "method": method, "path": row["path"],
                              "k": int(row["k"]), "value": row[key],
                              "n_designs": row.get("n_designs")})
        rungs = sorted(cell["k"].unique())
        ax.set_xticks(rungs)
        ax.set_xlim(min(rungs) - 0.15, max(rungs) + 0.15)
        ax.set_ylim(0.0, 1.02)
        ax.grid(alpha=0.25)
        if letter_from is None:
            ax.set_title(label, fontsize=TYPE["title"])
        else:
            # **The letter left, the label centred** (user, 2026-12-14).
            # One left-aligned block put each panel's formula against its
            # own left edge, so the four formulas sat at four different
            # places across the row; centred, they line up with the axes
            # they belong to.
            # The letter sits just outside the axes, not in the title row:
            # "Design produced" is nearly as wide as its panel and a
            # left-aligned letter in the same row touched it.
            # The letter rides at the height of the title's upper line,
            # the same height in every panel, rather than sitting on the
            # axes' top spine beside the formula (user, 2026-12-14).
            ax.text(-0.02, 1.15, figures.panel_tag(letter_from + col),
                    transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=TYPE["title"])
            # Air under a two-line title (user, 2026-12-14): at the default
            # pad the formula sat on the axes' top spine.
            ax.set_title(label, loc="center", fontsize=TYPE["title"],
                         pad=12.0)
        # Four copies of the axis label do not fit across a page; the
        # composing figure writes one under the row instead.
        if xlabel:
            ax.set_xlabel("Number of measurements, $k$",
                          fontsize=TYPE["axis"])
        if col == 0:
            ax.set_ylabel("Fraction of attempts", fontsize=TYPE["axis"])

    if legend:
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels),
                   frameon=False, bbox_to_anchor=(0.5, -0.04),
                   fontsize=TYPE["legend"], handlelength=2.4,
                   columnspacing=1.8)
    if embedded:
        return None, pd.DataFrame(drawn)
    fig.tight_layout(rect=(0, 0.06, 1, 1.0))
    figures.PAPER_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = figures.PAPER_FIGURE_DIR / "F6_design_ladder.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path, pd.DataFrame(drawn)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="process_quick5",
                        help="the step 5 run, and the config of the same name "
                             "that names its systems")
    parser.add_argument("--base-run", default=None,
                        help="step 4's run name; the config's `base_run` "
                             "unless given")
    args = parser.parse_args()

    config = load_config(args.tag)
    patterns = [s["pattern"].lower() for s in config.get("systems", [])]
    base_run = args.base_run or config.get("base_run", "process_s4")
    print(f"  {args.tag}: {len(patterns)} system(s) from "
          f"s4_designs_{base_run}.csv")

    metrics = load(base_run, args.tag, patterns)
    metrics_path = TABLE_DIR / f"process_metrics_{args.tag}.csv"
    metrics.to_csv(metrics_path, index=False)
    print(f"  {len(metrics):,} designs -> {metrics_path.relative_to(REPO_ROOT)}")

    # **Two subsets, in one table.** `all` is the 33 Tier A mixtures;
    # `corroborated` is the 17 whose reference two independent
    # re-derivations agree with. The pass band is a bootstrap of the
    # measurement scatter and does not contain the choice of smoothing, so
    # on the other 16 "indistinguishable from the reference" is measured
    # against a band narrower than the disagreement between equally
    # defensible references. Reporting both is the honest form.
    subsets = {"all": metrics}
    flag = metrics["reference_corroborated"].astype("boolean").fillna(False)
    if flag.any() and not flag.all():
        subsets["corroborated"] = metrics[flag]
    heads = []
    for name, frame in subsets.items():
        part = viability(frame, subset=name)
        for _, band_column, _, _needs in METRICS:
            part = part.merge(
                frame.groupby(CELL, dropna=False)[band_column].median()
                .rename(f"{band_column}_shaded").reset_index(),
                on=CELL, how="left")
        heads.append(part)
    head = pd.concat(heads, ignore_index=True)
    checks_path = TABLE_DIR / f"process_viability_checks_{args.tag}.csv"
    pd.DataFrame(CHECKS, columns=["check", "value"]).to_csv(
        checks_path, index=False)
    print(f"  gates -> {checks_path.relative_to(REPO_ROOT)}")

    head_path = TABLE_DIR / f"process_viability_{args.tag}.csv"
    head.to_csv(head_path, index=False)
    print(f"  {len(head)} cell(s) -> {head_path.relative_to(REPO_ROOT)}")

    for name in subsets:
        figure(head[head["subset"] == name], args.tag, subset=name)

    pairs = pd.concat(
        [paired(frame, subset=name) for name, frame in subsets.items()],
        ignore_index=True)
    pairs_path = TABLE_DIR / f"process_paired_{args.tag}.csv"
    pairs.to_csv(pairs_path, index=False)
    print(f"  {len(pairs)} paired row(s) -> {pairs_path.relative_to(REPO_ROOT)}")

    by_sys = by_system(metrics)
    by_sys_path = TABLE_DIR / f"process_by_system_{args.tag}.csv"
    by_sys.to_csv(by_sys_path, index=False)
    print(f"  {len(by_sys)} rows -> {by_sys_path.relative_to(REPO_ROOT)}")
    drawn = 0
    for placement in sorted(by_sys["placement"].dropna().unique()):
        for k in sorted(by_sys["k"].dropna().unique()):
            drawn += systems_figure(by_sys, args.tag, placement, int(k))
    print(f"  {drawn} per-mixture figure(s)")

    show = head[(head["path"] == "tfm_direct")
                & (head["placement"] == "spread")
                & (head["subset"] == "all")]
    columns = ["k", "method", "n_designs", "frac_no_column",
               "frac_tangent_pinched",
               "rel_r_min_median", "rel_r_min_shot_band",
               "rel_r_min_system_band", "rel_r_min_pass",
               "purity_excess_median", "purity_excess_pass",
               "duty_error_median", "duty_error_shot_band",
               "duty_error_system_band", "duty_error_pass"]
    won = pairs[(pairs["subset"] == "all") & (pairs["metric"] == "rel_r_min")
                & (pairs["path"] == "tfm_direct")
                & (~pairs["method"].isin(CONTEXT))]
    print("\n  paired win fraction on the same mixture, reflux error:")
    print(won.pivot_table(index=["placement", "k"], columns="baseline",
                          values="win_fraction", aggfunc=["min", "max"])
          .round(2).to_string())

    print("\n  spread placement, tfm_direct:")
    print(show[[c for c in columns if c in show]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
