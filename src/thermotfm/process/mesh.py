"""Design, then verify: run a finished design in a rigorous MESH column.

Memo section 6b step 5, which the memo marks **main, not optional**. Steps 2-4
produce designs from a McCabe-Thiele construction, which assumes constant molar
overflow. This asks a different question: hand the design -- stage count, feed
stage, reflux, boilup -- to a column that solves the full material, equilibrium,
summation and enthalpy balances, and see what purity it actually reaches.

**Everything is simulated under the same reference thermodynamics.** The point
is to score the *design*, not the thermodynamics: a method whose curve was wrong
produces a design that under- or over-shoots, and that only shows up if the
column it is checked in uses the truth. So the activity-coefficient model here
is always the full-data NRTL from step 1, whatever model produced the design.

**A design does not reach its own spec exactly, and the miss goes both ways.**
McCabe-Thiele's constant molar overflow and a real energy balance give different
internal flows, so the same (N, feed stage, R, V/B) separates slightly
differently. Measured on the 159 reference designs that converge, the distillate
misses its spec by a median of 0.004 in mole fraction with an absolute median of
0.011 -- and **69 of them overshoot**, reaching a purer distillate than
specified. So this is scatter around roughly zero, not a systematic deficit, and
it is a per-system offset rather than a constant.

On benzene-toluene specifically the design reaches 0.941 against its 0.95 spec,
and adding stages approaches 0.945 rather than 0.95 -- an asymptote, not an
off-by-one. Chasing the spec by adding stages would be tuning the simulator to
the answer.

So purity is scored **against the reference design simulated the same way**,
which is what the memo prescribes and what :func:`shortfall` computes. The
reference's own shortfall is the floor; a method's design is judged by how much
further it falls.

Callable only in the design environment; ``biosteam`` imports are inside the
functions for the reasons in :mod:`thermotfm.process.column`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from thermotfm.generators.nrtl import NRTLParams
from thermotfm.process import column, spec

__all__ = [
    "DEFAULT_MAXITER",
    "SEPARATION_TOL",
    "ColumnFlows",
    "MeshResult",
    "column_flows",
    "shortfall",
    "simulate_design",
]

#: How far the distillate must differ from the feed before a column counts as
#: having separated anything. A solver can return ``x_D = z_F`` exactly -- it
#: split the feed and did nothing else -- and that is a failure that looks like
#: a number, so it is flagged rather than averaged in.
SEPARATION_TOL = 0.01

#: The smallest share of the feed each product may carry before the column
#: counts as having produced two streams at all.
#:
#: ``separated`` above asks whether the distillate differs from the feed;
#: this asks whether there **is** a distillate. They are not the same test
#: and the gap between them let five designs through on the quick-check set
#: (2026-11-29): a column that sends everything out the bottom reports
#: ``x_D = 1.000`` -- a pure composition on a stream of essentially zero flow
#: -- which differs from the feed and so passed ``separated``. The existing
#: guard in :func:`simulate_design` rejects only a flow of *exactly* zero.
#:
#: The specified separation puts ``(z_F - x_B) / (x_D - x_B) = 0.52`` of the
#: feed overhead, so 1% is two orders of magnitude below any design that did
#: what it was asked to. Below it the mass balance no longer pins the
#: distillate flow, and every quantity derived from it -- the duty above all,
#: which is ``(R + 1) D`` -- stops meaning what it says.
PRODUCT_TOL = 0.01

#: Iterations the MESH solver is allowed. BioSTEAM's own default is 100; this
#: run has hundreds of columns and some are near-azeotropic, which the memo's
#: API check never tested, so the cap is raised and non-convergence is counted
#: rather than hidden.
DEFAULT_MAXITER = 200


@dataclass(frozen=True)
class ColumnFlows:
    """The flows a McCabe-Thiele design implies, on a basis of one mole of feed.

    Attributes:
        distillate: ``D / F``, from the light-key balance.
        bottoms: ``B / F``.
        reflux: ``R``, as handed in.
        boilup: ``V' / B``, the specification the reboiler takes.
    """

    distillate: float
    bottoms: float
    reflux: float
    boilup: float


def column_flows(
    *, reflux: float, z_feed: float, x_distillate: float, x_bottoms: float
) -> ColumnFlows:
    """Turn a reflux ratio and a spec into the two stage specifications.

    Saturated-liquid feed, basis ``F = 1``. The light-key balance fixes the
    split, ``D = (z_F - x_B) / (x_D - x_B)``; constant molar overflow then gives
    the vapour rising through the stripping section as ``V' = (R + 1) D``, so the
    reboiler's boilup ratio is ``V' / B``.

    **Specifying both reflux and boilup over-determines the column**, and that
    is deliberate: the product split then comes *out* of the energy balance
    rather than being imposed, which is exactly the discrepancy step 5 exists to
    measure. Specifying a product flow instead was tried and BioSTEAM's
    ``('Flow', B)`` reboiler specification fails with a division by zero.
    """
    if not x_bottoms < z_feed < x_distillate:
        raise ValueError(
            f"spec out of order: x_B={x_bottoms}, z_F={z_feed}, x_D={x_distillate}"
        )
    distillate = (z_feed - x_bottoms) / (x_distillate - x_bottoms)
    bottoms = 1.0 - distillate
    if not 0.0 < distillate < 1.0:
        raise ValueError(f"implied D/F = {distillate:.4f} is not a split")
    return ColumnFlows(
        distillate=float(distillate),
        bottoms=float(bottoms),
        reflux=float(reflux),
        boilup=float((reflux + 1.0) * distillate / bottoms),
    )


@dataclass(frozen=True)
class MeshResult:
    """What the rigorous column actually achieved.

    Attributes:
        converged: whether the solver returned a solution at all.
        x_distillate: light-key mole fraction in the distillate, as reached.
        x_bottoms: light-key mole fraction in the bottoms, as reached.
        distillate_split: ``D / F`` the energy balance settled on, against the
            constant-molar-overflow value handed in. The two differing is the
            whole reason this step exists.
        recovery: fraction of the feed's light key leaving in the distillate.
        separated: whether the distillate differs from the feed at all. A
            column reporting ``x_D`` equal to ``z_F`` has split the feed and
            separated nothing, which is a failure wearing a plausible number --
            the olefin-paraffin pair does exactly that at 67 stages.
        n_stages: stages simulated.
        feed_stage: feed stage used, counted from the top.
        reason: why it failed, else ``None``.
        reboiler_duty: heat the reboiler adds, **kJ per mole of feed**. This
            is the energy cost of the design, and it is the axis an `R_min`
            error actually lands on: a method that over-predicts `R_min`
            specifies more reflux, meets the purity spec anyway and pays here.
        condenser_duty: heat the condenser removes, negative, same basis.
    """

    converged: bool
    separated: bool
    x_distillate: float
    x_bottoms: float
    distillate_split: float
    recovery: float
    n_stages: int
    feed_stage: int
    reason: str | None
    reboiler_duty: float = float("nan")
    condenser_duty: float = float("nan")


def simulate_design(
    params: NRTLParams,
    *,
    cas_light: str,
    cas_heavy: str,
    P_Pa: float,
    problem: spec.SeparationSpec,
    n_stages: int,
    feed_stage: int,
    reflux: float,
    maxiter: int = DEFAULT_MAXITER,
) -> MeshResult:
    """Run one design in ``MultiStageEquilibrium`` and report what it reached.

    Args:
        params: the **reference** thermodynamics, already oriented so component
            1 is the light key.
        n_stages: the design's stage count. Passed straight through: stage 0 is
            the partial condenser and stage ``-1`` the reboiler, so this is the
            total equilibrium stage count, which is what the McCabe-Thiele
            construction reports under
            :data:`thermotfm.process.mccabe.BIOSTEAM_STAGE_SEED`.
        feed_stage: counted from the top, where stage 0 is the condenser, so a
            feed on the first tray is stage 1.
        reflux: the operating reflux ratio.

    Returns:
        The result. Failures are returned rather than raised: a near-azeotropic
        column may not converge, the memo's API check never tested one, and a
        non-convergence rate is a reported metric rather than a crash.
    """
    # The cheap guards run **before** the optional dependency is touched, so a
    # malformed design is rejected the same way in either environment -- and so
    # the tests covering them need no BioSTEAM.
    try:
        flows = column_flows(
            reflux=float(reflux), z_feed=problem.z_feed,
            x_distillate=problem.x_distillate, x_bottoms=problem.x_bottoms,
        )
    except ValueError as error:
        return MeshResult(False, False, np.nan, np.nan, np.nan, np.nan,
                          int(n_stages), int(feed_stage), str(error)[:80])

    n_stages = int(n_stages)
    # The feed cannot sit on the condenser or below the reboiler.
    feed_stage = int(np.clip(int(feed_stage), 1, max(n_stages - 1, 1)))
    if n_stages < 3:
        return MeshResult(False, False, np.nan, np.nan, np.nan, np.nan,
                          n_stages, feed_stage, "fewer_than_three_stages")

    import biosteam as bst
    import thermosteam as tmo

    light, heavy = column.chemical_id(cas_light), column.chemical_id(cas_heavy)
    thermo, _ = column.binary_thermo(params, cas_light, cas_heavy)
    tmo.settings.set_thermo(thermo)

    # A clean flowsheet per call. BioSTEAM registers every unit and stream by
    # id in the active flowsheet, and step 5 may run tens of thousands of
    # columns; without this the registry grows without bound and ids collide.
    bst.main_flowsheet.clear()

    try:
        feed = bst.Stream("feed", T=300.0, P=float(P_Pa))
        feed.imol[light] = problem.z_feed
        feed.imol[heavy] = 1.0 - problem.z_feed
        feed.vle(P=float(P_Pa), V=0.0)

        mesh = bst.MultiStageEquilibrium(
            "column",
            N_stages=n_stages,
            ins=[feed],
            feed_stages=[feed_stage],
            # Named, not ``None``: an unnamed outlet is a ``MissingStream``
            # and the solver fails on it with a read-only `phase` attribute.
            outs=["vapour", "bottoms"],
            phases=("g", "l"),
            P=float(P_Pa),
            stage_specifications={
                0: ("Reflux", flows.reflux),
                -1: ("Boilup", flows.boilup),
            },
            maxiter=int(maxiter),
        )
        mesh.simulate()
        vapour, liquid = mesh.outs
        # **Duty is read off the two specified stages, not off
        # `heat_utilities`.** `MultiStageEquilibrium` driven by Reflux and
        # Boilup specifications registers no utilities at all -- the property
        # returns 0 -- but each stage carries `Hnet = H_out - H_in`, which for
        # the reboiler is the heat added and for the condenser the heat
        # removed. They sum to the column's own `Hnet`, which is the check
        # that this reads what it claims to.
        #
        # The feed is one kmol/hr by construction, so dividing by `F_mol`
        # and by 1000 puts both on a **kJ per mole of feed** basis, which is
        # comparable across designs with different product splits.
        basis = float(feed.F_mol) * 1000.0
        reboiler_duty = float(mesh.stages[-1].Hnet) / basis
        condenser_duty = float(mesh.stages[0].Hnet) / basis
    except Exception as error:
        return MeshResult(False, False, np.nan, np.nan, np.nan, np.nan,
                          n_stages, feed_stage,
                          f"{type(error).__name__}: {error}"[:120])

    total_light = float(feed.imol[light])
    top, bottom = float(vapour.F_mol), float(liquid.F_mol)
    if not (top > 0.0 and bottom > 0.0):
        return MeshResult(False, False, np.nan, np.nan, np.nan, np.nan,
                          n_stages, feed_stage, "degenerate_product_flow")
    x_distillate = float(vapour.imol[light]) / top
    return MeshResult(
        converged=True,
        separated=bool(abs(x_distillate - problem.z_feed) > SEPARATION_TOL),
        x_distillate=x_distillate,
        x_bottoms=float(liquid.imol[light]) / bottom,
        distillate_split=top / (top + bottom),
        recovery=float(vapour.imol[light]) / total_light if total_light else np.nan,
        n_stages=n_stages,
        feed_stage=feed_stage,
        reason=None,
        reboiler_duty=reboiler_duty,
        condenser_duty=condenser_duty,
    )


def shortfall(result: MeshResult, problem: spec.SeparationSpec) -> dict:
    """How far a simulated design fell short of the separation it was designed for.

    Both products, because a column that misses on one and overshoots on the
    other has not separated anything extra -- it has moved the split. The
    ``distillate_split`` drift says which happened.
    """
    if not result.converged:
        return {
            "mesh_converged": False,
            "mesh_separated": False,
            "mesh_products": False,
            "mesh_reason": result.reason,
            "x_distillate_reached": np.nan,
            "x_bottoms_reached": np.nan,
            "distillate_shortfall": np.nan,
            "bottoms_excess": np.nan,
            "recovery": np.nan,
            "distillate_split": np.nan,
            "reboiler_duty": np.nan,
            "condenser_duty": np.nan,
        }
    return {
        "mesh_converged": True,
        "mesh_separated": result.separated,
        # Whether two products came out at all; see :data:`PRODUCT_TOL`. A
        # column can converge, differ from the feed, and still have sent
        # everything out one end.
        "mesh_products": bool(
            PRODUCT_TOL < result.distillate_split < 1.0 - PRODUCT_TOL
        ),
        "mesh_reason": None,
        "x_distillate_reached": result.x_distillate,
        "x_bottoms_reached": result.x_bottoms,
        # Positive means the distillate came out less pure than specified.
        "distillate_shortfall": problem.x_distillate - result.x_distillate,
        # Positive means the bottoms carried more light key than specified.
        "bottoms_excess": result.x_bottoms - problem.x_bottoms,
        "recovery": result.recovery,
        "distillate_split": result.distillate_split,
        # The energy the design costs, kJ per mole of feed. Reported beside
        # the purity because the two answer different questions: purity says
        # whether the column works, duty says what it costs to run, and an
        # `R_min` error moves the second far more than the first.
        "reboiler_duty": result.reboiler_duty,
        "condenser_duty": result.condenser_duty,
    }
