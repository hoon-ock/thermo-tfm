"""The same design through BioSTEAM's shortcut column.

Memo section 6b step 2. This is the path that lets the paper say the design was
run in a process simulator, and it is also what step 5 needs: the rigorous MESH
check simulates the design this module produced.

**Callable only in the design environment.** ``biosteam``/``thermosteam`` are
deliberately *not* installed in ``thermo-tfm-frozen`` -- that environment
produced every committed Stage 2-3 number and is not worth disturbing for a
column solve, the same reasoning that put Mitra in its own environment. The
imports here are therefore inside the functions, so the module **imports**
anywhere and fails only when a BioSTEAM path is actually called; and
``thermotfm.process.__init__`` leaves it out so nothing pulls it by accident.

    PYTHONPATH=src $CONDA_PREFIX/../thermo-tfm-design/bin/python ...

**How the custom NRTL gets in.** thermosteam builds its activity-coefficient
object as ``Gamma(chemicals)`` -- one argument -- so parameters cannot be passed
at construction. They are baked into a class instead, which
:func:`nrtl_gamma_class` generates. The contract, read off thermosteam 0.55
rather than guessed: ``f`` and ``args`` are **properties** returning a plain
function and a tuple, because ``dew_point.solve_x`` calls
``f(x, T, *args, P=P)`` directly; ``__call__(xs, T, P=...)`` is what everything
else uses; and ``P_dependent`` must exist.

Component order is the order of the chemicals handed to ``tmo.Thermo``, and the
NRTL parameters are indexed the same way, so the two must be built together --
which is why :func:`binary_thermo` returns both.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from thermotfm.generators.nrtl import NRTLParams
from thermotfm.process.mccabe import azeotropes

__all__ = [
    "BioSteamDesign",
    "chemical_id",
    "azeotrope_shift",
    "biosteam_design",
    "biosteam_xy_curve",
    "binary_thermo",
    "nrtl_gamma_class",
    "nrtl_gammas_for_thermosteam",
]

def chemical_id(cas: str) -> str:
    """A thermosteam chemical id derived from the CAS number.

    Derived from the CAS, and **not** a fixed ``"LK"``/``"HK"`` pair, because
    ``tmo.Chemical(..., cache=True)`` caches on the id: two components named
    ``"LK"`` return the *same object*, so the second system silently inherits
    the first system's chemistry. That bug produced R_min of 5.16 against
    BioSTEAM's 0.67 on 1-pentanol + amyl acetate while benzene-toluene -- the
    first system looked at, and the one that populated the cache -- agreed to
    four digits. ``experiments/check_design_agreement.py`` is what caught it.

    A component name cannot be used instead: thermosteam ids must be valid
    identifiers and D2 carries names like "n,n-dimethylacetamide".
    """
    return "C" + str(cas).replace("-", "_")


def nrtl_gammas_for_thermosteam(
    x: np.ndarray,
    T: float,
    a12: float,
    a21: float,
    b12_K: float,
    b21_K: float,
    alpha: float,
    P: float = 101325.0,
) -> np.ndarray:
    """Binary NRTL activity coefficients in thermosteam's calling convention.

    Signature fixed by ``dew_point.solve_x``, which calls
    ``f(x, T, *args, P=P)``. Returns ``gamma``, not ``ln gamma``.

    The algebra is the same as :func:`thermotfm.generators.nrtl.ln_gammas`;
    it is restated here only because that function is vectorised over
    composition while this one is called with a single two-element vector, and
    because thermosteam needs a plain function it can call positionally.
    """
    x = np.asarray(x, dtype=float)
    x1, x2 = float(x[0]), float(x[1])
    tau12 = a12 + b12_K / T
    tau21 = a21 + b21_K / T
    G12 = np.exp(-alpha * tau12)
    G21 = np.exp(-alpha * tau21)
    d1 = x1 + x2 * G21
    d2 = x2 + x1 * G12
    ln_g1 = x2**2 * (tau21 * (G21 / d1) ** 2 + tau12 * G12 / d2**2)
    ln_g2 = x1**2 * (tau12 * (G12 / d2) ** 2 + tau21 * G21 / d1**2)
    return np.exp(np.array([ln_g1, ln_g2]))


def nrtl_gamma_class(params: NRTLParams) -> type:
    """A thermosteam ``ActivityCoefficients`` subclass carrying these parameters."""
    from thermosteam.equilibrium.activity_coefficients import ActivityCoefficients

    stored = (
        float(params.a12), float(params.a21),
        float(params.b12_K), float(params.b21_K), float(params.alpha),
    )

    class _NRTL(ActivityCoefficients):
        __slots__ = ()
        P_dependent = False

        def __init__(self, chemicals) -> None:
            self._chemicals = tuple(chemicals)

        @property
        def f(self):
            return nrtl_gammas_for_thermosteam

        @property
        def args(self):
            return stored

        def __call__(self, xs, T, P: float = 101325.0):
            return self.f(xs, T, *self.args, P=P)

    return _NRTL


def binary_thermo(params: NRTLParams, cas_light: str, cas_heavy: str):
    """A thermosteam ``Thermo`` for the pair, light key **first**.

    Returning the chemicals alongside is not a convenience: the NRTL
    parameters are indexed by position, so whoever holds the parameters must
    hold the ordering they were fitted in.
    """
    import thermosteam as tmo

    if chemical_id(cas_light) == chemical_id(cas_heavy):
        raise ValueError(f"both components resolve to CAS {cas_light}")
    chemicals = tmo.Chemicals(
        [
            tmo.Chemical(chemical_id(cas_light), search_ID=cas_light, cache=True),
            tmo.Chemical(chemical_id(cas_heavy), search_ID=cas_heavy, cache=True),
        ]
    )
    return tmo.Thermo(chemicals, Gamma=nrtl_gamma_class(params)), chemicals


@dataclass(frozen=True)
class BioSteamDesign:
    """BioSTEAM's answer, in the same fields :class:`ColumnDesign` reports.

    ``n_actual_stages`` has no counterpart in the hand construction: it applies
    a tray efficiency, which is a piece of equipment and not a thermodynamic
    consequence, so it is kept out of every comparison and carried only for the
    simulator figure.
    """

    n_stages: int | None
    feed_stage: int | None
    r_min: float | None
    reflux: float | None
    n_actual_stages: float | None
    feasible: bool
    reason: str | None


def biosteam_design(
    params: NRTLParams,
    *,
    cas_light: str,
    cas_heavy: str,
    P_Pa: float,
    z_feed: float,
    x_distillate: float,
    x_bottoms: float,
    reflux_factor: float,
) -> BioSteamDesign:
    """Design the column in BioSTEAM under these NRTL parameters.

    The feed is brought to its bubble point before the column sees it, so the
    feed-line assumption the stage count rests on is actually true rather than
    asserted.

    Failures are returned, not raised. A method's thermodynamics can put the
    azeotrope inside the spec or leave no feasible reflux, and the memo counts
    that as a process failure alongside the stage error -- so a stack trace
    would lose the result.
    """
    import biosteam as bst
    import thermosteam as tmo

    light, heavy = chemical_id(cas_light), chemical_id(cas_heavy)
    thermo, _ = binary_thermo(params, cas_light, cas_heavy)
    tmo.settings.set_thermo(thermo)

    try:
        feed = bst.Stream("feed", T=300.0, P=float(P_Pa))
        feed.imol[light] = float(z_feed)
        feed.imol[heavy] = 1.0 - float(z_feed)
        feed.vle(P=float(P_Pa), V=0.0)

        column = bst.BinaryDistillation(
            "design",
            ins=feed,
            LHK=(light, heavy),
            y_top=float(x_distillate),
            x_bot=float(x_bottoms),
            k=float(reflux_factor),
            P=float(P_Pa),
            partial_condenser=True,
        )
        column.simulate()
    except Exception as error:  # BioSTEAM raises many unrelated types
        return BioSteamDesign(None, None, None, None, None, False,
                              f"{type(error).__name__}: {error}"[:200])

    results = column.design_results
    return BioSteamDesign(
        n_stages=int(results["Theoretical stages"]),
        feed_stage=int(results["Theoretical feed stage"]),
        r_min=float(results["Minimum reflux"]),
        reflux=float(results["Reflux"]),
        n_actual_stages=float(results.get("Actual stages", float("nan"))),
        feasible=True,
        reason=None,
    )


def biosteam_xy_curve(params: NRTLParams, cas_light: str, cas_heavy: str,
                      P_Pa: float, x: np.ndarray) -> np.ndarray:
    """``y1`` along the curve from thermosteam's own bubble point.

    Used only to check :mod:`thermotfm.process.bubble` against the simulator;
    the design paths do not call it.
    """
    import thermosteam as tmo

    thermo, chemicals = binary_thermo(params, cas_light, cas_heavy)
    # `thermo` is passed explicitly. `BubblePoint(chemicals)` alone falls back
    # to `settings.get_default_thermo()`, i.e. whatever was last set globally --
    # which, when this is called in a loop over systems, is the *previous*
    # system's activity-coefficient model. That read as a 0.27 disagreement in
    # y1 between this project's solver and thermosteam's, on parameters that
    # in fact agree to 1e-11.
    bubble = tmo.equilibrium.BubblePoint(chemicals, thermo=thermo)
    out = np.full(np.asarray(x).size, np.nan)
    for i, xi in enumerate(np.asarray(x, dtype=float)):
        if xi <= 0.0:
            out[i] = 0.0
        elif xi >= 1.0:
            out[i] = 1.0
        else:
            out[i] = float(bubble.solve_Ty(np.array([xi, 1.0 - xi]), float(P_Pa))[1][0])
    return out


def azeotrope_shift(
    y1_of, reference_y1_of, *, tolerance: float = 1e-3
) -> tuple[float | None, str]:
    """``delta x1`` between a curve's azeotrope and the reference's.

    This is what memo section 6b asks for in place of S3.6d's boolean, and the
    string says which of the four things happened -- matched, missed, invented,
    or both zeotropic -- because a signed number alone cannot distinguish
    "no azeotrope predicted" from "azeotrope predicted in the right place".
    """
    mine = azeotropes(y1_of)
    theirs = azeotropes(reference_y1_of)
    if not theirs and not mine:
        return 0.0, "both_zeotropic"
    if theirs and not mine:
        return None, "azeotrope_missed"
    if mine and not theirs:
        return None, "azeotrope_invented"
    shift = min((m - t for m in mine for t in theirs), key=abs)
    return float(shift), "matched" if abs(shift) <= tolerance else "shifted"
