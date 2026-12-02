"""The model-free reference curve: a smooth x-y diagram from measured points.

Memo section 2 option A. The design quantities for a binary at fixed pressure
are set by the isobaric x-y curve, so the true design can be read off the
measurements without a thermodynamic model and without a simulator. That
matters because any model-based reference would favour whichever method shares
its functional form.

**What is smoothed is the relative volatility, not ``y1`` itself.** Fitting
``y1(x1)`` directly has to be told the endpoints and told to stay monotone;
fitting

    ln alpha_12 = ln[ y1 (1 - x1) / ((1 - y1) x1) ]

gets both for free. ``alpha`` is finite and smooth at both pure limits, where
it tends to the limiting relative volatilities, and inverting

    y1 = alpha x1 / (1 + (alpha - 1) x1)

returns ``y1(0) = 0`` and ``y1(1) = 1`` exactly and monotonically for any
``alpha > 0``, which a polynomial in ``y1`` cannot promise. The azeotrope is
then ``alpha = 1`` -- a root of the fitted polynomial, so it comes out as a
**location** rather than the boolean S3.6d left open.

Smoothing is a choice, so it is checked rather than asserted: the residual
bootstrap in :func:`bootstrap_spread` reports how far the curve itself moves
under the measurement scatter, and the selection in
:mod:`thermotfm.process.selection` refuses a system whose reference is not
steady. Raising the polynomial cap from 3 to 6 moves the median bootstrap
spread of ``y1`` by under 0.0005, so the cap is not load-bearing.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

__all__ = [
    "DEFAULT_MAX_ORDER",
    "DEFAULT_N_BOOTSTRAP",
    "BootstrapSpread",
    "XYReference",
    "bootstrap_spread",
    "fit_reference",
    "ln_alpha_measured",
    "stable_seed",
    "y1_from_ln_alpha",
]

#: Highest polynomial order in ``x1`` the order search may choose. BIC picks
#: order 4 for about half of the eligible systems, so the cap is active -- see
#: the module docstring for why that does not matter.
DEFAULT_MAX_ORDER = 4

#: Residual resamples per system. 200 settles the spreads below to their third
#: digit, which is two orders finer than the thresholds that read them.
DEFAULT_N_BOOTSTRAP = 200

#: Composition grid the bootstrap spread of ``y1`` is measured on. Kept off the
#: pure limits, where every resample agrees by construction and the spread is
#: zero whatever the data says.
_SPREAD_GRID = np.linspace(0.02, 0.98, 97)

#: An azeotrope root must sit this far inside ``(0, 1)``. A root against the
#: wall is the polynomial's tail, not a measured azeotrope.
_ROOT_MARGIN = 0.005


def ln_alpha_measured(x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
    """``ln alpha_12`` from measured compositions alone -- no ``Psat``, no model."""
    x1 = np.asarray(x1, dtype=float)
    y1 = np.asarray(y1, dtype=float)
    # A composition at a pure limit gives a non-finite result rather than an
    # error: callers check finiteness and say so in their own terms.
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log((y1 * (1.0 - x1)) / ((1.0 - y1) * x1))


def y1_from_ln_alpha(x1: np.ndarray, ln_alpha: np.ndarray) -> np.ndarray:
    """Invert the definition of ``alpha`` back to a vapour composition."""
    x1 = np.asarray(x1, dtype=float)
    alpha = np.exp(np.asarray(ln_alpha, dtype=float))
    return alpha * x1 / (1.0 + (alpha - 1.0) * x1)


def stable_seed(system_id: str, *, base: int = 0) -> int:
    """A seed that depends on the system, not on the order systems are visited.

    ``hash`` is salted per interpreter, so a selection keyed on it would not
    reproduce between runs. SHA-256 of the id does.
    """
    digest = hashlib.sha256(f"{base}:{system_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _azeotrope_roots(coeffs: np.ndarray) -> list[float]:
    """Compositions inside ``(0, 1)`` where the fitted ``alpha`` crosses 1."""
    roots = np.roots(coeffs) if coeffs.size > 1 else np.array([])
    return sorted(
        float(r.real)
        for r in roots
        if abs(r.imag) < 1e-9 and _ROOT_MARGIN < r.real < 1.0 - _ROOT_MARGIN
    )


def _bic(n: int, rss: float, n_params: int) -> float:
    return n * np.log(max(rss / n, 1e-300)) + n_params * np.log(n)


@dataclass(frozen=True)
class XYReference:
    """A smoothed isobaric x-y curve, with the azeotrope it implies.

    Attributes:
        coeffs: ``numpy.polyfit`` coefficients of ``ln alpha_12`` in ``x1``.
        order: polynomial order chosen by BIC.
        resid_sd: residual std of the fit, in ``ln alpha`` units. The measured
            scatter the bootstrap resamples.
        residuals: the fit residuals themselves, kept because the bootstrap
            resamples them and recomputing them from the smoothed curve would
            return zero.
        x_azeotrope: the single interior ``alpha = 1`` crossing, or ``None``
            when there is none.
        n_roots: how many crossings were found. Anything but 0 or 1 is a
            malformed curve and the selection rejects it.
        T_K: measured temperatures, ordered by ``x1``, for the bubble-T
            interpolation the separation spec needs.
        x1: the compositions those temperatures were measured at.
    """

    coeffs: np.ndarray
    order: int
    resid_sd: float
    residuals: np.ndarray
    x_azeotrope: float | None
    n_roots: int
    T_K: np.ndarray
    x1: np.ndarray

    def ln_alpha(self, x1: np.ndarray) -> np.ndarray:
        return np.polyval(self.coeffs, np.asarray(x1, dtype=float))

    def y1(self, x1: np.ndarray) -> np.ndarray:
        return y1_from_ln_alpha(x1, self.ln_alpha(x1))

    def bubble_T(self, x1: np.ndarray) -> np.ndarray:
        """Measured bubble temperature, linearly interpolated in ``x1``.

        Linear on purpose: this feeds the light-key decision and nothing is
        differentiated, so a smoother interpolant would add an assumption
        without changing an answer.
        """
        return np.interp(np.asarray(x1, dtype=float), self.x1, self.T_K)


@dataclass(frozen=True)
class BootstrapSpread:
    """How far the reference moves under the measurement scatter.

    Attributes:
        y1_max_sd: largest std of ``y1`` over :data:`_SPREAD_GRID`.
        x_azeotrope_sd: std of the azeotrope location, or ``nan`` when the
            resamples do not agree that there is one.
        azeotrope_agreement: fraction of resamples finding exactly one
            crossing. A system near the zeotropic boundary scores low here, and
            that is the honest reading of "we cannot tell".
    """

    y1_max_sd: float
    x_azeotrope_sd: float
    azeotrope_agreement: float


def fit_reference(
    x1: np.ndarray,
    y1: np.ndarray,
    T_K: np.ndarray,
    *,
    max_order: int = DEFAULT_MAX_ORDER,
) -> XYReference:
    """Smooth one measured isobaric series into a reference curve.

    The order is chosen by BIC among ``1..max_order``, and an order is only
    offered at all when the series has at least three points more than it has
    parameters, so the fit is never near-interpolating.
    """
    x1 = np.asarray(x1, dtype=float)
    y1 = np.asarray(y1, dtype=float)
    ln_alpha = ln_alpha_measured(x1, y1)
    if not np.all(np.isfinite(ln_alpha)):
        raise ValueError("ln alpha is not finite: y1 must lie strictly in (0, 1)")

    best_order, best_bic = 1, np.inf
    for order in range(1, int(max_order) + 1):
        if x1.size < order + 4:
            break
        coeffs = np.polyfit(x1, ln_alpha, order)
        rss = float(np.sum((ln_alpha - np.polyval(coeffs, x1)) ** 2))
        score = _bic(x1.size, rss, order + 1)
        if score < best_bic:
            best_order, best_bic = order, score

    coeffs = np.polyfit(x1, ln_alpha, best_order)
    residuals = ln_alpha - np.polyval(coeffs, x1)
    roots = _azeotrope_roots(coeffs)
    return XYReference(
        coeffs=coeffs,
        order=best_order,
        resid_sd=float(np.std(residuals, ddof=0)),
        residuals=residuals,
        x_azeotrope=roots[0] if len(roots) == 1 else None,
        n_roots=len(roots),
        T_K=np.asarray(T_K, dtype=float),
        x1=x1,
    )


def bootstrap_spread(
    ref: XYReference,
    *,
    system_id: str,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = 0,
) -> BootstrapSpread:
    """Resample the fit residuals and refit, to price the reference's own noise.

    Residuals are resampled with replacement and added back to the fitted
    curve, at the measured compositions and at the chosen order. So this asks
    "how much of this curve is the measurement scatter?" and nothing else -- it
    does not reselect the order, which would mix model choice into a number
    meant to report noise.
    """
    rng = np.random.default_rng(stable_seed(system_id, base=seed))
    fitted = ref.ln_alpha(ref.x1)

    curves = np.empty((int(n_bootstrap), _SPREAD_GRID.size), dtype=float)
    locations = np.full(int(n_bootstrap), np.nan, dtype=float)
    for i in range(int(n_bootstrap)):
        drawn = rng.choice(ref.residuals, size=ref.x1.size, replace=True)
        resampled = np.polyfit(ref.x1, fitted + drawn, ref.order)
        curves[i] = y1_from_ln_alpha(_SPREAD_GRID, np.polyval(resampled, _SPREAD_GRID))
        roots = _azeotrope_roots(resampled)
        if len(roots) == 1:
            locations[i] = roots[0]

    found = np.isfinite(locations)
    return BootstrapSpread(
        y1_max_sd=float(np.max(curves.std(axis=0, ddof=0))),
        x_azeotrope_sd=(
            float(np.std(locations[found], ddof=0)) if found.sum() > 1 else float("nan")
        ),
        azeotrope_agreement=float(found.mean()),
    )
