"""Descriptors for a fictitious component, from its latent properties.

Framing B gives a TFM 20 descriptors per component instead of nothing, so the
prior has to emit them. `datasets/descriptors.py` only computes descriptors
*from real molecules* with RDKit; there is no molecule here to compute from, so
this maps the latent properties the generators already sample
(:class:`~thermotfm.generators.base.LatentComponent`: molar volume, polarity,
H-bond donor, H-bond acceptor) onto the same 20 names.

That is the direction plan Section 7 asks for -- "sample latent properties per
component; observed descriptors = noisy functions of latent properties" -- and
the latent layer's own docstring was written for it: "Framing A never exposes
them as columns ... so that Stage 2's Framing B descriptor generator can reuse
this layer unchanged."

**These maps are physics, not a fit to D2.** Under the leakage rule recorded on
2026-11-05 the generator may not be calibrated against evaluation data, so the
coefficients below come from how the descriptors are defined and from the
latent ranges already in use (molar volume 16-300 cm3/mol, the three 0-1
scores), not from D2's descriptor statistics. `s32_descriptor_distributions.csv`
compares the two **as a diagnostic that is never fed back**.

Three properties of the real block are reproduced on purpose, because a sampler
that missed them would be trivially separable from real data:

* **Nine of the twenty are small non-negative integers.** Drawing them
  continuously would be visible immediately, and a quantile-based TFM
  tokenises a near-integer column differently from a smooth one.
* **The block is strongly collinear** -- size drives `MolWt`,
  `HeavyAtomCount`, `LabuteASA`, `MolMR`, `Chi0v` and `BertzCT` together. That
  falls out of sharing a latent driver rather than being imposed.
* **Degenerate values are real.** Methane- and water-like molecules give
  `BalabanJ`, `BertzCT`, `MolMR`, `Chi0v` of exactly 0, so nothing here is
  clipped up into a "nice" range.

Noise is per component and modest: the map has to stay learnable, or the prior
teaches a model to ignore 40 of its 42 columns, but it must not be exactly
invertible or the task is a lookup rather than chemistry.
"""

from __future__ import annotations

import numpy as np

from thermotfm.datasets.descriptors import DESCRIPTOR_NAMES
from thermotfm.generators.base import LatentComponent

__all__ = [
    "INTEGER_DESCRIPTORS",
    "SYNTHETIC_FAMILIES",
    "descriptor_values",
    "family_of_latents",
]

#: Descriptors that are counts. RDKit returns these as whole numbers, so a
#: continuous draw would be separable from real data at a glance.
INTEGER_DESCRIPTORS = frozenset(
    {
        "HeavyAtomCount",
        "NHOHCount",
        "NOCount",
        "NumAromaticRings",
        "NumHAcceptors",
        "NumHDonors",
        "NumHeteroatoms",
        "NumRotatableBonds",
        "RingCount",
    }
)

#: Coarse chemical classes, derived from the latents rather than from SMARTS.
#: `CrossSystemTask(holdout="family")` needs a family column; on synthetic data
#: it has to come from somewhere, and the latents are what defines a fictitious
#: molecule's chemistry.
SYNTHETIC_FAMILIES = (
    "apolar",
    "weakly_polar",
    "polar_aprotic",
    "protic",
    "associating",
)


def family_of_latents(c: LatentComponent) -> str:
    """A chemical family for a fictitious component.

    The cuts mirror the archetypes `sample_component` already builds through
    its shared `class_score`: non-polar, polar aprotic, protic. "associating"
    splits off the strongly self-associating tail (water- and glycol-like),
    which is the family real data treats as its own hard case.
    """
    if c.hb_donor > 0.0 and c.self_association > 0.25:
        return "associating"
    if c.hb_donor > 0.0:
        return "protic"
    if c.polarity > 0.55:
        return "polar_aprotic"
    if c.polarity > 0.25:
        return "weakly_polar"
    return "apolar"


#: cm3/mol of liquid molar volume per heavy atom, and the volume at which a
#: molecule has exactly one. Both are fixed against real solvents rather than
#: against D2: water 18.0/1, methanol 40.7/2, ethanol 58.7/3, acetone 74.0/4,
#: chloroform 80.7/4, benzene 89.4/6, ethyl acetate 98.5/6, toluene 106.9/7,
#: hexane 131.6/6, heptane 147.5/7. Over those ten the divisor below is
#: accurate to 0.56 heavy atoms on average; 15.5 would give 0.83 and
#: systematically over-count. Aromatics pack more densely and come out low,
#: which the ring term partly absorbs.
VOLUME_PER_HEAVY_ATOM_CM3 = 20.0
MIN_MOLAR_VOLUME_CM3 = 18.0


def _heavy_atoms(volume: float) -> float:
    """Heavy-atom count from molar volume."""
    return 1.0 + (volume - MIN_MOLAR_VOLUME_CM3) / VOLUME_PER_HEAVY_ATOM_CM3


def descriptor_values(
    rng: np.random.Generator, component: LatentComponent
) -> dict[str, float]:
    """The 20 descriptors for one fictitious component, keyed by bare name.

    Returns bare names (``MolWt``), not prefixed ones; the caller decides
    whether they are ``c1_`` or ``c2_``.
    """
    v = float(component.molar_volume_cm3_mol)
    pol = float(component.polarity)
    don = float(component.hb_donor)
    acc = float(component.hb_acceptor)

    def jitter(scale: float) -> float:
        return float(rng.normal(0.0, scale))

    # -- size block. One latent drives all of these, which is where the real
    #    block's collinearity (Chi0v~MolMR 0.98) comes from.
    heavy = max(1.0, _heavy_atoms(v) * (1.0 + jitter(0.06)))
    # Heavier atoms per carbon as the molecule gets more polar (O and N).
    mean_atomic_mass = 13.2 + 5.0 * pol + jitter(0.4)
    mol_wt = max(16.0, heavy * mean_atomic_mass)
    labute_asa = max(0.0, 6.1 * heavy * (1.0 + jitter(0.05)))
    mol_mr = max(0.0, 3.9 * heavy * (1.0 - 0.15 * pol) * (1.0 + jitter(0.07)))
    chi0v = max(0.0, 0.62 * heavy * (1.0 + jitter(0.08)))

    # -- shape and branching. Rings and aromaticity are rare in solvents and
    #    are drawn as events, not as smooth functions.
    n_rings = float(rng.random() < 0.22 * (0.4 + pol)) + float(rng.random() < 0.06)
    n_aromatic = float(n_rings > 0 and rng.random() < 0.55)
    # A ring consumes rotatable bonds; a long chain supplies them.
    rot = max(0.0, 0.55 * (heavy - 2.0) * (1.0 - 0.6 * min(1.0, n_rings)) + jitter(0.8))
    # sp3 fraction falls with aromaticity.
    frac_csp3 = float(np.clip(0.95 - 0.55 * n_aromatic + jitter(0.12), 0.0, 1.0))

    # -- polarity and H-bonding block.
    n_hdonors = float(np.round(don * 2.6 + jitter(0.25))) if don > 0 else 0.0
    n_hdonors = max(0.0, n_hdonors)
    n_haccept = max(n_hdonors, float(np.round(acc * 3.1 + jitter(0.3))))
    # NOCount counts N and O; every donor and most acceptors are one.
    n_o = max(n_haccept, float(np.round(acc * 3.3 + 0.4 * n_hdonors + jitter(0.3))))
    n_hetero = max(n_o, float(np.round(n_o + pol * 0.9 + jitter(0.4))))
    nhoh = n_hdonors
    # TPSA is ~20 A^2 per O and ~26 per NH, and is exactly 0 for an alkane.
    tpsa = max(0.0, 19.5 * (n_o - n_hdonors) + 25.5 * n_hdonors + jitter(1.5))
    # logP rises with size and falls hard with polarity.
    mol_logp = 0.52 * heavy - 4.6 * pol - 1.7 * don + jitter(0.35)

    # -- topological indices. BertzCT grows superlinearly with size and with
    #    branching/aromaticity; BalabanJ is ~0 for a single atom.
    bertz = max(0.0, (2.4 * (heavy - 1.0) ** 1.45) * (1.0 + 0.8 * n_aromatic) * (1.0 + jitter(0.15)))
    balaban = 0.0 if heavy < 2 else max(0.0, 2.9 - 0.35 * min(1.0, n_rings) + jitter(0.35))
    kappa2 = max(0.0, 0.55 * (heavy - 1.0) * (1.0 - 0.35 * min(1.0, n_rings)) + jitter(0.3))
    hall_kier = -0.30 - 0.52 * n_aromatic - 0.18 * min(1.0, n_rings) + 0.35 * frac_csp3 + jitter(0.16)

    values = {
        "BalabanJ": balaban,
        "BertzCT": bertz,
        "Chi0v": chi0v,
        "FractionCSP3": frac_csp3,
        "HallKierAlpha": hall_kier,
        "HeavyAtomCount": heavy,
        "Kappa2": kappa2,
        "LabuteASA": labute_asa,
        "MolLogP": mol_logp,
        "MolMR": mol_mr,
        "MolWt": mol_wt,
        "NHOHCount": nhoh,
        "NOCount": n_o,
        "NumAromaticRings": n_aromatic,
        "NumHAcceptors": n_haccept,
        "NumHDonors": n_hdonors,
        "NumHeteroatoms": n_hetero,
        "NumRotatableBonds": rot,
        "RingCount": n_rings,
        "TPSA": tpsa,
    }
    out = {}
    for name in DESCRIPTOR_NAMES:
        value = float(values[name])
        if name in INTEGER_DESCRIPTORS:
            value = float(max(0, int(round(value))))
        out[name] = value
    if set(out) != set(DESCRIPTOR_NAMES):
        raise AssertionError("descriptor set does not match DESCRIPTOR_NAMES")
    return out
