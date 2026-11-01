"""Which systems to pull out of the archive, and how to recognise them.

ThermoML identifies compounds by ``sStandardInChIKey`` and carries no CAS
number, so the target list is resolved name -> InChIKey through
:mod:`chemicals` (``search_chemical(name).InChI_key``). Matching on InChIKey
rather than on the free-text ``sCommonName`` avoids the naming chaos in the
archive, where the same compound appears as "ethanol", "ethyl alcohol" and
"EtOH" across different depositors.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import chemicals

#: The toy-real systems, chosen **empirically from the archive** rather than
#: from the textbook list in docs/RESEARCH_PLAN.md.
#:
#: Why the plan's list could not be used. Of its nine classic systems, only
#: four have usable data: ``hexane-heptane`` and ``acetone-chloroform`` have
#: **zero** blocks reporting vapour composition (only density, viscosity and
#: refractive index), and ``1-butanol-water``'s bulk is liquid-liquid
#: equilibrium, not VLE. Those systems were measured in the 1950s-70s, before
#: ThermoML existed in 2003, and NIST did not backfill them. The four that
#: survived are kept here for continuity.
#:
#: Selection rule for the replacements, applied to all 1,495 binary VLE systems
#: in the archive: composition span >= 0.80, at least 50 points surviving the
#: low-pressure conversion filter, then grouped by **measured** mean ``GE/RT``
#: rather than by reputation, and balanced three per band.
#:
#: One limitation this cannot fix: the archive's low-pressure binary VLE is
#: strongly skewed to positive deviation. Across all 80 well-covered systems
#: the most negative mean ``GE/RT`` is only -0.022, so the "negative deviation"
#: family the plan wanted (acetone-chloroform, ``GE/RT`` well below zero) has
#: no representative at any strength. All three weakly negative systems
#: available are included rather than picking a favourite.
TARGET_SYSTEMS: tuple[tuple[str, str, str], ...] = (
    # Weakly negative deviation -- every such system the archive offers.
    ("2-methylbutan-2-ol", "2-methyl-1-propanol", "weak negative deviation"),
    ("tetrahydrofuran", "1-chloropropane", "weak negative deviation"),
    ("methanol", "2-ethoxyethan-1-ol", "weak negative deviation"),
    # Near-ideal.
    ("cyclohexane", "cyclohexene", "near-ideal"),
    ("hex-1-ene", "hexane", "near-ideal"),
    ("benzene", "toluene", "near-ideal"),
    # Moderate positive deviation.
    ("ethanol", "water", "moderate positive, azeotrope"),
    ("acetone", "methanol", "moderate positive, azeotrope"),
    ("ethyl acetate", "ethanol", "moderate positive, azeotrope"),
    # Strong positive deviation.
    ("propan-2-ol", "water", "strong positive, azeotrope"),
    ("ethanol", "2,2,4-trimethylpentane", "strong positive, azeotrope"),
    ("cyclohexane", "ethanol", "strong positive, azeotrope"),
)

#: The plan's original list, kept so the data card can state exactly what was
#: dropped and why. Not used for selection.
PLAN_SYSTEMS_NOT_USED: tuple[tuple[str, str], ...] = (
    ("hexane", "heptane"),            # no vapour-composition blocks at all
    ("acetone", "chloroform"),        # no vapour-composition blocks at all
    ("ethanol", "hexane"),            # 19 points
    ("methanol", "benzene"),          # 17 points
    ("1-butanol", "water"),           # 17 points; bulk of its data is LLE
)


@dataclass(frozen=True)
class TargetSystem:
    """One target binary, with both components resolved to identifiers."""

    name1: str
    name2: str
    family: str
    inchikey1: str
    inchikey2: str
    cas1: str
    cas2: str

    @property
    def label(self) -> str:
        return f"{self.name1}-{self.name2}"

    @property
    def key(self) -> frozenset[str]:
        """Unordered InChIKey pair, for matching a file's component set."""
        return frozenset((self.inchikey1, self.inchikey2))


@lru_cache(maxsize=1)
def target_systems() -> tuple[TargetSystem, ...]:
    """Resolve :data:`TARGET_SYSTEMS` to InChIKeys and CAS numbers."""
    out = []
    for name1, name2, family in TARGET_SYSTEMS:
        c1 = chemicals.search_chemical(name1)
        c2 = chemicals.search_chemical(name2)
        out.append(
            TargetSystem(
                name1=name1, name2=name2, family=family,
                inchikey1=c1.InChI_key, inchikey2=c2.InChI_key,
                cas1=c1.CASs, cas2=c2.CASs,
            )
        )
    return tuple(out)


@lru_cache(maxsize=1)
def systems_by_key() -> dict[frozenset[str], TargetSystem]:
    """InChIKey pair -> target system, for O(1) lookup while sweeping."""
    return {s.key: s for s in target_systems()}


def match_system(inchikey_a: str | None, inchikey_b: str | None) -> TargetSystem | None:
    """Return the target system for a component pair, or ``None``."""
    if inchikey_a is None or inchikey_b is None:
        return None
    return systems_by_key().get(frozenset((inchikey_a, inchikey_b)))
