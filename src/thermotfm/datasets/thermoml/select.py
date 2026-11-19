"""Which systems to pull out of the archive, and how to recognise them."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import chemicals

#: The toy-real systems, chosen **empirically from the archive** rather than
#: from the textbook list in the project's system list.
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
    ("hexane", "heptane"), # no vapour-composition blocks at all
    ("acetone", "chloroform"), # no vapour-composition blocks at all
    ("ethanol", "hexane"), # 19 points
    ("methanol", "benzene"), # 17 points
    ("1-butanol", "water"), # 17 points; bulk of its data is LLE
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
