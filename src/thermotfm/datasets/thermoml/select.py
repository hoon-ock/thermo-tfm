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

#: The toy-real systems named in docs/RESEARCH_PLAN.md, grouped by the kind of
#: non-ideality each is meant to probe. Deliberately small and classic: every
#: curve can be checked against textbook behaviour by eye.
TARGET_SYSTEMS: tuple[tuple[str, str, str], ...] = (
    ("benzene", "toluene", "near-ideal"),
    ("hexane", "heptane", "near-ideal"),
    ("ethanol", "water", "positive deviation, azeotrope"),
    ("ethanol", "hexane", "positive deviation, azeotrope"),
    ("methanol", "benzene", "positive deviation, azeotrope"),
    ("acetone", "chloroform", "negative deviation"),
    ("acetone", "methanol", "moderate polar"),
    ("ethyl acetate", "ethanol", "moderate polar"),
    ("1-butanol", "water", "partial miscibility nearby"),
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
