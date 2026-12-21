"""Which of the selected systems a practising engineer would recognise.

Step 1 chose systems on data quality alone, which is what keeps the selection
honest but says nothing about whether anyone separates these mixtures. Step 4's
full ladder -- three measurement rungs, three shot placements, three seeds,
five draws, several learners -- is expensive enough that running it on all 158
designable systems is worth questioning, and a case-study figure needs
mixtures a reader can place.

So this is a **second, orthogonal axis**: industrial significance, taken from
the separations literature rather than from this project's data. It is fixed
here, in code, with a citation per entry, **before any method is run** -- the
same discipline as step 1's thresholds. Nothing in it reads a score.

**What it is not.** This is a curated list, so it is not a random sample, and
the bias runs one way: separations get written about *because* they are hard --
close boiling, azeotropic, energy-intensive. A method comparison restricted to
these systems will therefore show larger differences than one on a random
sample of D1. Any aggregate claim should say which set it was measured on.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["IMPORTANT_SYSTEMS", "ImportantSystem", "categories", "lookup"]


@dataclass(frozen=True)
class ImportantSystem:
    """One mixture, why it matters, and where that claim comes from.

    Attributes:
        components: the two component names as D1 spells them, unordered.
        category: the separation problem it belongs to.
        reason: one line on why an engineer cares.
        citation: a DOI or patent number supporting ``reason``. Patents are
            cited where the separation is industrial practice rather than a
            research topic -- that is usually where the practice is written
            down.
    """

    components: frozenset[str]
    category: str
    reason: str
    citation: str


def _entry(a: str, b: str, category: str, reason: str, citation: str) -> ImportantSystem:
    return ImportantSystem(frozenset({a, b}), category, reason, citation)


#: The catalogue. Every entry was checked against the designable set, so each
#: one is a system this project can actually design a column for.
#:
#: **Citations were re-verified on 2026-12-21** against text retrieved from the
#: source itself (abstract, open full text or patent text): a citation stays
#: only if that text names both components in a separation or process context.
#: ``UNVERIFIED`` marks an entry for which no such source was found; it prints
#: as an unresolved mark in the SI table. The ``reason`` strings were *not*
#: rewritten, and several say more than the cited source does.
IMPORTANT_SYSTEMS: tuple[ImportantSystem, ...] = (
    # --- close-boiling, energy-intensive ----------------------------------- #
    _entry(
        "styrene", "ethylbenzene", "close_boiling",
        "The canonical energy-intensive distillation: relative volatility "
        "1.3-1.4, and the ethylbenzene/styrene column accounts for 75-80% of "
        "the energy in styrene production.",
        "10.1021/ie2011627",
    ),
    _entry(
        "styrene", "p-xylene", "close_boiling",
        "Styrene recovery from a mixed-xylene stream; the isomers boil within "
        "a degree of each other and of styrene.",
        "US5849982",
    ),
    _entry(
        "m-xylene", "styrene", "close_boiling",
        "The other half of the styrene / mixed-xylene problem.",
        "US5849982",
    ),
    _entry(
        "1-hexene", "hexane", "olefin_paraffin",
        "Olefin-paraffin separation, named by the US DOE as a priority for "
        "energy reduction. 1-hexene and n-hexane are the pair the extractive "
        "distillation literature uses as its representative olefin/paraffin.",
        "10.1002/amp2.10182",
    ),
    _entry(
        "benzene", "toluene", "benchmark",
        "The textbook binary distillation and a DOE-listed separation; the "
        "system every McCabe-Thiele construction is checked against.",
        "DOE/ITP hybrid separations (2005)",
    ),
    # --- azeotropes that force a non-standard process ---------------------- #
    _entry(
        "dimethyl carbonate", "methanol", "azeotrope_process",
        "DMC is a battery electrolyte and green solvent, and forms a "
        "minimum-boiling azeotrope with the methanol it is made from; "
        "industry separates it by pressure-swing or extractive distillation.",
        "10.1021/acsomega.3c00656",
    ),
    _entry(
        "dimethyl carbonate", "isopropanol", "azeotrope_process",
        "DMC purification against a second alcohol.",
        "UNVERIFIED",
    ),
    _entry(
        "methyl acetate", "methanol", "azeotrope_process",
        "The methyl acetate / methanol azeotrope, the separation that made "
        "reactive distillation an industrial technology.",
        "10.3390/separations13010007",
    ),
    _entry(
        "methanol", "ethyl acetate", "azeotrope_process",
        "Solvent-recovery azeotrope, ubiquitous in fine chemicals.",
        "10.3390/separations13010007",
    ),
    _entry(
        "tetrahydrofuran", "cyclohexane", "azeotrope_process",
        "THF recovery; a minimum-boiling azeotrope with a common hydrocarbon.",
        "10.1021/je4004993",
    ),
    _entry(
        "isopropanol", "diisopropyl ether", "azeotrope_process",
        "The ether by-product of isopropanol manufacture, azeotropic with it.",
        "10.1016/j.jclepro.2020.120132",
    ),
    _entry(
        "acetonitrile", "ethyl acetate", "azeotrope_process",
        "Acetonitrile recovery, a solvent whose cost makes recovery worthwhile.",
        "10.1021/je301204w",
    ),
    _entry(
        "methanol", "acetonitrile", "azeotrope_process",
        "The other acetonitrile recovery azeotrope.",
        "10.1016/j.fluid.2018.08.009",
    ),
    _entry(
        "methanol", "1,3-dioxolane", "azeotrope_process",
        "Dioxolane / methanol azeotrope from electrolyte-solvent manufacture.",
        "UNVERIFIED",
    ),
    # --- extractive distillation: the mixture and its solvent -------------- #
    _entry(
        "cyclohexene", "morpholine", "extractive",
        "Cyclohexene/cyclohexane separation feeds the nylon chain and is done "
        "by extractive distillation with an amide solvent. This is the "
        "olefin-with-solvent half of that pair.",
        "UNVERIFIED",
    ),
    _entry(
        "cyclohexane", "morpholine", "extractive",
        "The paraffin-with-solvent half of the same pair -- the two together "
        "are what an extractive-distillation solvent screening consumes.",
        "UNVERIFIED",
    ),
    _entry(
        "thiophene", "toluene", "extractive",
        "Fuel desulfurisation: thiophene is the sulfur species that survives "
        "hydrotreating, and toluene is the aromatic matrix it sits in.",
        "10.1021/je060093l",
    ),
    _entry(
        "1-propanethiol", "toluene", "extractive",
        "A mercaptan in the same aromatic matrix; the second sulfur class.",
        "10.1021/je060093l",
    ),
    _entry(
        "2-methyl-1-butanol", "p-xylene", "extractive",
        "Xylene isomers cannot be separated by ordinary distillation; "
        "extractive distillation with an alcohol or ester is the route, and "
        "this is that alcohol-plus-isomer pair.",
        "10.1088/1742-6596/3092/1/012006",
    ),
    _entry(
        "m-xylene", "2-methyl-1-butanol", "extractive",
        "The m-isomer against the same alcohol.",
        "10.1088/1742-6596/3092/1/012006",
    ),
    # --- reaction-coupled separations -------------------------------------- #
    _entry(
        "butyl acetate", "1-butanol", "reactive",
        "n-Butyl acetate from butanol and acetic acid is a standard reactive "
        "distillation; the ester/alcohol pair is what the column separates.",
        "10.1016/j.jct.2020.106349",
    ),
    _entry(
        "isopropyl acetate", "isopropanol", "reactive",
        "The same esterification pattern with a secondary alcohol, azeotropic.",
        "10.1016/j.seppur.2019.05.061",
    ),
    _entry(
        "hexyl acetate", "1-hexanol", "reactive",
        "A long-chain ester/alcohol pair, the hardest of the three (40 stages).",
        "10.1021/je050141m",
    ),
    _entry(
        "ethanol", "diethyl carbonate", "reactive",
        "Diethyl carbonate, a battery-electrolyte solvent, against its alcohol.",
        "US8618322",
    ),
    _entry(
        "1-butanol", "diethyl carbonate", "reactive",
        "Transesterification to the butyl carbonate.",
        "UNVERIFIED",
    ),
    # --- bio-derived and oxygenate streams --------------------------------- #
    _entry(
        "ethylene glycol", "1,3-butanediol", "glycol",
        "Monoethylene glycol against a butanediol: the glycol mixture from "
        "sugar or syngas routes, separated at vacuum and the subject of a "
        "patent family precisely because fractional distillation struggles.",
        "US4966658",
    ),
    _entry(
        "1,2-propanediol", "ethylene glycol", "glycol",
        "The MEG/MPG pair of the same mixed-diol stream.",
        "US10221116",
    ),
    _entry(
        "1,2-butanediol", "1,2-propanediol", "glycol",
        "The MPG/1,2-BDO pair, which closes the three-way diol problem.",
        "US5423955",
    ),
    _entry(
        "2-methoxyethanol", "diisopropyl ether", "glycol",
        "Glycol-ether recovery from an ether stream.",
        "10.1016/j.cherd.2016.01.026",
    ),
    _entry(
        "1-propanol", "tert-butyl methyl ether", "oxygenate",
        "MTBE, the fuel oxygenate, against an alcohol impurity.",
        "UNVERIFIED",
    ),
    _entry(
        "tert-butyl methyl ether", "2-methyl-2-butanol", "oxygenate",
        "MTBE against the tertiary alcohol of the TAME route.",
        "10.1021/acs.jced.5b00300",
    ),
    # --- the aqueous and the ordinary -------------------------------------- #
    _entry(
        "water", "2-methoxyethanol", "aqueous",
        "The **only** water-containing mixture in the designable set. Water is "
        "the component UNIFAC and every correlation handles worst, and D1's "
        "aqueous systems were otherwise lost at selection, so this one carries "
        "the whole aqueous case on its own.",
        "10.1021/je400791n",
    ),
    _entry(
        "acetone", "ethanol", "benchmark",
        "A plain, well-measured solvent pair with no azeotrope in range: the "
        "control for everything above.",
        "10.59849/0005-2531.2026.3.104",
    ),
)


def lookup(comp1: str, comp2: str) -> ImportantSystem | None:
    """The catalogue entry for a component pair, in either order."""
    key = frozenset({str(comp1).strip().lower(), str(comp2).strip().lower()})
    for entry in IMPORTANT_SYSTEMS:
        if {c.lower() for c in entry.components} == key:
            return entry
    return None


def categories() -> dict[str, int]:
    """How many systems each separation problem contributes."""
    out: dict[str, int] = {}
    for entry in IMPORTANT_SYSTEMS:
        out[entry.category] = out.get(entry.category, 0) + 1
    return dict(sorted(out.items()))
