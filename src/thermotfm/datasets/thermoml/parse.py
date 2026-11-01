"""Parse the NIST ThermoML archive into binary VLE datasets.

No maintained ThermoML parser exists on PyPI, so this one is written against
the archive's own files and ``ThermoML.xsd``.

Archive layout
--------------
``ThermoML.v2020-09-30.tgz`` unpacks to 11,923 XML files (with JSON mirrors)
under DOI-prefix directories. Each file is a ``DataReport`` holding one
publication::

    DataReport
      Citation              sDOI, sTitle, sAuthor, yrPubYr
      Compound*             RegNum/nOrgNum (file-local id), sStandardInChIKey
      PureOrMixtureData*    one measurement block
        Component*          RegNum/nOrgNum -- which compounds take part
        Property*           nPropNumber + ePropName + PropPhaseID (measured)
        Constraint*         held fixed for the whole block
        Variable*           nVarNumber + type (varies row to row)
        NumValues*          one row: VariableValue* + PropertyValue*

Compounds carry **no CAS number** -- only ``sStandardInChIKey``. Mapping to CAS
goes through :mod:`chemicals` (see :mod:`~thermotfm.datasets.thermoml.select`).

The sibling-block problem
-------------------------
A single VLE experiment is **split across sibling blocks** that each report one
property against the same conditions. An isobaric ethanol-water set appears as:

================  ====================================  ==========  ==========
block             property                              constraint  variable
================  ====================================  ==========  ==========
#1                Boiling temperature at pressure P, K  P = 101.3   x1
#2                Mole fraction [Gas]                   P = 101.3   x1
================  ====================================  ==========  ==========

Neither block alone has all of ``(T, P, x1, y1)``, so a naive per-block scan
finds **zero** usable VLE sets across all nine target systems. Joining siblings
that share components, constraints and row-by-row variable values recovers
them. :func:`join_vle_blocks` does that.

Isothermal sets follow the mirrored pattern: one block reports
``Vapor or sublimation pressure, kPa`` and its sibling ``Mole fraction [Gas]``,
both against ``(x1, T)``.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

NS = {"t": "http://www.iupac.org/namespaces/ThermoML"}

# --- ThermoML enumeration strings this module keys on ------------------------
PROP_VAPOR_PRESSURE = "Vapor or sublimation pressure, kPa"
PROP_BOILING_T = "Boiling temperature at pressure P, K"
PROP_MOLE_FRACTION = "Mole fraction"
PROP_ACTIVITY_COEFF = "Activity coefficient"
PHASE_GAS = "Gas"
TYPE_TEMPERATURE = "Temperature, K"
TYPE_PRESSURE = "Pressure, kPa"
TYPE_MOLE_FRACTION = "Mole fraction"

KPA_TO_PA = 1000.0


@dataclass(frozen=True)
class Compound:
    """One compound declared in a file, identified by its InChIKey."""

    org_num: str
    inchikey: str | None
    name: str | None


@dataclass(frozen=True)
class Quantity:
    """A property, constraint or variable, with the component it refers to."""

    #: ThermoML enumeration string, e.g. ``"Mole fraction"``.
    kind: str
    #: Phase label, e.g. ``"Gas"``. ``None`` for constraints and variables.
    phase: str | None = None
    #: ``nOrgNum`` of the component this refers to; ``None`` if system-wide.
    org_num: str | None = None
    #: Identifier within the block (``nPropNumber`` / ``nVarNumber``).
    number: str | None = None
    #: Fixed value, constraints only.
    value: float | None = None


@dataclass
class DataBlock:
    """One ``PureOrMixtureData`` element."""

    source_file: str
    doi: str | None
    block_number: str | None
    compounds: dict[str, Compound]
    component_org_nums: tuple[str, ...]
    properties: tuple[Quantity, ...]
    constraints: tuple[Quantity, ...]
    variables: tuple[Quantity, ...]
    #: Each row maps ``nVarNumber -> value`` and ``nPropNumber -> value``.
    rows: tuple[tuple[dict[str, float], dict[str, float]], ...]

    @property
    def n_components(self) -> int:
        return len(self.component_org_nums)

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    def constraint_signature(self) -> tuple[tuple[str, str | None, float | None], ...]:
        """Constraints as a hashable key, for matching sibling blocks."""
        return tuple(sorted((c.kind, c.org_num, c.value) for c in self.constraints))

    def variable_signature(self) -> tuple[tuple[str, str | None], ...]:
        """Variable definitions as a hashable key, in declaration order."""
        return tuple((v.kind, v.org_num) for v in self.variables)

    def variable_values(self) -> tuple[tuple[float, ...], ...]:
        """Row-by-row variable values, in variable declaration order."""
        order = [v.number for v in self.variables]
        return tuple(tuple(row[0].get(n, float("nan")) for n in order) for row in self.rows)

    def find_property(self, kind: str, phase: str | None = None) -> Quantity | None:
        for p in self.properties:
            if p.kind == kind and (phase is None or p.phase == phase):
                return p
        return None

    def find_constraint(self, kind: str) -> Quantity | None:
        return next((c for c in self.constraints if c.kind == kind), None)

    def find_variable(self, kind: str) -> Quantity | None:
        return next((v for v in self.variables if v.kind == kind), None)


@dataclass
class VLEDataset:
    """A binary VLE dataset with all of ``T``, ``P``, ``x1`` and ``y1``.

    Assembled from one or more sibling :class:`DataBlock`\\ s. ``x1``/``y1``
    refer to ``component1_org_num``; SI units throughout.
    """

    source_file: str
    doi: str | None
    component1: Compound
    component2: Compound
    T_K: tuple[float, ...]
    P_Pa: tuple[float, ...]
    x1: tuple[float, ...]
    y1: tuple[float, ...]
    #: ``"isobaric"`` (P fixed, T measured) or ``"isothermal"`` (T fixed or varied, P measured).
    mode: str = "unknown"
    block_numbers: tuple[str, ...] = field(default_factory=tuple)

    def __len__(self) -> int:
        return len(self.x1)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def _type_text(element: ET.Element | None) -> tuple[str | None, str | None]:
    """Return ``(kind, org_num)`` from a ConstraintType / VariableType element."""
    if element is None:
        return None, None
    kind = next((child.text for child in element), None)
    return kind, None


def _quantity_from_property(prop: ET.Element) -> Quantity | None:
    name = next((e.text for e in prop.iter() if e.tag.endswith("ePropName")), None)
    if name is None:
        return None
    return Quantity(
        kind=name,
        phase=prop.findtext("t:PropPhaseID/t:ePropPhase", namespaces=NS),
        org_num=prop.findtext(".//t:RegNum/t:nOrgNum", namespaces=NS),
        number=prop.findtext("t:nPropNumber", namespaces=NS),
    )


def _quantity_from_constraint(con: ET.Element) -> Quantity | None:
    kind, _ = _type_text(con.find("t:ConstraintID/t:ConstraintType", NS))
    if kind is None:
        return None
    raw = con.findtext("t:nConstraintValue", namespaces=NS)
    return Quantity(
        kind=kind,
        org_num=con.findtext("t:ConstraintID/t:RegNum/t:nOrgNum", namespaces=NS),
        value=float(raw) if raw not in (None, "") else None,
    )


def _quantity_from_variable(var: ET.Element) -> Quantity | None:
    kind, _ = _type_text(var.find("t:VariableID/t:VariableType", NS))
    if kind is None:
        return None
    return Quantity(
        kind=kind,
        org_num=var.findtext("t:VariableID/t:RegNum/t:nOrgNum", namespaces=NS),
        number=var.findtext("t:nVarNumber", namespaces=NS),
    )


def _parse_rows(block: ET.Element) -> tuple[tuple[dict[str, float], dict[str, float]], ...]:
    rows = []
    for nv in block.findall("t:NumValues", NS):
        variables, properties = {}, {}
        for vv in nv.findall("t:VariableValue", NS):
            num = vv.findtext("t:nVarNumber", namespaces=NS)
            raw = vv.findtext("t:nVarValue", namespaces=NS)
            if num is not None and raw not in (None, ""):
                variables[num] = float(raw)
        for pv in nv.findall("t:PropertyValue", NS):
            num = pv.findtext("t:nPropNumber", namespaces=NS)
            raw = pv.findtext("t:nPropValue", namespaces=NS)
            if num is not None and raw not in (None, ""):
                properties[num] = float(raw)
        rows.append((variables, properties))
    return tuple(rows)


def parse_file(path: str | Path) -> list[DataBlock]:
    """Parse one ThermoML XML file into its data blocks.

    Returns an empty list if the file is malformed, so a sweep over the whole
    archive does not stop on one bad file. Callers should count those.
    """
    path = Path(path)
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return []

    compounds = {}
    for element in root.findall("t:Compound", NS):
        org_num = element.findtext("t:RegNum/t:nOrgNum", namespaces=NS)
        if org_num is None:
            continue
        compounds[org_num] = Compound(
            org_num=org_num,
            inchikey=element.findtext("t:sStandardInChIKey", namespaces=NS),
            name=element.findtext("t:sCommonName", namespaces=NS),
        )

    doi = root.findtext(".//t:sDOI", namespaces=NS)
    blocks = []
    for element in root.findall("t:PureOrMixtureData", NS):
        components = tuple(
            c.findtext("t:RegNum/t:nOrgNum", namespaces=NS)
            for c in element.findall("t:Component", NS)
        )
        if any(c is None for c in components):
            continue
        blocks.append(
            DataBlock(
                source_file=str(path),
                doi=doi,
                block_number=element.findtext("t:nPureOrMixtureDataNumber", namespaces=NS),
                compounds=compounds,
                component_org_nums=components,  # type: ignore[arg-type]
                properties=tuple(
                    q for p in element.findall("t:Property", NS)
                    if (q := _quantity_from_property(p)) is not None
                ),
                constraints=tuple(
                    q for c in element.findall("t:Constraint", NS)
                    if (q := _quantity_from_constraint(c)) is not None
                ),
                variables=tuple(
                    q for v in element.findall("t:Variable", NS)
                    if (q := _quantity_from_variable(v)) is not None
                ),
                rows=_parse_rows(element),
            )
        )
    return blocks


def iter_data_blocks(root_dir: str | Path, pattern: str = "*/*.xml") -> Iterator[DataBlock]:
    """Yield every data block under ``root_dir``."""
    for path in sorted(Path(root_dir).glob(pattern)):
        yield from parse_file(path)


# --------------------------------------------------------------------------- #
# Joining sibling blocks into complete VLE datasets
# --------------------------------------------------------------------------- #


def _siblings(blocks: list[DataBlock]) -> Iterator[list[DataBlock]]:
    """Group blocks that describe the same measurement series.

    Two blocks belong together when they share the same components, the same
    constraints, and identical row-by-row variable values. That last condition
    is what makes the join safe: a file often holds several series on the same
    components (different solvents, different pressures), and matching only on
    components would silently splice them together.
    """
    groups: dict[Any, list[DataBlock]] = {}
    for block in blocks:
        key = (
            frozenset(block.component_org_nums),
            len(block.component_org_nums),
            block.constraint_signature(),
            block.variable_signature(),
            block.variable_values(),
        )
        groups.setdefault(key, []).append(block)
    yield from groups.values()


def _series(block: DataBlock, quantity: Quantity | None, *, scale: float = 1.0):
    """Row-aligned values for a property or variable, or ``None``."""
    if quantity is None or quantity.number is None:
        return None
    index = 1 if quantity in block.properties else 0
    return tuple(row[index].get(quantity.number, float("nan")) * scale for row in block.rows)


def join_vle_blocks(blocks: list[DataBlock]) -> list[VLEDataset]:
    """Assemble complete binary VLE datasets from one file's blocks.

    Looks across sibling blocks for all four of ``T``, ``P``, ``x1`` and
    ``y1``, taking each from wherever it appears -- a constraint, a variable,
    or a measured property. See the module docstring for why this is necessary.

    ``x1``/``y1`` refer to whichever component the vapour-phase mole fraction
    was reported for, so ``component1`` is that component.
    """
    out: list[VLEDataset] = []
    for group in _siblings(blocks):
        head = group[0]
        if head.n_components != 2 or head.n_rows == 0:
            continue

        # The vapour composition fixes which component is "1".
        y_block = y_prop = None
        for block in group:
            prop = block.find_property(PROP_MOLE_FRACTION, PHASE_GAS)
            if prop is not None:
                y_block, y_prop = block, prop
                break
        if y_prop is None or y_prop.org_num is None:
            continue
        c1 = y_prop.org_num
        c2 = next((c for c in head.component_org_nums if c != c1), None)
        if c2 is None:
            continue

        n = head.n_rows
        y1 = _series(y_block, y_prop)

        # Liquid composition: a variable or constraint on component 1.
        x1 = None
        for block in group:
            var = next(
                (v for v in block.variables
                 if v.kind == TYPE_MOLE_FRACTION and v.org_num in (c1, None)), None
            )
            if var is not None:
                x1 = _series(block, var)
                break
            con = next(
                (c for c in block.constraints
                 if c.kind == TYPE_MOLE_FRACTION and c.org_num == c1), None
            )
            if con is not None and con.value is not None:
                x1 = (con.value,) * n
                break
        if x1 is None:
            continue

        # Temperature and pressure, each from constraint, variable or property.
        T = P = None
        mode = "unknown"
        for block in group:
            if T is None:
                con = block.find_constraint(TYPE_TEMPERATURE)
                if con is not None and con.value is not None:
                    T, mode = (con.value,) * n, "isothermal"
                elif (var := block.find_variable(TYPE_TEMPERATURE)) is not None:
                    T = _series(block, var)
                elif (prop := block.find_property(PROP_BOILING_T)) is not None:
                    T, mode = _series(block, prop), "isobaric"
            if P is None:
                con = block.find_constraint(TYPE_PRESSURE)
                if con is not None and con.value is not None:
                    P, mode = (con.value * KPA_TO_PA,) * n, "isobaric"
                elif (var := block.find_variable(TYPE_PRESSURE)) is not None:
                    P = _series(block, var, scale=KPA_TO_PA)
                elif (prop := block.find_property(PROP_VAPOR_PRESSURE)) is not None:
                    P, mode = _series(block, prop, scale=KPA_TO_PA), "isothermal"
        if T is None or P is None or y1 is None:
            continue
        if not (len(T) == len(P) == len(x1) == len(y1) == n):
            continue

        out.append(
            VLEDataset(
                source_file=head.source_file,
                doi=head.doi,
                component1=head.compounds[c1],
                component2=head.compounds[c2],
                T_K=T, P_Pa=P, x1=x1, y1=y1,
                mode=mode,
                block_numbers=tuple(b.block_number or "?" for b in group),
            )
        )
    return out
