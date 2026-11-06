"""Every third-party import under `src/` must be declared in pyproject.

A development machine cannot notice a missing dependency: whatever the code
imports is already installed, for whatever historical reason. The gap only
appears on a clean environment, which here meant a cluster refusing to
collect six test modules with `No module named 'rdkit'` -- a package that had
been installed by hand during S2.2a and never written down.

This test moves that check back to the dev machine, where it costs a second.
It reads imports statically rather than importing anything, so it works even
when a dependency is genuinely absent.
"""

from __future__ import annotations

import ast
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src" / "thermotfm"

#: Import name -> distribution name, where PyPI disagrees with the module.
DISTRIBUTION_OF = {"sklearn": "scikit-learn", "yaml": "pyyaml", "PIL": "pillow"}

#: Vendored upstream, excluded by its own NOTICE from our dependency surface.
VENDORED = "nanotabpfn"


def _declared() -> set[str]:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    project = data["project"]
    specs = list(project["dependencies"])
    for extra in project.get("optional-dependencies", {}).values():
        specs.extend(extra)
    out = set()
    for spec in specs:
        name = spec.split(";")[0]
        for sep in (">", "<", "=", "!", "~", "["):
            name = name.split(sep)[0]
        out.add(name.strip().lower())
    return out


def _imported_top_level() -> dict[str, set[str]]:
    """``module -> files that import it``, for third-party modules under src/."""
    stdlib = set(sys.stdlib_module_names)
    found: dict[str, set[str]] = {}
    for path in SRC.rglob("*.py"):
        if VENDORED in path.parts:
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                top = module.split(".")[0]
                if top in stdlib or top == "thermotfm":
                    continue
                found.setdefault(top, set()).add(str(path.relative_to(REPO_ROOT)))
    return found


def test_every_runtime_import_is_declared() -> None:
    declared = _declared()
    missing = {}
    for module, files in sorted(_imported_top_level().items()):
        dist = DISTRIBUTION_OF.get(module, module)
        if dist.lower() not in declared:
            missing[dist] = sorted(files)[:3]
    assert not missing, (
        "these are imported by src/ but not declared in pyproject.toml, so a "
        f"clean install cannot run the project: {missing}"
    )


def test_rdkit_specifically_is_declared() -> None:
    """The one that got away, pinned by name.

    `datasets/descriptors.py` evaluates DESCRIPTOR_NAMES at import time from
    RDKit, so it is not optional and not deferrable -- the synthetic Framing B
    generator needs it too, only to learn the 20 descriptor names.
    """
    assert "rdkit" in _declared()


def test_the_scan_sees_something() -> None:
    """A guard that silently matched nothing would pass forever."""
    found = _imported_top_level()
    assert len(found) >= 5, found
    assert "numpy" in found and "torch" in found
