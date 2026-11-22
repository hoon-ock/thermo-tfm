"""Config loading and run bookkeeping."""

from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


class Config(Mapping[str, Any]):
    """Immutable nested mapping with attribute access."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]) -> None:
        object.__setattr__(self, "_data", dict(data))

    def __getitem__(self, key: str) -> Any:
        value = self._data[key]
        return Config(value) if isinstance(value, Mapping) else value

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc: # pragma: no cover - attribute protocol
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        raise TypeError("Config is immutable; use Config.merged(...) instead")

    def __repr__(self) -> str:
        return f"Config({self._data!r})"

    def to_dict(self) -> dict[str, Any]:
        """Return a deep plain-``dict`` copy."""
        return copy.deepcopy(self._data)

    def merged(self, overrides: Mapping[str, Any]) -> Config:
        """Return a new Config with ``overrides`` deep-merged on top."""
        return Config(_deep_merge(self.to_dict(), overrides))


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _deep_merge(dict(out[key]), value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(
    path: str | Path,
    overrides: Mapping[str, Any] | None = None,
    *,
    _seen: tuple[Path, ...] = (),
) -> Config:
    """Load a YAML config, resolving ``base:`` inheritance and applying overrides.

    Args:
        path: path to the YAML file.
        overrides: deep-merged on top of the resolved file (CLI ``--set`` style).
        _seen: internal, guards against inheritance cycles.

    Returns:
        The resolved :class:`Config`, with ``base`` removed and
        ``_config_path`` recording the file it came from.
    """
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"config inheritance cycle at {path}")
    with path.open() as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path} must contain a YAML mapping")

    data = dict(raw)
    base_ref = data.pop("base", None)
    if base_ref is not None:
        base_cfg = load_config(path.parent / base_ref, _seen=(*_seen, path))
        data = _deep_merge(base_cfg.to_dict(), data)
        data.pop("_config_path", None)

    relative = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
    data["_config_path"] = str(relative)
    cfg = Config(data)
    return cfg.merged(overrides) if overrides else cfg


def save_config(
    cfg: Config | Mapping[str, Any], directory: str | Path, name: str = "config.yaml"
) -> Path:
    """Write the resolved config into a run directory and return the file path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / name
    data = cfg.to_dict() if isinstance(cfg, Config) else dict(cfg)
    with out.open("w") as fh:
        yaml.safe_dump(data, fh, sort_keys=True, default_flow_style=False)
    return out


def controlled_diff(a: Config, b: Config, *, allowed: set[str]) -> dict[str, tuple[Any, Any]]:
    """Return the top-level keys where ``a`` and ``b`` differ, minus ``allowed``."""
    keys = set(a) | set(b)
    diff: dict[str, tuple[Any, Any]] = {}
    for key in sorted(keys - allowed - {"_config_path"}):
        av, bv = a.get(key), b.get(key)
        av = av.to_dict() if isinstance(av, Config) else av
        bv = bv.to_dict() if isinstance(bv, Config) else bv
        if av != bv:
            diff[key] = (av, bv)
    return diff


#: Fields of a resolved config that change what a run writes. A finished run
#: whose own record differs from the config now on disk is **stale, not
#: complete** -- the fields below are exactly the ones that decide which rows,
#: columns and files appear.
WRITES_DEPEND_ON = (
    "methods", "tasks", "dense_grid", "cross_system_context",
    "seeds", "splits", "max_systems", "max_systems_consistency",
)


def run_is_current(run_dir: Path | str, cfg: Mapping[str, Any]) -> tuple[bool, str]:
    """Would re-running ``cfg`` here produce what is already on disk?

    "Already complete, skip it" is the right default for a cluster array, and
    the wrong one the moment a config changes: the cell keeps a finished
    ``config.json`` and the new columns never arrive. The run that exposed
    this had eight D1 cells skipped after a curve axis was added to their
    config -- every one reported success and none of them drew a curve.

    Args:
        run_dir: the output directory of a previous run.
        cfg: the resolved config that would be run now.

    Returns:
        ``(is_current, reason)``. ``is_current`` is False when the directory
        has no record at all, so an interrupted run is re-run rather than
        trusted.
    """
    import json

    record = Path(run_dir) / "config.json"
    if not record.exists():
        return False, "no config.json: never finished"
    try:
        old = json.loads(record.read_text())
    except (OSError, ValueError) as exc:
        return False, f"config.json unreadable ({exc})"
    changed = [
        field for field in WRITES_DEPEND_ON
        if json.dumps(old.get(field), sort_keys=True, default=str)
        != json.dumps(dict(cfg).get(field), sort_keys=True, default=str)
    ]
    if changed:
        return False, "config changed: " + ", ".join(changed)
    return True, "complete under this config"
