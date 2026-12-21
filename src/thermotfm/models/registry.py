"""Method name -> factory, so eval configs select methods by string."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from thermotfm.models.base import TFMRegressor
from thermotfm.models.baselines.nrtl_fit import NRTLFitRegressor
from thermotfm.models.baselines.target_only import TargetOnlyRegressor
from thermotfm.models.baselines.unifac import UNIFACRegressor
from thermotfm.models.baselines.xgboost_quantile import XGBoostQuantileRegressor
from thermotfm.models.frozen.causilo import CausiloFrozenRegressor
from thermotfm.models.frozen.tabdpt import TabDPTFrozenRegressor
from thermotfm.models.frozen.tabicl import TabICLFrozenRegressor
from thermotfm.models.frozen.tabpfn import TabPFNFrozenRegressor

MethodFactory = Callable[[int], TFMRegressor]

def _frozen_factory(cls: type[TFMRegressor], spec: Mapping[str, Any]) -> MethodFactory:
    """Factory for a released TFM, caching one instance per seed."""
    kwargs = {k: v for k, v in spec.items() if k not in {"type", "name"}}
    label = str(spec.get("name", cls.name))
    cache: dict[int, TFMRegressor] = {}

    def build(seed: int) -> TFMRegressor:
        if seed not in cache:
            try:
                cache[seed] = cls(name=label, **kwargs)
            except ImportError as exc: # pragma: no cover - environment-dependent
                raise ImportError(
                    f"{label} needs the '{getattr(cls, 'package', label)}' package. "
                    f'Install the released TFMs with: pip install -e ".[frozen]"'
                ) from exc
        return cache[seed]

    return build


def _simple_factory(cls: type[TFMRegressor], spec: Mapping[str, Any]) -> MethodFactory:
    kwargs = {k: v for k, v in spec.items() if k not in {"type", "name"}}
    label = str(spec.get("name", cls.name))

    def build(seed: int) -> TFMRegressor:
        model = cls(**kwargs)
        model.name = label
        return model

    return build


def _target_only_factory(spec: Mapping[str, Any]) -> MethodFactory:
    """``{type: target_only, inner: {type: nrtl_fit}}`` -- fit on the k shots only."""
    inner_spec = spec.get("inner")
    if not isinstance(inner_spec, Mapping) or "type" not in inner_spec:
        raise KeyError(
            "target_only needs an `inner` method spec with a `type`, e.g. "
            "{type: target_only, name: nrtl_fit_target, inner: {type: nrtl_fit}}"
        )
    _, inner_factory = build_method(inner_spec)
    label = str(spec.get("name", "target_only"))

    def build(seed: int) -> TFMRegressor:
        model = TargetOnlyRegressor(inner_factory(seed))
        model.name = label
        return model

    return build


BUILDERS: dict[str, Callable[[Mapping[str, Any]], MethodFactory]] = {
    "nrtl_fit": lambda s: _simple_factory(NRTLFitRegressor, s),
    "target_only": _target_only_factory,
    "unifac": lambda s: _simple_factory(UNIFACRegressor, s),
    "xgboost": lambda s: _simple_factory(XGBoostQuantileRegressor, s),
    # The released TFMs, frozen. Each needs its package installed.
    "tabpfn": lambda s: _frozen_factory(TabPFNFrozenRegressor, s),
    "tabicl": lambda s: _frozen_factory(TabICLFrozenRegressor, s),
    "causilo": lambda s: _frozen_factory(CausiloFrozenRegressor, s),
    "tabdpt": lambda s: _frozen_factory(TabDPTFrozenRegressor, s),
}


def build_method(spec: Mapping[str, Any]) -> tuple[str, MethodFactory]:
    """Return ``(label, factory)`` for one method config block."""
    kind = str(spec["type"])
    try:
        builder = BUILDERS[kind]
    except KeyError:
        raise KeyError(f"unknown method type {kind!r}; available: {sorted(BUILDERS)}") from None
    label = str(spec.get("name", kind))
    return label, builder(spec)
