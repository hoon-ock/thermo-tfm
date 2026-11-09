"""Method name -> factory, so eval configs select methods by string.

A factory takes the evaluation seed and returns a fresh
:class:`~thermotfm.models.base.TFMRegressor`. The seed lets a pretrained model
select its checkpoint while baselines simply ignore it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from thermotfm.config import REPO_ROOT
from thermotfm.models.base import TFMRegressor
from thermotfm.models.baselines.constant import ConstantRegressor
from thermotfm.models.baselines.gp import GPRegressor
from thermotfm.models.baselines.nrtl_fit import NRTLFitRegressor
from thermotfm.models.baselines.target_only import TargetOnlyRegressor
from thermotfm.models.baselines.unifac import UNIFACRegressor
from thermotfm.models.baselines.xgboost_quantile import XGBoostQuantileRegressor
from thermotfm.models.frozen.causilo import CausiloFrozenRegressor
from thermotfm.models.frozen.tabdpt import TabDPTFrozenRegressor
from thermotfm.models.frozen.tabicl import TabICLFrozenRegressor
from thermotfm.models.frozen.tabpfn import TabPFNFrozenRegressor
from thermotfm.models.toy_tfm import NanoTabPFNRegressor

MethodFactory = Callable[[int], TFMRegressor]

PRETRAIN_DIR = REPO_ROOT / "results" / "pretrain"


def _toy_tfm_factory(spec: Mapping[str, Any]) -> MethodFactory:
    """Factory loading the checkpoint pretrained with ``run_name`` at a given seed."""
    run_name = str(spec["run_name"])
    device = str(spec.get("device", "auto"))
    label = str(spec.get("name", run_name))
    cache: dict[int, NanoTabPFNRegressor] = {}

    def build(seed: int) -> TFMRegressor:
        if seed not in cache:
            root = Path(spec.get("pretrain_dir", PRETRAIN_DIR))
            path = root / f"{run_name}_seed{seed}" / "model.pt"
            if not path.exists():
                raise FileNotFoundError(
                    f"no checkpoint at {path}. Run:\n"
                    f"    python experiments/s13_pretrain.py "
                    f"--config configs/pretrain/{run_name.replace('toy_', 'toy_')}.yaml"
                )
            cache[seed] = NanoTabPFNRegressor.load(path, device=device, name=label)
        return cache[seed]

    return build


def _frozen_factory(cls: type[TFMRegressor], spec: Mapping[str, Any]) -> MethodFactory:
    """Factory for a released TFM, caching one instance per seed.

    ``runner.py`` calls ``method.factory(seed)`` once per (task, split, seed),
    which is thousands of times across a sweep. The wrapper is cheap to build
    but the packages load checkpoints lazily behind it, so rebuilding would
    dominate the run. Mirrors :func:`_toy_tfm_factory`, which caches for the
    same reason.

    The instance holds no state between systems -- ``fit`` overwrites the
    context and ``predict_dist`` builds a fresh estimator each call -- so
    sharing it across tasks cannot leak one system's context into another's.
    """
    kwargs = {k: v for k, v in spec.items() if k not in {"type", "name"}}
    label = str(spec.get("name", cls.name))
    cache: dict[int, TFMRegressor] = {}

    def build(seed: int) -> TFMRegressor:
        if seed not in cache:
            try:
                cache[seed] = cls(name=label, **kwargs)
            except ImportError as exc:  # pragma: no cover - environment-dependent
                raise ImportError(
                    f"{label} needs the '{getattr(cls, 'package', label)}' package. "
                    f'Install the Tier 1 models with: pip install -e ".[frozen]"'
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
    """``{type: target_only, inner: {type: nrtl_fit}}`` -- fit on the k shots only.

    The inner block is a method spec like any other, so it goes back through
    `build_method` rather than being special-cased. That is what makes
    "k-point fit" available for every method instead of only NRTL.
    """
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
    "toy_tfm": _toy_tfm_factory,
    "nrtl_fit": lambda s: _simple_factory(NRTLFitRegressor, s),
    "target_only": _target_only_factory,
    "gp": lambda s: _simple_factory(GPRegressor, s),
    "constant": lambda s: _simple_factory(ConstantRegressor, s),
    "unifac": lambda s: _simple_factory(UNIFACRegressor, s),
    "xgboost": lambda s: _simple_factory(XGBoostQuantileRegressor, s),
    # Tier 1 TFMs, frozen (S2.1). Each needs its package installed; see
    # docs/log/2026-11-01-s20-env-smoke.md for the environment.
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
