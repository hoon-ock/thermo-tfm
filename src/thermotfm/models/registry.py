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
from thermotfm.models.baselines.unifac import UNIFACRegressor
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


def _simple_factory(cls: type[TFMRegressor], spec: Mapping[str, Any]) -> MethodFactory:
    kwargs = {k: v for k, v in spec.items() if k not in {"type", "name"}}
    label = str(spec.get("name", cls.name))

    def build(seed: int) -> TFMRegressor:
        model = cls(**kwargs)
        model.name = label
        return model

    return build


BUILDERS: dict[str, Callable[[Mapping[str, Any]], MethodFactory]] = {
    "toy_tfm": _toy_tfm_factory,
    "nrtl_fit": lambda s: _simple_factory(NRTLFitRegressor, s),
    "gp": lambda s: _simple_factory(GPRegressor, s),
    "constant": lambda s: _simple_factory(ConstantRegressor, s),
    "unifac": lambda s: _simple_factory(UNIFACRegressor, s),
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
