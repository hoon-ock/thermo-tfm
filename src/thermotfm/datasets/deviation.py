"""Deviation class of a binary system, from its own measurements."""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermotfm import schema

#: Below this magnitude of mean ``GE/RT`` a system counts as near-ideal.
#: Set in the D1 report and reproduced here; see the module docstring.
DEVIATION_THRESHOLD = 0.02

#: Decimals the per-system mean is rounded to before thresholding.
DEVIATION_DECIMALS = 4

BANDS = ("negative", "near_ideal", "positive")


def ge_over_rt(df: pd.DataFrame) -> pd.Series:
    """Per-row ``GE/RT = x1 ln gamma1 + (1 - x1) ln gamma2``."""
    x1 = df[schema.X1]
    return x1 * df[schema.LN_GAMMA1] + (1.0 - x1) * df[schema.LN_GAMMA2]


def mean_ge_over_rt(df: pd.DataFrame) -> pd.Series:
    """Mean ``GE/RT`` per system, rounded as the committed D1 table rounds it."""
    usable = df.dropna(subset=[schema.LN_GAMMA1, schema.LN_GAMMA2, schema.X1])
    if usable.empty:
        return pd.Series(dtype=float)
    ge = ge_over_rt(usable)
    return ge.groupby(usable[schema.SYSTEM_ID]).mean().round(DEVIATION_DECIMALS)


def deviation_labels(df: pd.DataFrame) -> pd.Series:
    """``system_id -> {negative, near_ideal, positive}``."""
    base = df.copy()
    base[schema.SYSTEM_ID] = base[schema.SYSTEM_ID].str.removesuffix("_swapped")
    mean = mean_ge_over_rt(base)
    if mean.empty:
        return pd.Series(dtype=object)
    label = pd.Series("near_ideal", index=mean.index, dtype=object)
    label[mean > DEVIATION_THRESHOLD] = "positive"
    label[mean < -DEVIATION_THRESHOLD] = "negative"
    label.name = "deviation"
    return label


def label_rows(df: pd.DataFrame) -> pd.Series:
    """The deviation label of each row's system, aligned to ``df.index``."""
    labels = deviation_labels(df)
    key = df[schema.SYSTEM_ID].str.removesuffix("_swapped")
    return key.map(labels)


def class_counts(df: pd.DataFrame) -> dict[str, int]:
    """Systems per band, for a manipulation check or a data card."""
    labels = deviation_labels(df)
    return {band: int((labels == band).sum()) for band in BANDS}


def quota_counts(quotas: dict[str, float], n_total: int) -> dict[str, int]:
    """Turn fractions into row counts that sum to exactly ``n_total``."""
    if not quotas:
        raise ValueError("quotas must be non-empty")
    unknown = set(quotas) - set(BANDS)
    if unknown:
        raise ValueError(f"unknown deviation bands in quotas: {sorted(unknown)}")
    total = float(sum(quotas.values()))
    if total <= 0:
        raise ValueError("quotas must sum to a positive number")
    exact = {band: n_total * value / total for band, value in quotas.items()}
    out = {band: int(np.floor(value)) for band, value in exact.items()}
    remainder = n_total - sum(out.values())
    order = sorted(exact, key=lambda b: (-(exact[b] - out[b]), b))
    for band in order[:remainder]:
        out[band] += 1
    return out
