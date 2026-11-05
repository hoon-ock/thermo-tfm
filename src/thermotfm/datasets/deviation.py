"""Deviation class of a binary system, from its own measurements.

``GE/RT = x1 ln gamma1 + x2 ln gamma2`` averaged over a system's rows is the
non-ideality axis Stage 2 stratifies along: positive deviation (the common
case), near ideality, and negative deviation (120 of D2's 956 systems, and the
band every frozen TFM gets wrong -- see
``docs/log/2026-11-05-s25-diagnosis-report.md``).

It is computed from the measurements, never from a model, so the strata do not
depend on what is being judged.

**Why the rounding is load-bearing.** ``experiments/s22_report_d2.py`` rounds
the per-system mean to 4 dp *before* thresholding, and the committed
``deviation`` column of ``reports/tables/s22_d2_systems.csv`` -- which
``s25_report.py`` reads verbatim -- carries that rounding. Exactly one D2
system sits close enough to the cut for it to matter: a raw mean of
``0.02004354`` rounds to ``0.0200``, which is not ``> 0.02``, so it is
``near_ideal`` in the committed split and ``positive`` without the rounding.
Reproducing it here keeps the counts at **684 / 152 / 120** rather than
685 / 151 / 120, so a context stratified by these labels and a report banded by
the committed ones describe the same systems.

A library module must not read a report artifact, so this recomputes rather
than loading the CSV; ``tests/test_deviation.py`` pins the two against each
other.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermotfm import schema

#: Below this magnitude of mean ``GE/RT`` a system counts as near-ideal.
#: Set in the D2 report and reproduced here; see the module docstring.
DEVIATION_THRESHOLD = 0.02

#: Decimals the per-system mean is rounded to before thresholding.
DEVIATION_DECIMALS = 4

BANDS = ("negative", "near_ideal", "positive")


def ge_over_rt(df: pd.DataFrame) -> pd.Series:
    """Per-row ``GE/RT = x1 ln gamma1 + (1 - x1) ln gamma2``."""
    x1 = df[schema.X1]
    return x1 * df[schema.LN_GAMMA1] + (1.0 - x1) * df[schema.LN_GAMMA2]


def mean_ge_over_rt(df: pd.DataFrame) -> pd.Series:
    """Mean ``GE/RT`` per system, rounded as the committed D2 table rounds it.

    Rows with either ``ln gamma`` missing are dropped rather than treated as
    zero: D1 and D3 store ``ln_gamma2`` as NaN because it was never measured,
    and a zero there would score a free ideal contribution on half the terms.
    """
    usable = df.dropna(subset=[schema.LN_GAMMA1, schema.LN_GAMMA2, schema.X1])
    if usable.empty:
        return pd.Series(dtype=float)
    ge = ge_over_rt(usable)
    return ge.groupby(usable[schema.SYSTEM_ID]).mean().round(DEVIATION_DECIMALS)


def deviation_labels(df: pd.DataFrame) -> pd.Series:
    """``system_id -> {negative, near_ideal, positive}``.

    Indexed by base ``system_id``; a ``_swapped`` twin describes the same
    mixture and is folded onto its base, because the deviation class is a
    property of the unordered pair.
    """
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
    """The deviation label of each row's system, aligned to ``df.index``.

    Rows whose system has no usable ``GE/RT`` -- every D1 row, and 96.8% of D3
    -- come back as NaN rather than a band, so a caller that stratifies on this
    must decide what to do with them instead of silently receiving a default.
    """
    labels = deviation_labels(df)
    key = df[schema.SYSTEM_ID].str.removesuffix("_swapped")
    return key.map(labels)


def class_counts(df: pd.DataFrame) -> dict[str, int]:
    """Systems per band, for a manipulation check or a data card."""
    labels = deviation_labels(df)
    return {band: int((labels == band).sum()) for band in BANDS}


def quota_counts(quotas: dict[str, float], n_total: int) -> dict[str, int]:
    """Turn fractions into row counts that sum to exactly ``n_total``.

    Largest-remainder, so the quotas never over- or under-shoot the context
    cap by a rounding error.
    """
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
