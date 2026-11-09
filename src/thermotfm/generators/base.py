"""Shared machinery for the Framing A synthetic generators.

Layering (research plan Section 7):

1. :class:`LatentComponent` -- latent properties sampled per fictitious
   component. Framing A never exposes them as columns; they exist so that the
   *distribution* of model parameters is physically structured rather than
   independent noise, and so Stage 2's Framing B descriptor generator can reuse
   this layer unchanged.
2. :class:`ParamMap` -- a randomized functional form, **resampled per table**,
   mapping latent *differences* to a (magnitude, asymmetry) pair.
3. Each model module (:mod:`~thermotfm.generators.nrtl`, ``wilson``,
   ``uniquac``) scales that pair into its own parameter units and evaluates
   ``ln gamma`` in closed form.

Leakage rule (CLAUDE.md): parameters here come from random sampling over
physically plausible ranges only. No real UNIFAC/SPT parameter ever enters this
module; a distilled variant would live under a separate ``*_distill`` name.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from thermotfm import schema

R_GAS = 8.31446261815324  # J/(mol K)


class RejectedTable(RuntimeError):
    """Raised when a sampled table is non-physical or numerically unusable."""


@dataclass
class GenerationStats:
    """Counts of accepted and rejected draws, logged per run (plan Section 7.6)."""

    accepted: int = 0
    rejected: int = 0
    reasons: dict[str, int] = field(default_factory=dict)

    def record_rejection(self, reason: str) -> None:
        self.rejected += 1
        self.reasons[reason] = self.reasons.get(reason, 0) + 1

    @property
    def rejection_rate(self) -> float:
        total = self.accepted + self.rejected
        return self.rejected / total if total else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "rejected": self.rejected,
            "rejection_rate": self.rejection_rate,
            "reasons": dict(self.reasons),
        }


@dataclass(frozen=True)
class GeneratorConfig:
    """Settings shared by every Framing A generator.

    Attributes:
        n_rows: rows in the generated table (conditions per system).
        n_temperatures: inclusive range for the number of distinct temperatures.
        T_range_K: temperature window to sample levels from, K.
        x_grid: ``"uniform"``, ``"clustered"`` (dense near one edge) or
            ``"mixed"`` (choose per table).
        x_margin: keeps sampled ``x1`` inside ``[x_margin, 1 - x_margin]`` so a
            table never contains a pure component, which would make ``ln gamma``
            trivially zero.
        noise: whether to add measurement noise to ``ln gamma``.
        noise_sigma_range: log-uniform range for the per-table noise std, in
            ``ln gamma`` units. 0.005-0.05 brackets real low-pressure VLE
            precision (plan Section 7.5).
        max_abs_ln_gamma: tables exceeding this are rejected as non-physical.
        min_abs_ln_gamma_range: tables whose ``ln gamma1`` spans less than this
            are rejected as degenerate (indistinguishable from ideal + noise).
        interaction_scale: global multiplier on non-ideality strength.
        size_shrink: pulls UNIQUAC's size parameters toward unity,
            ``r <- 1 + s(r - 1)`` and likewise for ``q``. Only UNIQUAC reads it.
            At ``s = 1`` (the default) nothing changes; at ``s = 0`` the
            combinatorial term vanishes identically and the residual term is
            *exactly* Wilson with the two parameters swapped, so this walks
            UNIQUAC continuously onto the Wilson functional form. That is what
            turns model-form distance (S3.5, RQ4) from a handful of scattered
            pairs into a dose-response. See
            :func:`thermotfm.generators.uniquac.sample_params` and the identity
            test that licenses it.
        max_attempts: retries before :func:`sample_valid_table` gives up.
        source: value written to the ``source`` column.
    """

    n_rows: int = 60
    n_temperatures: tuple[int, int] = (1, 5)
    T_range_K: tuple[float, float] = (280.0, 420.0)
    x_grid: str = "mixed"
    x_margin: float = 0.01
    noise: bool = True
    noise_sigma_range: tuple[float, float] = (0.005, 0.05)
    max_abs_ln_gamma: float = 6.0
    min_abs_ln_gamma_range: float = 0.02
    interaction_scale: float = 1.0
    size_shrink: float = 1.0
    max_attempts: int = 50
    source: str = "synthetic"

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> GeneratorConfig:
        """Build from a (possibly partial) config mapping, ignoring unknown keys."""
        if data is None:
            return cls()
        fields = {f for f in cls.__dataclass_fields__}
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key not in fields:
                continue
            if key in {"n_temperatures", "T_range_K", "noise_sigma_range"}:
                value = tuple(value)
            kwargs[key] = value
        return cls(**kwargs)

    def with_overrides(self, **kwargs: Any) -> GeneratorConfig:
        return replace(self, **kwargs)


# --------------------------------------------------------------------------- #
# Layer 1: latent components
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LatentComponent:
    """Latent properties of one fictitious component.

    Ranges are chosen to span real organic liquids: molar volumes from water
    (~18 cm3/mol) to heavy alkanes (~250 cm3/mol), and the three dimensionless
    0-1 scores from alkane (all zero) to water (all one).
    """

    name: str
    molar_volume_cm3_mol: float
    polarity: float
    hb_donor: float
    hb_acceptor: float

    @property
    def self_association(self) -> float:
        """How strongly the pure component hydrogen-bonds with itself."""
        return self.hb_donor * self.hb_acceptor


def sample_component(rng: np.random.Generator, name: str) -> LatentComponent:
    """Draw one fictitious component.

    Polarity and H-bonding are correlated through a shared ``class_score``, so
    the population contains recognisable archetypes (non-polar, polar aprotic,
    protic) rather than independent noise.
    """
    class_score = rng.beta(1.3, 1.3)
    polarity = float(np.clip(class_score + rng.normal(0.0, 0.15), 0.0, 1.0))
    # Protic character only appears at moderate-to-high polarity.
    protic = rng.random() < 0.45 * (0.3 + class_score)
    hb_donor = float(np.clip(rng.beta(2.0, 1.5) * class_score, 0.0, 1.0)) if protic else 0.0
    hb_acceptor = float(np.clip(rng.beta(1.8, 1.8) * (0.2 + class_score), 0.0, 1.0))
    # Small molecules tend to be the polar ones; log-uniform volume with a mild
    # negative coupling to polarity.
    log_v = rng.uniform(np.log(18.0), np.log(250.0)) - 0.45 * class_score
    molar_volume = float(np.clip(np.exp(log_v), 16.0, 300.0))
    return LatentComponent(
        name=name,
        molar_volume_cm3_mol=molar_volume,
        polarity=polarity,
        hb_donor=hb_donor,
        hb_acceptor=hb_acceptor,
    )


def sample_pair(
    rng: np.random.Generator, system_id: str
) -> tuple[LatentComponent, LatentComponent]:
    """Draw the two components of a binary system."""
    return (
        sample_component(rng, f"{system_id}_c1"),
        sample_component(rng, f"{system_id}_c2"),
    )


# --------------------------------------------------------------------------- #
# Layer 2: randomized latent-difference -> parameter map
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ParamMap:
    """A randomized map from latent differences to (magnitude, asymmetry).

    ``magnitude`` is a dimensionless, signed non-ideality strength: positive
    means positive deviation from Raoult's law (the alcohol-alkane case),
    negative means negative deviation (the acetone-chloroform case). Each model
    module multiplies it by a parameter scale in its own units.

    ``asymmetry`` in (-1, 1) splits that strength unevenly between the two
    binary interaction parameters, which is what makes ``ln gamma1`` and
    ``ln gamma2`` curves differently shaped.

    The functional ``form`` and every coefficient are resampled per table, so
    the prior does not encode one fixed latent-to-parameter relationship
    (plan Section 7.3).
    """

    form: str
    w_polarity: float
    w_size: float
    w_hbond: float
    gain: float
    bias: float
    saturation: float
    bilinear_coeff: float
    asym_gain: float
    asym_bias: float

    def drivers(self, c1: LatentComponent, c2: LatentComponent) -> dict[str, float]:
        """Physically interpretable differences between the two components."""
        d_polarity = c1.polarity - c2.polarity
        d_size = float(np.log(c1.molar_volume_cm3_mol / c2.molar_volume_cm3_mol))
        # Mismatch in self-association drives positive deviation; cross
        # association (donor of one meeting acceptor of the other) pulls it back
        # and can turn it negative.
        cross = min(c1.hb_donor, c2.hb_acceptor) + min(c2.hb_donor, c1.hb_acceptor)
        hbond = abs(c1.self_association - c2.self_association) - 0.5 * cross
        return {
            "d_polarity": d_polarity,
            "d_size": d_size,
            "hbond": hbond,
            "cross_association": cross,
        }

    def __call__(self, c1: LatentComponent, c2: LatentComponent) -> tuple[float, float]:
        d = self.drivers(c1, c2)
        raw = (
            self.w_polarity * abs(d["d_polarity"])
            + self.w_size * abs(d["d_size"])
            + self.w_hbond * d["hbond"]
        )
        magnitude = self.gain * raw + self.bias

        if self.form == "tanh":
            magnitude = self.saturation * float(np.tanh(magnitude / self.saturation))
        elif self.form == "bilinear":
            magnitude = magnitude * (1.0 + self.bilinear_coeff * abs(d["d_polarity"]))
        elif self.form != "linear":
            raise ValueError(f"unknown ParamMap form {self.form!r}")

        asym = float(
            np.tanh(self.asym_gain * (d["d_polarity"] + 0.4 * d["d_size"]) + self.asym_bias)
        )
        return float(magnitude), float(np.clip(asym, -0.85, 0.85))


def sample_param_map(rng: np.random.Generator) -> ParamMap:
    """Draw a randomized latent-difference -> parameter map for one table."""
    return ParamMap(
        form=str(rng.choice(["linear", "tanh", "bilinear"], p=[0.4, 0.35, 0.25])),
        w_polarity=float(rng.uniform(0.2, 1.6)),
        w_size=float(rng.uniform(0.05, 0.6)),
        w_hbond=float(rng.uniform(0.4, 2.2)),
        gain=float(rng.uniform(0.5, 1.8)),
        # A negative bias is what lets some systems show negative deviation.
        bias=float(rng.normal(-0.15, 0.35)),
        saturation=float(rng.uniform(0.8, 2.5)),
        bilinear_coeff=float(rng.uniform(-0.6, 1.2)),
        asym_gain=float(rng.uniform(0.0, 2.0)),
        asym_bias=float(rng.normal(0.0, 0.35)),
    )


# --------------------------------------------------------------------------- #
# Layer 3: condition grids, noise, validation
# --------------------------------------------------------------------------- #


def sample_grid(rng: np.random.Generator, cfg: GeneratorConfig) -> tuple[np.ndarray, np.ndarray]:
    """Sample the ``(T_K, x1)`` conditions of one table.

    Returns:
        ``(T, x1)``, both of length ``cfg.n_rows``. Temperatures take one of
        1-``n_temperatures[1]`` discrete levels, mirroring isothermal VLE
        datasets, and ``x1`` is either spread uniformly or clustered near a
        randomly chosen edge (real datasets are often dense near dilution).
    """
    lo, hi = cfg.n_temperatures
    n_levels = int(rng.integers(lo, hi + 1))
    t_lo, t_hi = cfg.T_range_K
    levels = np.sort(rng.uniform(t_lo, t_hi, size=n_levels))
    # Spread rows as evenly as possible over the levels.
    level_index = np.repeat(np.arange(n_levels), int(np.ceil(cfg.n_rows / n_levels)))[: cfg.n_rows]
    T = levels[level_index]

    grid = cfg.x_grid
    if grid == "mixed":
        grid = str(rng.choice(["uniform", "clustered"], p=[0.65, 0.35]))
    if grid == "uniform":
        x1 = rng.uniform(cfg.x_margin, 1.0 - cfg.x_margin, size=cfg.n_rows)
    elif grid == "clustered":
        a, b = (0.6, 2.5) if rng.random() < 0.5 else (2.5, 0.6)
        x1 = cfg.x_margin + (1.0 - 2.0 * cfg.x_margin) * rng.beta(a, b, size=cfg.n_rows)
    else:
        raise ValueError(f"unknown x_grid {cfg.x_grid!r}")

    order = np.argsort(T, kind="stable")
    return T[order], x1[order]


def add_noise(
    rng: np.random.Generator, df: pd.DataFrame, cfg: GeneratorConfig
) -> pd.DataFrame:
    """Add heteroscedastic measurement noise to both ``ln gamma`` columns.

    The per-table std is log-uniform over ``cfg.noise_sigma_range``; within a
    table the std grows mildly with ``|ln gamma|``, since experimental error on
    strongly non-ideal systems is larger in absolute terms.
    """
    df = df.copy()
    if not cfg.noise:
        df[schema.NOISE_SIGMA] = 0.0
        return df
    lo, hi = cfg.noise_sigma_range
    sigma0 = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    for col in (schema.LN_GAMMA1, schema.LN_GAMMA2):
        scale = sigma0 * (1.0 + 0.3 * np.abs(df[col].to_numpy()))
        df[col] = df[col].to_numpy() + rng.normal(0.0, scale)
    df[schema.NOISE_SIGMA] = sigma0
    return df


def assemble_table(
    *,
    system_id: str,
    c1: LatentComponent,
    c2: LatentComponent,
    T: np.ndarray,
    x1: np.ndarray,
    ln_gamma1: np.ndarray,
    ln_gamma2: np.ndarray,
    model_name: str,
    source: str,
) -> pd.DataFrame:
    """Pack computed arrays into a shared-schema table."""
    return pd.DataFrame(
        {
            schema.SYSTEM_ID: system_id,
            schema.COMP1: c1.name,
            schema.COMP2: c2.name,
            schema.T_K: np.asarray(T, dtype=float),
            schema.P_PA: np.nan,  # Framing A activity-coefficient data is P-independent.
            schema.X1: np.asarray(x1, dtype=float),
            schema.LN_GAMMA1: np.asarray(ln_gamma1, dtype=float),
            schema.LN_GAMMA2: np.asarray(ln_gamma2, dtype=float),
            schema.MODEL_NAME: model_name,
            schema.SOURCE: source,
            schema.NOISE_SIGMA: 0.0,
        }
    )


def finalize(df: pd.DataFrame, cfg: GeneratorConfig) -> pd.DataFrame:
    """Validate a freshly generated table, rejecting non-physical draws.

    Raises:
        RejectedTable: on non-finite values, implausibly large ``ln gamma``, or
            a degenerate (effectively ideal) system.
    """
    values = df[[schema.LN_GAMMA1, schema.LN_GAMMA2]].to_numpy()
    if not np.all(np.isfinite(values)):
        raise RejectedTable("non_finite")
    if np.max(np.abs(values)) > cfg.max_abs_ln_gamma:
        raise RejectedTable("ln_gamma_out_of_range")
    if np.ptp(df[schema.LN_GAMMA1].to_numpy()) < cfg.min_abs_ln_gamma_range:
        raise RejectedTable("degenerate")
    return schema.validate_table(df)


@dataclass(frozen=True)
class SystemDraw:
    """Everything about one generated system, not just its measurements.

    ``generate_table`` returns only the noisy table, because that is what the
    shared schema holds and what a real dataset could ever provide. But the
    frozen evaluation splits also store the exact parameters behind each
    system, so that analytic curves can be evaluated on any grid later --
    for figures, and for the "what does a thermodynamically exact answer
    score" reference row in the consistency tables.
    """

    table: pd.DataFrame
    model_name: str
    params: Any
    components: tuple[LatentComponent, LatentComponent]

    def params_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self.params)


TableGenerator = Callable[[np.random.Generator, GeneratorConfig, str], pd.DataFrame]


def sample_valid_table(
    rng: np.random.Generator,
    cfg: GeneratorConfig,
    generator: TableGenerator,
    system_id: str,
    stats: GenerationStats | None = None,
) -> pd.DataFrame:
    """Retry ``generator`` until it yields a table that passes :func:`finalize`.

    Rejections are counted in ``stats`` so the run log can report the rejection
    rate and its reasons (plan Section 7.6).
    """
    for _ in range(cfg.max_attempts):
        try:
            df = generator(rng, cfg, system_id)
        except RejectedTable as exc:
            if stats is not None:
                stats.record_rejection(str(exc))
            continue
        if stats is not None:
            stats.accepted += 1
        return df
    raise RuntimeError(
        f"could not generate a valid table for {system_id!r} in {cfg.max_attempts} attempts"
    )


def swap_components(df: pd.DataFrame) -> pd.DataFrame:
    """Return the same physical system with components 1 and 2 exchanged.

    This is the component-order symmetry operation of plan Section 4: used as
    prior augmentation during pretraining, and as the second ordering needed by
    the symmetry and Gibbs-Duhem consistency metrics.

    **The descriptor blocks move with their components.** This function
    predates Framing B, and for a while handled only the schema columns -- so
    on a table carrying ``c1_*``/``c2_*`` it swapped the labels while leaving
    the descriptors pointing at the old molecules, silently describing the
    wrong chemistry. The D2 loader worked around it with a private wrapper;
    doing it here instead means no caller can forget. Blocks absent from the
    table are skipped, so Framing A tables are unaffected.
    """
    out = df.copy()
    out[schema.COMP1] = df[schema.COMP2].to_numpy()
    out[schema.COMP2] = df[schema.COMP1].to_numpy()
    out[schema.X1] = 1.0 - df[schema.X1].to_numpy()
    out[schema.LN_GAMMA1] = df[schema.LN_GAMMA2].to_numpy()
    out[schema.LN_GAMMA2] = df[schema.LN_GAMMA1].to_numpy()
    out[schema.SYSTEM_ID] = df[schema.SYSTEM_ID].astype(str) + "_swapped"
    if schema.Y1 in out.columns:
        out[schema.Y1] = 1.0 - df[schema.Y1].to_numpy()

    from thermotfm.datasets.descriptors import DESCRIPTOR_NAMES

    for name in (*DESCRIPTOR_NAMES, "family"):
        c1, c2 = f"c1_{name}", f"c2_{name}"
        if c1 in df.columns and c2 in df.columns:
            out[c1] = df[c2].to_numpy()
            out[c2] = df[c1].to_numpy()
    for a, b in (("comp1_name", "comp2_name"),):
        if a in df.columns and b in df.columns:
            out[a] = df[b].to_numpy()
            out[b] = df[a].to_numpy()
    return out
