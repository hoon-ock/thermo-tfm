"""The shared table schema.

Every generator (``src/thermotfm/generators``) and every real-data loader
(``src/thermotfm/datasets``) emits a :class:`pandas.DataFrame` with these
columns, in SI units with the unit in the column name. Nothing downstream
(tasks, models, eval) reads any other column name, so adding a Stage 2/3
dataset means writing a loader, not touching the pipeline.
"""

from __future__ import annotations

import pandas as pd

# --- identity -----------------------------------------------------------------
SYSTEM_ID = "system_id"  # unique per (component pair, ordering, source table)
COMP1 = "comp1"  # component-1 name (fictitious id for synthetic data)
COMP2 = "comp2"

# --- conditions ---------------------------------------------------------------
T_K = "T_K"  # temperature, K
P_PA = "P_Pa"  # pressure, Pa (NaN where undefined, e.g. isothermal gamma data)
X1 = "x1"  # liquid mole fraction of component 1, mol/mol

# --- targets ------------------------------------------------------------------
LN_GAMMA1 = "ln_gamma1"  # natural log activity coefficient of component 1
LN_GAMMA2 = "ln_gamma2"

# --- provenance ---------------------------------------------------------------
MODEL_NAME = "model_name"  # generating thermodynamic model, or "experiment"
SOURCE = "source"  # generator config name, or dataset/citation id
NOISE_SIGMA = "noise_sigma"  # std of the noise added to ln_gamma (0.0 if none)

REQUIRED_COLUMNS: tuple[str, ...] = (
    SYSTEM_ID,
    COMP1,
    COMP2,
    T_K,
    P_PA,
    X1,
    LN_GAMMA1,
    LN_GAMMA2,
    MODEL_NAME,
    SOURCE,
    NOISE_SIGMA,
)

# Columns real VLE loaders (S1.5+) may add. Downstream code must not require them.
Y1 = "y1"  # vapor mole fraction of component 1, mol/mol
OPTIONAL_COLUMNS: tuple[str, ...] = (Y1,)

FLOAT_COLUMNS: tuple[str, ...] = (T_K, P_PA, X1, LN_GAMMA1, LN_GAMMA2, NOISE_SIGMA)
STRING_COLUMNS: tuple[str, ...] = (SYSTEM_ID, COMP1, COMP2, MODEL_NAME, SOURCE)


class SchemaError(ValueError):
    """Raised when a table does not conform to the shared schema."""


def empty_table() -> pd.DataFrame:
    """Return a correctly typed, zero-row table. Useful as a concat seed."""
    data = {c: pd.Series(dtype="float64") for c in FLOAT_COLUMNS}
    data.update({c: pd.Series(dtype="object") for c in STRING_COLUMNS})
    return pd.DataFrame(data)[list(REQUIRED_COLUMNS)]


def validate_table(df: pd.DataFrame, *, allow_nan_targets: bool = False) -> pd.DataFrame:
    """Check a table against the shared schema and return it with ordered columns.

    Args:
        df: candidate table.
        allow_nan_targets: permit NaN in ``ln_gamma1``/``ln_gamma2``. Real VLE
            data often reports only one of the two, and dense-grid query tables
            carry no targets at all.

    Returns:
        The same data with ``REQUIRED_COLUMNS`` first, then any optional columns.

    Raises:
        SchemaError: on a missing column, wrong dtype, or an out-of-range value.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"missing required columns: {missing}")

    for col in FLOAT_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise SchemaError(f"column {col!r} must be numeric, got {df[col].dtype}")

    # Conditions must always be present and physical.
    if df[T_K].isna().any() or (df[T_K] <= 0).any():
        raise SchemaError(f"{T_K} must be present and > 0")
    if df[X1].isna().any() or (df[X1] < 0).any() or (df[X1] > 1).any():
        raise SchemaError(f"{X1} must be present and within [0, 1]")
    if not allow_nan_targets:
        for col in (LN_GAMMA1, LN_GAMMA2):
            if df[col].isna().any():
                raise SchemaError(f"{col} contains NaN (pass allow_nan_targets=True if intended)")
    if (df[NOISE_SIGMA] < 0).any():
        raise SchemaError(f"{NOISE_SIGMA} must be >= 0")

    extras = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    return df[list(REQUIRED_COLUMNS) + extras]
