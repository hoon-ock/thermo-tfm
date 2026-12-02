"""Process-level evaluation: from predicted activity coefficients to a column.

Property-level results (S3.6-S3.6d) stop at ln gamma, bubble pressure, y1 and
relative volatility. This package adds the design level named in
``docs/PROCESS_MODELING_MEMO.md`` section 6b. Step 1, system selection, lives
here; the design, reference and simulator steps build on the same pieces.

The layering is deliberate: :mod:`isobar` and :mod:`reference` touch only
measured data, :mod:`nrtl_refit` turns any ``(x, T, ln gamma)`` table into NRTL
parameters -- the measured one here, a predicted one in step 4 -- and
:mod:`spec` holds the separation problem. Nothing in this package reads a
method's score, which is what keeps the selection honest.
"""

from thermotfm.process import (
    aggregate,
    bubble,
    curves,
    importance,
    isobar,
    mccabe,
    nrtl_refit,
    reference,
    reference_design,
    selection,
    spec,
)

#: :mod:`thermotfm.process.column` is **not** imported here. It needs
#: ``biosteam``, which lives only in the separate design environment, so
#: importing it eagerly would make this package unusable in
#: ``thermo-tfm-frozen`` -- the environment that produced every committed
#: Stage 2-3 number and runs the test suite.
__all__ = [
    "aggregate",
    "bubble",
    "curves",
    "importance",
    "isobar",
    "mccabe",
    "nrtl_refit",
    "reference",
    "reference_design",
    "selection",
    "spec",
]
