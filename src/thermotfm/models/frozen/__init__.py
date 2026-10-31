"""Frozen production TFMs (TabPFN, TabICLv2, ...) -- Stage 2.

Deferred by decision: Stage 1 judges feasibility on the *relative* gain of the
thermodynamic prior over the general prior at identical architecture and
compute, which frozen reference models cannot provide. The wrapper slot is kept
so S2.1 is purely additive: implement
:class:`~thermotfm.models.base.TFMRegressor` once per model and register it in
:mod:`thermotfm.models.registry`.

Install the dependencies with ``pip install -e ".[frozen]"`` (tabpfn, tabicl).
"""
