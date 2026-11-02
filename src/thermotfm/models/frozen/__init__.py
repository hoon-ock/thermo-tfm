"""Frozen production TFMs (TabPFN, TabICL, Causilo, TabDPT) -- Stage 2.

Deferred by decision: Stage 1 judges feasibility on the *relative* gain of the
thermodynamic prior over the general prior at identical architecture and
compute, which frozen reference models cannot provide. The wrapper slot is kept
so S2.1 is purely additive: implement
:class:`~thermotfm.models.base.TFMRegressor` once per model and register it in
:mod:`thermotfm.models.registry`.

Install with ``pip install -e ".[frozen]"`` (tabpfn, tabicl, causilo, tabdpt).
Mitra is absent on purpose -- it arrives through ``autogluon.tabular[mitra]``,
whose dependency tree belongs in its own environment.

Three things the S2.0 smoke test settled, all of which shape the wrappers
(evidence and timings in ``docs/log/2026-11-01-s20-env-smoke.md``):

* **All four return a predictive distribution through ``predict(X,
  output_type=...)``**, so ``predict_dist`` needs only a thin per-model shim.
  They disagree on the companion argument -- ``quantiles=`` everywhere except
  TabICL, which calls it ``alphas=`` -- and on the returned shape, which is a
  list of per-level arrays, an ``(n, levels)`` matrix, or a dict. TabDPT routes
  through ``output_type="full"`` plus ``distribution_quantiles``.
* **TabPFN and TabICL also expose binned logits** (``output_type="full"`` /
  ``"main"``), the same bar-distribution representation the toy TFM's Riemann
  head uses, so NLL can be computed natively for those two rather than fitted
  back from quantiles.
* **Metal has no float64.** Inputs must be cast to ``float32`` on MPS; TabDPT
  raises without it while the others cast internally. This is a property of the
  device, so it belongs in the shared path rather than in one wrapper. CPU stays
  the reference device -- MPS silently falls back for unsupported ops.

TabPFN additionally refuses to download weights without a one-time licence
acceptance and a ``TABPFN_TOKEN`` environment variable.
"""
