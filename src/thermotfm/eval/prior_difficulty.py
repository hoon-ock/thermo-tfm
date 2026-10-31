"""Is one prior simply harder than the other?

The Stage 1 claim rests on a comparison of two pretrained models' *losses*. If
the thermodynamic prior's tables were intrinsically easier to predict than the
random-MLP prior's, a lower loss would say nothing about whether physics is a
useful inductive bias -- it would only say the task was easier.

This module measures that confound directly: a model-free reference (a GP, the
same one used as an S1.4 baseline) is fitted to held-out tables from each
prior, under the same context/query split. Its error is a proxy for how much
signal each prior's tables contain. The numbers belong in the S1.4 report
next to the pretraining losses.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from thermotfm.eval.accuracy import mae, rmse
from thermotfm.eval.calibration import gaussian_nll
from thermotfm.models.baselines.gp import GPRegressor
from thermotfm.train.priors import PriorLoader


def prior_difficulty(
    prior: PriorLoader, *, n_tables: int = 60, context_frac: float = 0.5
) -> dict[str, Any]:
    """Fit a GP to each of ``n_tables`` tables and summarise its held-out error.

    Args:
        prior: the loader to draw from. Build it with a seed disjoint from any
            pretraining stream.
        n_tables: how many tables to score.
        context_frac: fraction of each table's rows used as context.

    Returns:
        Mean and median GP error on z-scored targets, so the two priors are on
        a common scale. Lower means the prior's tables are easier.
    """
    maes, rmses, nlls = [], [], []
    seen = 0
    for batch in prior:
        x = batch["x"].cpu().numpy()
        y = batch["y"].cpu().numpy()
        for b in range(x.shape[0]):
            if seen >= n_tables:
                break
            n = x.shape[1]
            n_ctx = max(2, int(round(context_frac * n)))
            model = GPRegressor().fit(x[b, :n_ctx], y[b, :n_ctx])
            dist = model.predict_dist(x[b, n_ctx:])
            truth = y[b, n_ctx:]
            maes.append(mae(truth, dist.mean))
            rmses.append(rmse(truth, dist.mean))
            nlls.append(gaussian_nll(truth, dist.mean, dist.std))
            seen += 1
        if seen >= n_tables:
            break

    return {
        "prior": prior.name,
        "n_tables": seen,
        "context_frac": context_frac,
        "gp_mae_mean": float(np.mean(maes)),
        "gp_mae_median": float(np.median(maes)),
        "gp_rmse_mean": float(np.mean(rmses)),
        "gp_nll_median": float(np.median(nlls)),
        "note": "errors are on z-scored targets, so both priors share a scale",
    }
