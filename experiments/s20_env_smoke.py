"""S2.0: do the Tier 1 TFMs install and run on this machine, and what is their API?

    python experiments/s20_env_smoke.py              # run every cell
    python experiments/s20_env_smoke.py --models tabpfn causilo
    python experiments/s20_env_smoke.py --worker tabpfn cpu framing_a   # one cell

This is an **environment check, not a Stage 2 experiment**. It answers two
questions that the S2.1 wrapper design depends on and that documentation cannot
settle:

1. Does each model expose a predictive distribution, and through which call?
   The reframed core claim leads with calibration, so ``predict_dist(X_qry)`` is
   the load-bearing half of the common wrapper. A model that only returns a mean
   would need a different treatment, and we must know which before writing it.
2. Does the install survive on Apple Silicon, at what speed and memory?

Each cell runs in its **own subprocess**. A model that segfaults or exhausts
memory then costs one row rather than the whole sweep, and ``ru_maxrss`` is a
clean per-cell peak instead of a running maximum over every model loaded so far.

Accuracy here is a liveness check only -- it says the model ran, not that it is
good. No number from this script belongs in a results table.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.generators import base, nrtl

TABLE_DIR = REPO_ROOT / "reports" / "tables"

#: Models to probe. Mitra is absent on purpose: it installs through
#: ``autogluon.tabular[mitra]``, whose dependency tree is large enough that it
#: belongs in its own environment. See the S2.0 log.
MODELS = ("tabpfn", "tabicl", "causilo", "tabdpt")
DEVICES = ("cpu", "mps")
PROBES = ("framing_a", "framing_b")

#: The 90% interval, matching the calibration metric gate G4 is stated in.
QUANTILE_LEVELS = [0.05, 0.5, 0.95]

#: The exact call that yields a predictive distribution, per package. They all
#: converge on an ``output_type=`` keyword but disagree on the companion
#: argument and on the returned shape -- which is the finding this script exists
#: to pin down, so it is recorded verbatim rather than described.
API_NOTES = {
    "tabpfn": 'predict(X, output_type="quantiles", quantiles=[...])',
    "tabicl": 'predict(X, output_type="quantiles", alphas=[...])',
    "causilo": 'predict(X, output_type="quantiles", quantiles=[...])',
    "tabdpt": 'predict(X, output_type="full") -> distribution_quantiles(pred, [...])',
}

SEED = 0
N_DESCRIPTORS = 28  # + T_K and x1 -> 30 columns, the Framing B target width


# --------------------------------------------------------------------------- #
# Probe tables -- drawn from our own generators, so the smoke test sees the
# real schema and the real signal shape rather than ``make_regression`` noise.
# --------------------------------------------------------------------------- #


def probe_framing_a() -> tuple[np.ndarray, np.ndarray]:
    """One binary system: features ``(T_K, x1)``, target ``ln gamma1``.

    Exactly what Stage 1 ran, so a timing here is comparable with the toy TFM.
    """
    rng = np.random.default_rng(SEED)
    cfg = base.GeneratorConfig(n_rows=200)
    table = nrtl.generate_table(rng, cfg, system_id="smoke_a")
    X = table[[schema.T_K, schema.X1]].to_numpy(dtype=float)
    y = table[schema.LN_GAMMA1].to_numpy(dtype=float)
    return X, y


def probe_framing_b() -> tuple[np.ndarray, np.ndarray]:
    """Many systems stacked, with per-component descriptor columns.

    The Stage 2 shape. Descriptors are random but **constant within a system**,
    which is how real molecular descriptors behave; filling them with per-row
    noise would understate how hard the column structure is to use.
    """
    rng = np.random.default_rng(SEED)
    cfg = base.GeneratorConfig(n_rows=60)
    tables, descriptors = [], []
    for i in range(17):  # 17 x 60 = 1020 rows
        tables.append(nrtl.generate_table(rng, cfg, system_id=f"smoke_b_{i}"))
        descriptors.append(np.tile(rng.normal(size=N_DESCRIPTORS), (cfg.n_rows, 1)))
    df = pd.concat(tables, ignore_index=True)
    X = np.hstack([df[[schema.T_K, schema.X1]].to_numpy(dtype=float), np.vstack(descriptors)])
    return X, df[schema.LN_GAMMA1].to_numpy(dtype=float)


PROBE_BUILDERS = {"framing_a": probe_framing_a, "framing_b": probe_framing_b}


def split(X: np.ndarray, y: np.ndarray, frac: float = 0.7):
    """Context/query split, shuffled.

    Shuffling is not cosmetic: the generators emit rows ordered by temperature,
    and a Stage 1 bug came from splitting them unshuffled, which silently turned
    every run into temperature extrapolation.
    """
    idx = np.random.default_rng(SEED).permutation(len(X))
    cut = int(frac * len(X))
    ctx, qry = idx[:cut], idx[cut:]
    return X[ctx], y[ctx], X[qry], y[qry]


# --------------------------------------------------------------------------- #
# Per-model adapters. Each returns (mean, quantiles[n, 3], api_note).
# --------------------------------------------------------------------------- #


def _stack_quantiles(obj) -> np.ndarray:
    """Normalise the four packages' quantile return shapes to ``(n, n_levels)``.

    They disagree: a list of per-level arrays, an ``(n, levels)`` matrix, or a
    dict keyed by output type. The wrapper will need exactly this shim, so it is
    written once here and recorded.
    """
    if isinstance(obj, dict):
        obj = obj.get("quantiles", next(iter(obj.values())))
    arr = np.asarray(obj, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    # list-of-arrays comes back as (n_levels, n); transpose to (n, n_levels)
    if arr.shape[0] == len(QUANTILE_LEVELS) and arr.shape[0] != arr.shape[1]:
        arr = arr.T
    return arr


def run_tabpfn(Xc, yc, Xq, device):
    from tabpfn import TabPFNRegressor

    m = TabPFNRegressor(device=device, random_state=SEED)
    t0 = time.perf_counter()
    m.fit(Xc, yc)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    mean = np.asarray(m.predict(Xq, output_type="mean"), dtype=float)
    q = _stack_quantiles(m.predict(Xq, output_type="quantiles", quantiles=QUANTILE_LEVELS))
    return mean, q, time.perf_counter() - t0, fit_s, API_NOTES["tabpfn"]


def run_tabicl(Xc, yc, Xq, device):
    from tabicl import TabICLRegressor

    m = TabICLRegressor(device=device, random_state=SEED)
    t0 = time.perf_counter()
    m.fit(Xc, yc)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    mean = np.asarray(m.predict(Xq, output_type="mean"), dtype=float)
    q = _stack_quantiles(m.predict(Xq, output_type="quantiles", alphas=QUANTILE_LEVELS))
    return mean, q, time.perf_counter() - t0, fit_s, API_NOTES["tabicl"]


def run_causilo(Xc, yc, Xq, device):
    from causilo import CausiloRegressor

    m = CausiloRegressor(device=device, random_state=SEED)
    t0 = time.perf_counter()
    m.fit(Xc, yc)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    mean = np.asarray(m.predict(Xq, output_type="mean"), dtype=float)
    q = _stack_quantiles(m.predict(Xq, output_type="quantiles", quantiles=QUANTILE_LEVELS))
    return mean, q, time.perf_counter() - t0, fit_s, API_NOTES["causilo"]


def run_tabdpt(Xc, yc, Xq, device):
    import tabdpt
    from tabdpt import TabDPTRegressor

    m = TabDPTRegressor(device=device)
    t0 = time.perf_counter()
    m.fit(Xc, yc)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    full = m.predict(Xq, seed=SEED, output_type="full")
    mean = np.asarray(tabdpt.distribution_mean(full), dtype=float)
    q = _stack_quantiles(tabdpt.distribution_quantiles(full, quantiles=QUANTILE_LEVELS))
    return mean, q, time.perf_counter() - t0, fit_s, API_NOTES["tabdpt"]


RUNNERS = {"tabpfn": run_tabpfn, "tabicl": run_tabicl,
           "causilo": run_causilo, "tabdpt": run_tabdpt}


# --------------------------------------------------------------------------- #
# Worker: one (model, device, probe) cell, in its own process
# --------------------------------------------------------------------------- #


def peak_rss_mb() -> float:
    """Peak resident set of this process. macOS reports bytes, Linux kilobytes."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / 1024**2 if sys.platform == "darwin" else raw / 1024


def run_cell(model: str, device: str, probe: str) -> dict:
    import importlib.metadata as md

    row = {"model": model, "device": device, "probe": probe,
           "version": None, "status": "ok", "detail": ""}
    try:
        row["version"] = md.version(model)
        X, y = PROBE_BUILDERS[probe]()
        Xc, yc, Xq, yq = split(X, y)
        if device == "mps":
            # Metal has no float64 at all. TabICL and Causilo cast internally;
            # TabDPT does not and raises, so the cast belongs in the shared path
            # rather than in one adapter -- the S2.1 wrapper will need it too.
            Xc, yc, Xq = (a.astype(np.float32) for a in (Xc, yc, Xq))
        row.update(n_context=len(Xc), n_query=len(Xq), n_features=X.shape[1])

        mean, q, pred_s, fit_s, api = RUNNERS[model](Xc, yc, Xq, device)

        lo, hi = q[:, 0], q[:, -1]
        row.update(
            fit_s=round(fit_s, 2),
            predict_s=round(pred_s, 2),
            peak_rss_mb=round(peak_rss_mb(), 0),
            mae=round(float(np.mean(np.abs(mean - yq))), 4),
            coverage90=round(float(np.mean((yq >= lo) & (yq <= hi))), 3),
            quantile_api=api,
            quantile_shape=str(q.shape),
        )
    except Exception as exc:  # noqa: BLE001 - the failure is the result here
        row["status"] = "FAIL"
        row["detail"] = f"{type(exc).__name__}: {exc}"[:200]
    return row


# --------------------------------------------------------------------------- #
# Parent
# --------------------------------------------------------------------------- #


def merge_with_saved(fresh: pd.DataFrame) -> pd.DataFrame:
    """Update the saved table in place rather than replacing it.

    ``--models tabpfn`` must not erase the other models\' rows. Without this a
    split sweep silently narrows the table to whatever ran last, which looks
    identical to "the other models were never probed" -- and splitting the sweep
    is exactly what ``--models``/``--devices`` exist for.
    """
    path = TABLE_DIR / "s20_env_smoke.csv"
    if path.exists():
        key = ["model", "device", "probe"]
        prior = pd.read_csv(path)
        stale = prior.merge(fresh[key].assign(_replaced=True), on=key, how="left")
        fresh = pd.concat([stale[stale._replaced.isna()].drop(columns="_replaced"), fresh],
                          ignore_index=True)
    order = {m: i for i, m in enumerate(MODELS)}
    return (fresh.assign(_o=fresh.model.map(order))
            .sort_values(["_o", "device", "probe"])
            .drop(columns="_o")
            .reset_index(drop=True))


def to_markdown(t: pd.DataFrame) -> str:
    ok = t[t.status == "ok"]
    lines = [
        "# S2.0 — Tier 1 TFM environment smoke test",
        "",
        f"`{platform.platform()}` · Python {platform.python_version()}",
        "",
        "**Environment check, not a result.** The `mae` column only shows the model",
        "ran; nothing here belongs in a results table.",
        "",
        "## Does each model give a predictive distribution?",
        "",
        "| model | version | call that returns quantiles | shape |",
        "|---|---|---|---|",
    ]
    for model, g in ok.groupby("model", sort=True):
        r = g.iloc[0]
        lines.append(f"| `{model}` | {r.version} | `{r.quantile_api}` | {r.quantile_shape} |")
    lines += [
        "",
        "## Per cell",
        "",
        "| model | device | probe | rows (ctx/qry) × feat | fit s | predict s "
        "| peak RSS MB | 90% cov | status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in t.iterrows():
        if r.status != "ok":
            lines.append(f"| `{r.model}` | {r.device} | {r.probe} | — | — | — | — | — "
                         f"| **FAIL** {r.detail} |")
        else:
            lines.append(
                f"| `{r.model}` | {r.device} | {r.probe} "
                f"| {int(r.n_context)}/{int(r.n_query)} × {int(r.n_features)} "
                f"| {r.fit_s} | {r.predict_s} | {r.peak_rss_mb:.0f} | {r.coverage90} | ok |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="*", default=list(MODELS))
    p.add_argument("--devices", nargs="*", default=list(DEVICES))
    p.add_argument("--probes", nargs="*", default=list(PROBES))
    p.add_argument("--worker", nargs=3, metavar=("MODEL", "DEVICE", "PROBE"),
                   help="internal: run one cell and print JSON")
    args = p.parse_args()

    if args.worker:
        print("@@JSON@@" + json.dumps(run_cell(*args.worker)))
        return

    rows = []
    for model in args.models:
        for device in args.devices:
            for probe in args.probes:
                print(f"--- {model:8s} {device:4s} {probe}", flush=True)
                proc = subprocess.run(
                    [sys.executable, "-u", __file__, "--worker", model, device, probe],
                    capture_output=True, text=True, cwd=REPO_ROOT, timeout=1800,
                )
                tag = [ln for ln in proc.stdout.splitlines() if ln.startswith("@@JSON@@")]
                if tag:
                    row = json.loads(tag[0][len("@@JSON@@"):])
                else:  # the process died without reporting -- record that, not nothing
                    row = {"model": model, "device": device, "probe": probe, "status": "FAIL",
                           "detail": f"worker exited {proc.returncode}: "
                                     f"{(proc.stderr or '')[-160:]}"}
                rows.append(row)
                print(f"    {row['status']}  {row.get('detail', '')}", flush=True)

    t = merge_with_saved(pd.DataFrame(rows))
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLE_DIR / "s20_env_smoke.csv", index=False)
    (TABLE_DIR / "s20_env_smoke.md").write_text(to_markdown(t))

    n_ok = int((t.status == "ok").sum())
    print(f"\n=== {n_ok}/{len(t)} cells ok ===")
    print(t[["model", "device", "probe", "status"]].to_string(index=False))
    print("\ntables -> reports/tables/s20_env_smoke.md")


if __name__ == "__main__":
    main()
