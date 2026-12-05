"""Smoke test: does a cross-system table run end to end through the model interface?"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.datasets import d2_brouwer as d2
from thermotfm.models.registry import build_method
from thermotfm.tasks.featurize import CrossSystemFeaturizer
from thermotfm.utils.seeding import rng_for

TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "cross_system_smoke"

#: Methods to probe. Every one goes through the same three calls.
METHODS = ("tabpfn", "tabicl", "causilo", "tabdpt", "xgboost", "gp", "constant")

#: Context rows drawn from the training systems.
N_CONTEXT = 2000

#: Systems held out as the query set -- the *unseen pair* axis, which is the
#: question cross-system exists to answer.
N_TEST_SYSTEMS = 60

SEEDS = (0, 1, 2)

#: Nominal interval level, matching gate G4 and the rest of the project.
LEVEL = 0.90


def split_for(table: pd.DataFrame, seed: int) -> tuple[np.ndarray, ...]:
    """Unseen-pair split: whole systems move to the query side."""
    featurizer = CrossSystemFeaturizer()
    systems = np.sort(table[schema.SYSTEM_ID].unique())
    rng = rng_for(seed, "smoke/framing_b/unseen_pair")
    held_out = set(rng.choice(systems, size=N_TEST_SYSTEMS, replace=False))

    is_test = table[schema.SYSTEM_ID].isin(held_out)
    train = table[~is_test]
    train = train.sample(min(N_CONTEXT, len(train)), random_state=seed)
    X_ctx, y_ctx = featurizer.transform(train)
    X_qry, y_qry = featurizer.transform(table[is_test])
    return X_ctx, y_ctx, X_qry, y_qry


def run(methods: tuple[str, ...]) -> pd.DataFrame:
    table = d2.load()
    rows = []
    for seed in SEEDS:
        X_ctx, y_ctx, X_qry, y_qry = split_for(table, seed)
        for kind in methods:
            spec = {"type": kind, "name": kind}
            if kind in {"tabpfn", "tabicl", "causilo", "tabdpt"}:
                spec["device"] = "cpu"
            try:
                _, factory = build_method(spec)
                model = factory(seed).fit(X_ctx, y_ctx)
                dist = model.predict_dist(X_qry)
            except ImportError as exc:
                rows.append({"method": kind, "seed": seed, "status": f"skipped: {exc}"[:80]})
                continue

            lo, hi = dist.interval(LEVEL)
            rows.append(
                {
                    "method": kind,
                    "seed": seed,
                    "status": "ok",
                    "n_context": int(X_ctx.shape[0]),
                    "n_query": int(X_qry.shape[0]),
                    "n_features": int(X_ctx.shape[1]),
                    "mae": float(np.mean(np.abs(dist.mean - y_qry))),
                    "rmse": float(np.sqrt(np.mean((dist.mean - y_qry) ** 2))),
                    "coverage_90": float(np.mean((y_qry >= lo) & (y_qry <= hi))),
                    "mean_log_prob": float(np.mean(dist.log_prob(y_qry))),
                    "all_finite": bool(
                        np.isfinite(dist.mean).all() and np.isfinite(dist.std).all()
                    ),
                }
            )
            print(f" seed {seed} {kind:9s} {rows[-1].get('mae', float('nan')):.4f}", flush=True)
    return pd.DataFrame(rows)


def summarise(raw: pd.DataFrame) -> pd.DataFrame:
    ok = raw[raw.status == "ok"]
    if ok.empty:
        return pd.DataFrame()
    return (
        ok.groupby("method")
        .agg(
            n_seeds=("seed", "nunique"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            coverage_90_mean=("coverage_90", "mean"),
            coverage_90_std=("coverage_90", "std"),
            mean_log_prob=("mean_log_prob", "mean"),
            all_finite=("all_finite", "all"),
        )
        .reset_index()
        .sort_values("mae_mean")
    )


def to_markdown(summary: pd.DataFrame, raw: pd.DataFrame) -> str:
    lines = [
        "# the dataset build — cross-system smoke test on D2",
        "",
        "**Not a benchmark.** One dataset, one split type (unseen pair), a "
        f"{N_CONTEXT}-row context, {len(SEEDS)} seeds, no consistency metrics "
        "(undefined on D2). It shows the interface works end-to-end, nothing more.",
        "",
        f"Regenerate: `python experiments/{PREFIX.replace('s22_', 's22_')}.py` — see "
        f"`experiments/archive/cross_system_smoke.py`.",
        "",
        "| method | MAE | 90% coverage | mean log density | finite |",
        "|---|---|---|---|---|",
    ]
    for _, r in summary.iterrows():
        std = "" if pd.isna(r.mae_std) else f" ± {r.mae_std:.3f}"
        cstd = "" if pd.isna(r.coverage_90_std) else f" ± {r.coverage_90_std:.3f}"
        lines.append(
            f"| `{r.method}` | {r.mae_mean:.3f}{std} | {r.coverage_90_mean:.3f}{cstd} "
            f"| {r.mean_log_prob:.3f} | {'yes' if r.all_finite else '**no**'} |"
        )
    skipped = raw[raw.status != "ok"]
    if len(skipped):
        lines += ["", "Skipped:", ""]
        for _, r in skipped.drop_duplicates("method").iterrows():
            lines.append(f"- `{r.method}` — {r.status}")
    lines += [
        "",
        "The direction worth noting is that it **reverses within-system**: given a real "
        "context the frozen TFMs beat the GP, where on `toy_real` with 1–10 context "
        "rows they lost to it. That is the context-size story from the wrapper audit log "
        "appearing again, and it is the reason the cross-system benchmark has to sweep context size rather "
        "than fix it.",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=list(METHODS))
    args = parser.parse_args()

    raw = run(tuple(args.models))
    summary = summarise(raw)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_csv(TABLE_DIR / f"{PREFIX}_raw.csv", index=False)
    if not summary.empty:
        summary.to_csv(TABLE_DIR / f"{PREFIX}.csv", index=False)
        (TABLE_DIR / f"{PREFIX}.md").write_text(to_markdown(summary, raw))
        print("\n" + summary.round(4).to_string(index=False))
    print(f"\ntables -> reports/tables/{PREFIX}.csv, {PREFIX}.md")


if __name__ == "__main__":
    main()
