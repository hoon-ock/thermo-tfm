"""S3.5 Stage A gate: read the cross-prior screen into a table.

    python experiments/archive/s35_screen_report.py

Turns `results/eval/s35_crossprior/cross_prior.json` into
`reports/tables/s35_crossprior_matrix.csv` and
`s35_crossprior_verdict.csv`, so the gate decision is quoted from a committed
file rather than from a log line.

**Losses are comparable within a column only.** Different priors have
different intrinsic entropy, so "arm X scores 2.05 and arm Y scores 2.24" means
something when both are read on the same evaluation prior and nothing at all
across priors. Every statistic below is within-column by construction.
"""

from __future__ import annotations

import json

import pandas as pd

from thermotfm.config import REPO_ROOT

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
RUN = "s35_crossprior"

#: Which model forms each arm's prior contained. Read off the configs the arms
#: were pretrained with; kept here so the verdict column is derivable.
ARM_MODELS = {
    "nrtl": ("nrtl",),
    "nrtl_wilson": ("nrtl", "wilson"),
    "three": ("nrtl", "wilson", "uniquac"),
}

#: Evaluation prior label -> the model form it generates.
PRIOR_MODEL = {"p_nrtl": "nrtl", "p_wilson": "wilson", "p_uniquac": "uniquac"}


def load() -> dict:
    path = EVAL_DIR / RUN / "cross_prior.json"
    if not path.exists():
        raise SystemExit(
            f"{path} missing. Run `sbatch scripts/s35_screen.sbatch` and rsync back."
        )
    data = json.loads(path.read_text())
    if "summary" not in data:
        raise SystemExit(f"{RUN} produced no matrix: {data.get('skipped', data)}")
    return data


def matrix(data: dict) -> pd.DataFrame:
    rows = []
    for arm, priors in data["summary"].items():
        for prior, stats in priors.items():
            rows.append({
                "arm": arm,
                "arm_models": ";".join(ARM_MODELS.get(arm, ())),
                "eval_prior": prior,
                "eval_model": PRIOR_MODEL.get(prior, prior),
                "saw_this_model": PRIOR_MODEL.get(prior) in ARM_MODELS.get(arm, ()),
                "n_models_in_prior": len(ARM_MODELS.get(arm, ())),
                "loss_mean": float(stats["mean"]),
                "loss_std": float(stats["std"]),
            })
    out = pd.DataFrame(rows)
    # Rank within the column, which is the only comparison that is defined.
    out["rank_in_column"] = out.groupby("eval_prior")["loss_mean"].rank("min").astype(int)
    return out.sort_values(["eval_prior", "loss_mean"]).reset_index(drop=True)


def verdict(mat: pd.DataFrame) -> pd.DataFrame:
    """Does seeing a model form help on that model form's tables?

    Two statements per column, kept apart because the three arms differ in
    prior *breadth* as well as in content:

    * `winner_saw_the_model` -- the gate's literal question.
    * `gap_seen_vs_unseen` -- the loss difference between the best arm that saw
      the column's model and the best arm that did not, in that column. This is
      the effect size the ladder would be measuring, against the seed std.
    """
    rows = []
    for prior, g in mat.groupby("eval_prior"):
        best = g.loc[g["loss_mean"].idxmin()]
        seen = g[g["saw_this_model"]]
        unseen = g[~g["saw_this_model"]]
        gap = (
            float(unseen["loss_mean"].min() - seen["loss_mean"].min())
            if len(seen) and len(unseen) else float("nan")
        )
        rows.append({
            "eval_prior": prior,
            "eval_model": PRIOR_MODEL.get(prior, prior),
            "winner": best["arm"],
            "winner_saw_the_model": bool(best["saw_this_model"]),
            "winner_loss": float(best["loss_mean"]),
            "n_arms_that_saw_it": int(len(seen)),
            "gap_seen_vs_unseen": gap,
            "max_seed_std_in_column": float(g["loss_std"].max()),
            "gap_exceeds_seed_std": bool(gap > g["loss_std"].max()) if gap == gap else None,
        })
    return pd.DataFrame(rows)


def versus_distance(ver: pd.DataFrame) -> pd.DataFrame:
    """The first two points of RQ4's curve, from files that already exist.

    For each evaluation prior, the measured model-form distance from the arm
    that did *not* see it (the NRTL-only arm) beside the loss that arm pays for
    not having seen it. Two points is not a trend, and the table says so in a
    column rather than leaving a reader to infer it -- but if the ordering had
    come out backwards, Stage C's premise would be in trouble and this is where
    that would show.
    """
    dist_path = TABLE_DIR / "s35_model_distance.csv"
    if not dist_path.exists():
        return pd.DataFrame()
    dist = pd.read_csv(dist_path)
    lookup = {(r.model_a, r.model_b): r.d_abs for r in dist.itertuples()}

    rows = []
    for r in ver.itertuples():
        if r.n_arms_that_saw_it == len(ARM_MODELS):
            continue                      # every arm saw it; no gap to explain
        rows.append({
            "eval_model": r.eval_model,
            "distance_from_nrtl_only_arm": lookup.get(("nrtl", r.eval_model)),
            "loss_gap_seen_vs_unseen": r.gap_seen_vs_unseen,
            "gap_exceeds_seed_std": r.gap_exceeds_seed_std,
            "n_points": len(ver) - 1,
            "note": "two points: directional only, not a fitted trend",
        })
    return pd.DataFrame(rows).sort_values("distance_from_nrtl_only_arm")


def main() -> None:
    data = load()
    mat = matrix(data)
    ver = verdict(mat)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    frames = (("crossprior_matrix", mat), ("crossprior_verdict", ver),
              ("screen_vs_distance", versus_distance(ver)))
    for name, frame in frames:
        if frame.empty:
            print(f"  [empty] s35_{name}.csv not written")
            continue
        path = TABLE_DIR / f"s35_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"wrote {path.relative_to(REPO_ROOT)} ({len(frame)} rows)")

    print("\nloss matrix (comparable within a column only):")
    print(mat.pivot(index="arm", columns="eval_prior", values="loss_mean").to_string())
    print("\nverdict:")
    print(ver.to_string(index=False))
    vd = versus_distance(ver)
    if not vd.empty:
        print("\nloss penalty against measured model-form distance:")
        print(vd.to_string(index=False))
    print(f"\ncrossover_holds as reported by the diagnostic: {data.get('crossover_holds')}"
          "  (None is expected: `crossover_holds` only handles a 2x2)")


if __name__ == "__main__":
    main()
