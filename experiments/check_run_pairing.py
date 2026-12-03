"""Do the passes a report joins actually score the same systems?

    PYTHONPATH=src python experiments/check_run_pairing.py

`report_learning_curves.py` reads three passes per dataset -- the base grid
cell and the two continued-pretraining variants -- and refuses to write its
tables when they disagree about which systems they scored. That refusal is
correct and it is also where the trail goes cold: it says *that* the passes
disagree, not *why*, and the why lives in a config field and a file
timestamp that no committed artifact records.

This writes that: one row per (dataset, seed, pass) with the system count,
the eligibility floor the run actually used, and when it was written. It
reads `results/eval/` and calls no model.

**The failure it was written for** (2026-12-03). `d1_spread.yaml` carried
`min_rows: 15`; commit `4bf1dc6` restored it to the published `10`. The two
variant passes had already run under the old floor, the base grid cell ran
after the fix, and the pair stopped matching -- 11 systems against 23 on D1,
7 against 34 on D3. Nothing downstream could have told you that; the
aggregate tables are from before either run and reproduce neither.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from thermotfm.config import REPO_ROOT

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
CONFIG_DIR = REPO_ROOT / "configs" / "eval"

DATASETS = ("d1", "d2", "d3")
SEEDS = (0, 1, 2)
N_CONTEXT = 1000

#: ``pass -> run directory``, the three `report_learning_curves.load` joins.
PASSES = {
    "base": "{ds}_spread_n{n}",
    "thermo": "variant_thermo_{ds}_n{n}",
    "general": "variant_general_{ds}_n{n}",
}

#: The rung the comparison is made on. Eligibility is fixed across rungs by
#: construction, so one is enough and k = 2 is present in every pass.
TASK = "xsys_pair_k2"


def _config_min_rows(path: Path) -> int | None:
    """The eligibility floor a config resolves to, following `base:`."""
    seen: set[Path] = set()
    while path.exists() and path not in seen:
        seen.add(path)
        cfg = yaml.safe_load(path.read_text()) or {}
        tasks = cfg.get("tasks")
        if tasks:
            floors = {t.get("min_rows") for t in tasks}
            return sorted(floors)[0] if len(floors) == 1 else -1
        parent = cfg.get("base")
        if not parent:
            return None
        path = CONFIG_DIR / parent
    return None


def audit() -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        for name, template in PASSES.items():
            run = template.format(ds=ds, n=N_CONTEXT)
            pred = EVAL_DIR / run / "predictions.parquet"
            if not pred.exists():
                rows.append({"dataset": ds, "pass": name, "run": run,
                             "present": False})
                continue
            frame = pd.read_parquet(pred, columns=["seed", "task", "system_id"])
            frame = frame[frame["task"] == TASK]
            cfg = json.loads((EVAL_DIR / run / "config.json").read_text())
            floors = {t.get("min_rows") for t in cfg.get("tasks", [])}
            for seed in SEEDS:
                here = frame[frame["seed"] == seed]
                rows.append({
                    "dataset": ds, "pass": name, "run": run, "present": True,
                    "seed": seed, "task": TASK,
                    "n_systems": int(here["system_id"].nunique()),
                    "min_rows_run": (sorted(floors)[0] if len(floors) == 1
                                     else -1),
                    "min_rows_config": _config_min_rows(
                        CONFIG_DIR / f"{'variant_' if name != 'base' else ''}"
                        f"{ds}{'' if name != 'base' else '_spread'}.yaml"),
                    "written": pd.Timestamp(pred.stat().st_mtime, unit="s"),
                })
    return pd.DataFrame(rows)


def verdict(table: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, seed): do the three passes agree, and on what count?"""
    ok = table[table["present"]]
    rows = []
    for (ds, seed), g in ok.groupby(["dataset", "seed"], sort=True):
        counts = dict(zip(g["pass"], g["n_systems"], strict=True))
        floors = dict(zip(g["pass"], g["min_rows_run"], strict=True))
        rows.append({
            "dataset": ds, "seed": int(seed),
            **{f"n_systems_{k}": v for k, v in counts.items()},
            **{f"min_rows_{k}": v for k, v in floors.items()},
            "paired": len(set(counts.values())) == 1,
            "floors_agree": len(set(floors.values())) == 1,
        })
    return pd.DataFrame(rows)


def main() -> None:
    table = audit()
    out = verdict(table)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE_DIR / "s36_run_pairing_audit.csv", index=False)
    out.to_csv(TABLE_DIR / "s36_run_pairing_verdict.csv", index=False)
    print(out.to_string(index=False))
    bad = out[~out["paired"]]
    print(f"\n  {len(bad)} of {len(out)} (dataset, seed) cells are unpaired")
    if len(bad):
        print("  the report scripts will refuse until these agree; the usual"
              "\n  cause is a config floor that moved after one pass had run.")
    print(f"\n  -> {(TABLE_DIR / 's36_run_pairing_verdict.csv').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
