"""A rerun must hold out the mixtures the published runs scored.

The stream that draws them is keyed on a split's name, and two splits were
renamed after the published runs were made. `splits.STREAM_NAMES` keeps the
names the draws were made under; this test is what stops that mapping, or the
key the runner builds from it, from being tidied away.

The reference is `reports/tables/held_out_systems.csv`, written by
`experiments/check_run_pairing.py` from the saved runs.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from thermotfm.config import load_config
from thermotfm.datasets.splits import load_split, stream_name
from thermotfm.tasks.registry import build_tasks
from thermotfm.utils.seeding import rng_for

REPO_ROOT = Path(__file__).resolve().parents[1]
RECORD = REPO_ROOT / "reports" / "tables" / "held_out_systems.csv"


@pytest.mark.parametrize("dataset", ["d1", "d2", "d3"])
def test_a_rerun_holds_out_the_published_mixtures(dataset: str) -> None:
    record = pd.read_csv(RECORD)
    record = record[record["dataset"] == dataset]
    cfg = load_config(REPO_ROOT / "configs" / "eval" / f"{dataset}_spread.yaml").to_dict()
    (split,) = cfg["splits"]
    df = load_split(split)
    task = next(t for t in build_tasks(cfg["tasks"]) if t.name == "xsys_pair_k2")
    for seed in cfg["seeds"]:
        # The key `eval.runner.run_predictions` builds.
        rng = rng_for(seed, f"task/{task.stream_key}/{stream_name(split)}")
        drawn = {inst.system_id for inst in task.instances(df, rng)}
        published = set(record.loc[record["seed"] == seed, "system_id"])
        assert published, f"{dataset} seed {seed} is absent from {RECORD.name}"
        assert drawn == published, (
            f"{dataset} seed {seed}: a rerun would score {len(drawn - published)} "
            f"mixtures the published run did not, and miss {len(published - drawn)}"
        )


def test_the_runner_keys_its_streams_on_the_mapped_name() -> None:
    source = (REPO_ROOT / "src" / "thermotfm" / "eval" / "runner.py").read_text()
    assert source.count("stream_name(split_name)") == 3
    assert "}/{split_name}" not in source
