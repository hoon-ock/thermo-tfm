# Retired scripts

Not part of the pipeline. Kept so that results already published from them stay
regenerable, and so the reasoning behind a choice is still readable.

The pipeline is three phases, and only its scripts live in `experiments/`:

| phase | scripts |
|---|---|
| build data | `build_d{1,2,3}.py`, `fetch_d3.py`, `data_overview.py` |
| infer | `run_inference.py` |
| analyse | `report_balance.py`, `report_consistency.py`, `report_context_size.py`, `report_gibbs_duhem.py`, `report_learning_curves.py`, `report_shot_placement.py`, `report_vle.py` |

What is here instead: earlier single-system work, the synthetic-prior and
continued-pretraining runs, the out-of-distribution study, per-dataset
descriptions, the cross-dataset summaries, and the figure assembly for a
manuscript. Several load a sibling by name; the helper looks in `experiments/`
first and then here, so either location resolves.
