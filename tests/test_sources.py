"""The raw sources are pinned, and a rebuild is compared as a table."""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from thermotfm.datasets import sources


def test_every_pinned_source_names_an_immutable_url() -> None:
    for source in (sources.THERMOML, sources.BROUWER, sources.ILTHERMO_COMPOUNDS):
        assert len(source.sha256) == 64
        # A branch name moves; a release file or a commit hash does not.
        assert "/main/" not in source.url and "/master/" not in source.url


def test_verify_refuses_a_file_that_is_not_the_pinned_one(tmp_path) -> None:
    path = tmp_path / "Brouwer_2021.csv"
    path.write_text("not the file")
    wrong = dataclasses.replace(sources.BROUWER, path=path)
    with pytest.raises(sources.SourceMismatch):
        sources.verify(wrong)
    right = dataclasses.replace(wrong, sha256=sources.sha256_of(path))
    sources.verify(right)


def test_verify_says_how_to_fetch_a_missing_file(tmp_path) -> None:
    missing = dataclasses.replace(sources.BROUWER, path=tmp_path / "absent.csv")
    with pytest.raises(FileNotFoundError, match="fetch_d"):
        sources.verify(missing)


@pytest.mark.parametrize("split", ["d1_thermoml", "d2_brouwer", "d3_ilthermo"])
def test_a_tracked_split_equals_itself_and_not_an_altered_copy(split: str) -> None:
    table = pd.read_parquet(sources.SPLIT_DIR / f"{split}.parquet")
    assert sources.compare_to_committed(table, split) == []
    assert sources.compare_to_committed(table.iloc[:-1], split)
    altered = table.copy()
    column = "T_K"
    altered.loc[altered.index[0], column] += 1e-9
    assert sources.compare_to_committed(altered, split) == [f"column {column!r} differs"]


def test_the_d3_record_matches_the_split_manifest_scale() -> None:
    records = pd.read_csv(sources.RECORDS_PATH, dtype=str)
    assert records["setid"].is_unique
    assert records["sha256_16"].str.fullmatch(r"[0-9a-f]{16}").all()
    assert len(records) > 10_000
