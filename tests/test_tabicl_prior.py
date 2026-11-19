"""Tests for the TabICL prior-export format (S3.1).

`tabicl.prior._genload` is private by name and `tabicl.train.*` is documented
upstream as non-public and liable to change without notice. We nonetheless
depend on both, because `--prior_dir` is the only supported way to feed TabICL
a custom prior -- its built-in generators are a closed enum with no hook for a
generator object.

So the contract is pinned by round-tripping what we write back through
TabICL's **own** reader. If the format drifts under us, this fails loudly here
rather than silently producing a prior the trainer misreads.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from thermotfm.train.tabicl_prior import write_prior_batch, write_prior_batches

tabicl_genload = pytest.importorskip("tabicl.prior._genload")

#: Framing B's width: 20 descriptors x 2 components + T_K + x1.
N_FEATURES = 42


def _tables(rng, n_batches=2, batch_size=3, seq_len=64, width=N_FEATURES):
    for _ in range(n_batches):
        X = rng.normal(size=(batch_size, seq_len, width)).astype(np.float32)
        y = rng.normal(size=(batch_size, seq_len)).astype(np.float32)
        yield X, y


def test_roundtrips_through_tabicls_own_reader(tmp_path):
    """The only check that actually proves the format: read it back with theirs."""
    rng = np.random.default_rng(0)
    batches = list(_tables(rng, n_batches=2, batch_size=3, seq_len=64))
    write_prior_batches(batches, tmp_path, train_size=48)

    loader = tabicl_genload.LoadPriorDataset(data_dir=tmp_path, batch_size=3, device="cpu")
    X, y, d, seq_lens, train_sizes, batch_size = loader._load_batch_file()

    expected_X, expected_y = batches[0]
    assert tuple(X.shape) == expected_X.shape
    assert torch.allclose(X, torch.as_tensor(expected_X), atol=0, rtol=0)
    assert torch.allclose(y, torch.as_tensor(expected_y), atol=0, rtol=0)
    assert int(batch_size) == 3
    assert set(d.tolist()) == {N_FEATURES}
    assert set(seq_lens.tolist()) == {64}
    assert set(train_sizes.tolist()) == {48}


def test_the_second_batch_is_read_too(tmp_path):
    """Files are indexed by position; a gap or a bad name silently stalls."""
    rng = np.random.default_rng(1)
    batches = list(_tables(rng, n_batches=2, batch_size=2, seq_len=32))
    paths = write_prior_batches(batches, tmp_path, train_size=24)
    assert [p.name for p in paths] == ["batch_000000.pt", "batch_000001.pt"]

    loader = tabicl_genload.LoadPriorDataset(data_dir=tmp_path, batch_size=2, device="cpu")
    loader._load_batch_file()
    X, y, *_ = loader._load_batch_file()
    assert torch.allclose(X, torch.as_tensor(batches[1][0]))


def test_targets_stay_float_which_is_what_selects_regression(tmp_path):
    """The trainer casts y to long only on the classification branch.

    A float y is therefore not cosmetic -- it is what keeps the pinball
    objective, which is the whole reason this checkpoint is usable for
    continuous ln gamma without head surgery.
    """
    rng = np.random.default_rng(2)
    X, y = next(iter(_tables(rng, n_batches=1, batch_size=2, seq_len=16)))
    path = write_prior_batch(tmp_path / "batch_000000.pt", X, y, train_size=12)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["y"].dtype == torch.float32
    assert saved["X"].dtype == torch.float32
    assert not torch.equal(saved["y"], saved["y"].long().float()), "y looks integral"


def test_feature_order_is_preserved_column_for_column(tmp_path):
    """A TFM attends over columns, so a reordering would scramble the context.

    `CrossSystemFeaturizer` fixes the order by sorted DESCRIPTOR_NAMES; a prior
    written today and a context built in S3.4 must agree, so the exporter must
    not permute anything.
    """
    from thermotfm.tasks.featurize import CrossSystemFeaturizer

    assert CrossSystemFeaturizer().n_features == N_FEATURES
    # A column-indexed pattern: every cell equals its own column index.
    X = np.tile(np.arange(N_FEATURES, dtype=np.float32), (1, 8, 1))
    y = np.zeros((1, 8), dtype=np.float32)
    write_prior_batch(tmp_path / "batch_000000.pt", X, y, train_size=4)

    loader = tabicl_genload.LoadPriorDataset(data_dir=tmp_path, batch_size=1, device="cpu")
    back, *_ = loader._load_batch_file()
    assert torch.allclose(back[0, 0], torch.arange(N_FEATURES, dtype=torch.float32))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"train_size": 0}, "train_size"),
        ({"train_size": 64}, "train_size"),
        ({"train_size": 8, "n_features": 0}, "n_features"),
        ({"train_size": 8, "n_features": 99}, "n_features"),
    ],
)
def test_bad_arguments_are_refused_at_write_time(tmp_path, kwargs, match):
    """A malformed prior must fail here, not three hours into a sweep."""
    X = np.zeros((2, 64, N_FEATURES), dtype=np.float32)
    y = np.zeros((2, 64), dtype=np.float32)
    with pytest.raises(ValueError, match=match):
        write_prior_batch(tmp_path / "batch_000000.pt", X, y, **kwargs)


def test_mismatched_shapes_are_refused(tmp_path):
    X = np.zeros((2, 64, N_FEATURES), dtype=np.float32)
    with pytest.raises(ValueError, match="y must be"):
        write_prior_batch(
            tmp_path / "batch_000000.pt", X, np.zeros((2, 63), dtype=np.float32), train_size=8
        )
    with pytest.raises(ValueError, match=r"X must be"):
        write_prior_batch(
            tmp_path / "batch_000000.pt", np.zeros((2, 64)), np.zeros((2, 64)), train_size=8
        )
