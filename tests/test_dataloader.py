"""
Tests for mach3sbitools.data_loaders.TrainingDataset.
"""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from mach3sbitools.apps.merge_shards import merge_shards_module
from mach3sbitools.data_loaders import TrainingDataset
from mach3sbitools.simulator import create_prior
from mach3sbitools.utils import to_feather

N_SHARDS = 3
ROWS_PER_SHARD = 50


@pytest.fixture(scope="module")
def indexed_shards(tmp_path_factory, test_consts) -> Path:
    """
    Feather shards where every value in a row equals its global row index,
    so it is easy to check which rows came back and in what order.
    """
    shard_dir: Path = tmp_path_factory.mktemp("indexed_shards")
    for i in range(N_SHARDS):
        rows = np.arange(i * ROWS_PER_SHARD, (i + 1) * ROWS_PER_SHARD, dtype=np.float64)
        theta = np.repeat(rows[:, None], test_consts.theta_dim, axis=1)
        x = np.repeat(rows[:, None], test_consts.x_dim, axis=1)
        to_feather(shard_dir / f"shard{i}.feather", theta, x)
    return shard_dir


@pytest.fixture(scope="module")
def indexed_merged(tmp_path_factory, indexed_shards) -> Path:
    out: Path = tmp_path_factory.mktemp("indexed_merged")
    merge_shards_module(indexed_shards, out)
    return out


@pytest.fixture(scope="module")
def dataset(indexed_merged, prior) -> TrainingDataset:
    return TrainingDataset(
        indexed_merged / "theta.npy", indexed_merged / "x.npy", prior
    )


@pytest.fixture(scope="module")
def nuis_prior(simulator_injector):
    # theta_1, theta_10..theta_19 are 11 params — 30 - 11 = 19
    return create_prior(simulator_injector, nuisance_pars=["theta_1*"])


class TestTrainingDataset:
    def test_length_counts_rows_across_shards(self, dataset):
        assert len(dataset) == N_SHARDS * ROWS_PER_SHARD

    def test_merged_conftest_data_length(self, merged_data_dir, prior, test_consts):
        ds = TrainingDataset(
            merged_data_dir / "theta.npy", merged_data_dir / "x.npy", prior
        )
        assert len(ds) == test_consts.n_files * test_consts.n_simulations

    def test_getitem_returns_single_row(self, dataset, test_consts):
        # A row in the first shard and one in a later shard
        for idx in (0, ROWS_PER_SHARD + 1):
            theta, x = dataset[idx]
            assert theta.dtype == x.dtype == torch.float32
            torch.testing.assert_close(
                theta, torch.full((test_consts.theta_dim,), float(idx))
            )
            torch.testing.assert_close(x, torch.full((test_consts.x_dim,), float(idx)))

    def test_slice_returns_batch(self, dataset, test_consts):
        theta, x = dataset[10:20]
        assert theta.shape == (10, test_consts.theta_dim)
        assert x.shape == (10, test_consts.x_dim)
        torch.testing.assert_close(x[:, 0], torch.arange(10, 20, dtype=torch.float32))

    def test_getitems_preserves_requested_order(self, dataset):
        # Unsorted, spans shards, and has gaps -- exercises the sort/coalesce
        # read path and the gather back into caller order.
        indices = [120, 3, 77, 4, 149, 0]
        theta, x = dataset.__getitems__(indices)
        expected = torch.tensor(indices, dtype=torch.float32)
        torch.testing.assert_close(theta[:, 0], expected)
        torch.testing.assert_close(x[:, 0], expected)

    def test_nuisance_filter_applied_on_read(
        self, indexed_merged, nuis_prior, test_consts
    ):
        ds = TrainingDataset(
            indexed_merged / "theta.npy", indexed_merged / "x.npy", nuis_prior
        )
        theta, _ = ds[0]
        assert len(theta) == test_consts.theta_dim - 11

    def test_prefiltered_merge_is_not_filtered_again(
        self, tmp_path, indexed_shards, nuis_prior, test_consts
    ):
        prior_path = tmp_path / "nuis_prior.pkl"
        nuis_prior.save(prior_path)
        merge_shards_module(indexed_shards, tmp_path / "merged", prior_path=prior_path)

        ds = TrainingDataset(
            tmp_path / "merged" / "theta.npy", tmp_path / "merged" / "x.npy", nuis_prior
        )
        theta, _ = ds[0]
        assert len(theta) == test_consts.theta_dim - 11

    def test_prefiltered_merge_rejects_different_prior(
        self, tmp_path, indexed_shards, nuis_prior, prior
    ):
        prior_path = tmp_path / "nuis_prior.pkl"
        nuis_prior.save(prior_path)
        merge_shards_module(indexed_shards, tmp_path / "merged", prior_path=prior_path)

        with pytest.raises(ValueError, match="different prior"):
            TrainingDataset(
                tmp_path / "merged" / "theta.npy", tmp_path / "merged" / "x.npy", prior
            )

    def test_mismatched_row_counts_raise(self, tmp_path, indexed_merged, prior):
        short_x = tmp_path / "x.npy"
        np.save(short_x, np.load(indexed_merged / "x.npy")[:-1])
        with pytest.raises(ValueError, match="do not match"):
            TrainingDataset(indexed_merged / "theta.npy", short_x, prior)

    @pytest.mark.parametrize(
        ("have_preadv", "have_pread"),
        [(True, True), (False, True), (False, False)],
        ids=["preadv", "pread", "seek_read"],
    )
    def test_read_paths_agree(
        self, monkeypatch, indexed_merged, prior, have_preadv, have_pread
    ):
        """Every platform read path returns the same rows (seek_read is Windows)."""
        if have_preadv and not hasattr(os, "preadv"):
            pytest.skip("os.preadv unavailable on this platform")
        if have_pread and not hasattr(os, "pread"):
            pytest.skip("os.pread unavailable on this platform")

        monkeypatch.setattr(TrainingDataset, "_HAVE_PREADV", have_preadv)
        monkeypatch.setattr(TrainingDataset, "_HAVE_PREAD", have_pread)
        ds = TrainingDataset(
            indexed_merged / "theta.npy", indexed_merged / "x.npy", prior
        )

        indices = [120, 3, 77, 4, 149, 0]
        theta, x = ds.__getitems__(indices)
        expected = torch.tensor(indices, dtype=torch.float32)
        torch.testing.assert_close(theta[:, 0], expected)
        torch.testing.assert_close(x[:, 0], expected)


# ---------------------------------------------------------------------------
# Buffer reuse and resume checks
# ---------------------------------------------------------------------------


def test_batch_does_not_alias_read_buffer(dataset):
    """
    An in-order batch is read straight into the reused buffer; the tensor
    handed back must survive the next read overwriting that buffer.
    """
    first_theta, first_x = dataset.__getitems__([0, 1, 2, 3])
    kept_theta, kept_x = first_theta.clone(), first_x.clone()
    dataset.__getitems__([10, 11, 12, 13])
    torch.testing.assert_close(first_theta, kept_theta)
    torch.testing.assert_close(first_x, kept_x)


def test_sparse_coalesced_read_returns_requested_rows(dataset):
    """Gaps small enough to coalesce, so rows are picked out of a wider read."""
    indices = [140, 2, 9, 5, 60, 61, 100]
    theta, x = dataset.__getitems__(indices)
    expected = torch.tensor(indices, dtype=torch.float32)
    torch.testing.assert_close(theta[:, 0], expected)
    torch.testing.assert_close(x[:, 0], expected)


def _handler_on(dataset):
    from mach3sbitools.inference import InferenceHandler

    handler = InferenceHandler.__new__(InferenceHandler)
    handler.dataset = dataset
    handler._theta_compressor = None
    handler._x_compressor = None
    return handler


def test_resume_check_accepts_matching_dataset(dataset, test_consts):
    loader = MagicMock(x_dim=test_consts.x_dim, theta_dim=test_consts.theta_dim)
    _handler_on(dataset)._check_dataset_matches(loader)


def test_resume_check_names_x_bin_mismatch(dataset, test_consts):
    loader = MagicMock(x_dim=test_consts.x_dim - 2, theta_dim=test_consts.theta_dim)
    with pytest.raises(ValueError, match="select_x_bins"):
        _handler_on(dataset)._check_dataset_matches(loader)


def test_resume_training_checks_the_dataset_before_fitting(dataset, test_consts):
    """resume_training refuses a mismatched dataset before any training starts."""
    handler = _handler_on(dataset)
    loader = MagicMock(x_dim=test_consts.x_dim - 2, theta_dim=test_consts.theta_dim)

    def fake_load(_loader):
        handler._density_estimator = MagicMock()

    handler._load_posterior = fake_load
    handler._fit = MagicMock()
    with (
        patch(
            "mach3sbitools.inference.inference_handler.ModelLoader",
            return_value=loader,
        ),
        pytest.raises(ValueError, match="select_x_bins"),
    ):
        handler.resume_training(Path("unused.ckpt"), MagicMock())
    handler._fit.assert_not_called()


# ---------------------------------------------------------------------------
# x-bin selection (--select_x_bins)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def column_coded_merged(tmp_path_factory, test_consts) -> Path:
    """Shards where x[row, col] = 100 * row + col, so a kept column is identifiable."""
    shard_dir: Path = tmp_path_factory.mktemp("column_coded_shards")
    rows = np.arange(ROWS_PER_SHARD, dtype=np.float64)
    theta = np.repeat(rows[:, None], test_consts.theta_dim, axis=1)
    x = 100 * rows[:, None] + np.arange(test_consts.x_dim, dtype=np.float64)
    to_feather(shard_dir / "shard0.feather", theta, x)
    out: Path = tmp_path_factory.mktemp("column_coded_merged")
    merge_shards_module(shard_dir, out)
    return out


def _selected(merged: Path, prior, x_bin_range) -> TrainingDataset:
    return TrainingDataset(merged / "theta.npy", merged / "x.npy", prior, x_bin_range)


def test_x_bin_range_keeps_the_selected_columns(column_coded_merged, prior):
    ds = _selected(column_coded_merged, prior, [(8, 12), (0, 3)])
    kept = [0, 1, 2, 8, 9, 10, 11]
    assert ds.x_column_mask is not None
    assert torch.nonzero(ds.x_column_mask).flatten().tolist() == kept
    expected = torch.tensor([[100.0 * r + c for c in kept] for r in (4, 7)])
    _, x = ds.__getitems__([4, 7])  # batch path
    torch.testing.assert_close(x, expected)
    _, x = ds[4:8:3]  # slice path
    torch.testing.assert_close(x, expected)
    _, x = ds[7]  # single-row path
    torch.testing.assert_close(x, expected[1])


def test_no_x_bin_range_keeps_every_column(column_coded_merged, prior, test_consts):
    ds = _selected(column_coded_merged, prior, None)
    assert ds.x_column_mask is None
    assert ds[0][1].shape[-1] == test_consts.x_dim


@pytest.mark.parametrize(
    "ranges",
    [
        [(3, 3)],  # empty
        [(5, 2)],  # reversed
        [(0, 6), (4, 8)],  # overlapping
        [(-1, 2)],  # before the first column
        [(10, 13)],  # past the last column (x has 12)
    ],
)
def test_bad_x_bin_range_is_refused(column_coded_merged, prior, ranges):
    with pytest.raises(ValueError):
        _selected(column_coded_merged, prior, ranges)


def test_resume_check_names_theta_mismatch(dataset, test_consts):
    loader = MagicMock(x_dim=test_consts.x_dim, theta_dim=test_consts.theta_dim + 1)
    with pytest.raises(ValueError, match="theta has"):
        _handler_on(dataset)._check_dataset_matches(loader)
