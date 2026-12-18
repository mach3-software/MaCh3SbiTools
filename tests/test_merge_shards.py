"""
Tests for mach3sbitools.apps.merge_shards beyond the plain merge the other
fixtures already use: windowed shuffling, the error checks, and trimming.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from mach3sbitools.apps.merge_shards import (
    METADATA_FILENAME,
    _StreamWriter,
    _truncate_npy,
    merge_shards_module,
)
from mach3sbitools.utils import to_feather

THETA_DIM = 30
X_DIM = 12


@pytest.fixture(scope="module")
def shards(tmp_path_factory) -> Path:
    """Five shards; row r has theta[:, 0] = x[:, 0] = r, so pairs are traceable."""
    d: Path = tmp_path_factory.mktemp("merge_shards")
    for i in range(5):
        rows = np.arange(i * 30, (i + 1) * 30, dtype=np.float64)
        theta = np.repeat(rows[:, None], THETA_DIM, axis=1)
        x = np.repeat(rows[:, None], X_DIM, axis=1)
        to_feather(d / f"shard{i}.feather", theta, x)
    return d


def test_shuffled_merge_keeps_every_pair(shards, tmp_path):
    merge_shards_module(
        shards, tmp_path / "out", shuffle=True, shuffle_buffer_rows=40, seed=3
    )
    theta = np.load(tmp_path / "out" / "theta.npy")
    x = np.load(tmp_path / "out" / "x.npy")

    assert sorted(theta[:, 0]) == list(range(150))
    np.testing.assert_array_equal(theta[:, 0], x[:, 0])
    assert not np.array_equal(theta[:, 0], np.arange(150))

    meta = json.loads((tmp_path / "out" / METADATA_FILENAME).read_text())
    assert meta["shuffled"] is True
    assert meta["shuffle_seed"] == 3
    assert meta["shuffle_buffer_rows"] == 40
    assert meta["n_rows"] == 150
    assert meta["n_shards"] == 5


def test_shuffle_is_reproducible(shards, tmp_path):
    for name in ("a", "b"):
        merge_shards_module(
            shards, tmp_path / name, shuffle=True, shuffle_buffer_rows=50, seed=7
        )
    np.testing.assert_array_equal(
        np.load(tmp_path / "a" / "theta.npy"), np.load(tmp_path / "b" / "theta.npy")
    )


def test_existing_output_is_refused(shards, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "x.npy").touch()
    with pytest.raises(FileExistsError):
        merge_shards_module(shards, out)


def test_empty_directory_is_refused(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="feather"):
        merge_shards_module(tmp_path / "empty", tmp_path / "out")


def test_prior_of_the_wrong_width_is_refused(tmp_path):
    from unittest.mock import patch

    d = tmp_path / "shards"
    d.mkdir()
    to_feather(d / "s.feather", np.zeros((4, 5)), np.zeros((4, 2)))
    keep = np.ones(7, dtype=bool)
    with (
        patch(
            "mach3sbitools.apps.merge_shards._load_nuisance_filter",
            return_value=(keep, ["p"] * 7),
        ),
        pytest.raises(ValueError, match="Wrong prior"),
    ):
        merge_shards_module(d, tmp_path / "out", prior_path=Path("prior.pkl"))


def test_truncate_npy(tmp_path):
    path = tmp_path / "a.npy"
    data = np.arange(60, dtype=np.float32).reshape(20, 3)
    np.save(path, data)

    _truncate_npy(path, 20)  # already the right length: untouched
    np.testing.assert_array_equal(np.load(path), data)

    _truncate_npy(path, 13, chunk_rows=4)
    np.testing.assert_array_equal(np.load(path), data[:13])
    assert not path.with_suffix(".npy.tmp").exists()


def test_stream_writer_flushes_a_partial_window():
    theta_out = np.zeros((10, 1))
    x_out = np.zeros((10, 1))
    writer = _StreamWriter(
        theta_out, x_out, buffer_rows=100, rng=np.random.default_rng(0)
    )
    writer.flush()  # nothing buffered: no-op
    assert writer.offset == 0

    rows = np.arange(10, dtype=float)[:, None]
    writer.add(rows, rows)
    assert writer.offset == 0  # still buffered
    writer.flush()
    assert writer.offset == 10
    assert sorted(theta_out[:, 0]) == list(range(10))
    np.testing.assert_array_equal(theta_out, x_out)
