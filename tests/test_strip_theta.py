"""
Tests for mach3sbitools.apps.strip_theta: narrowing a merged theta.npy to the
columns a prior's nuisance filter keeps.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from mach3sbitools.apps import strip_theta as st
from mach3sbitools.apps.main_cli import cli
from mach3sbitools.apps.merge_shards import METADATA_FILENAME, merge_shards_module
from mach3sbitools.simulator import create_prior
from mach3sbitools.utils import to_feather

N_SHARDS = 3
ROWS_PER_SHARD = 40


@pytest.fixture(scope="module")
def merged(tmp_path_factory, test_consts) -> Path:
    """Merged data whose theta[row, col] = 100 * row + col, so columns are traceable."""
    shard_dir: Path = tmp_path_factory.mktemp("strip_shards")
    for i in range(N_SHARDS):
        rows = np.arange(i * ROWS_PER_SHARD, (i + 1) * ROWS_PER_SHARD)
        theta = 100.0 * rows[:, None] + np.arange(test_consts.theta_dim)[None]
        x = np.repeat(rows[:, None].astype(np.float64), test_consts.x_dim, axis=1)
        to_feather(shard_dir / f"shard{i}.feather", theta, x)
    out: Path = tmp_path_factory.mktemp("strip_merged")
    merge_shards_module(shard_dir, out)
    return out


@pytest.fixture(scope="module")
def nuisance_prior_path(simulator_injector, tmp_path_factory) -> Path:
    prior = create_prior(simulator_injector, nuisance_pars=["theta_1*"])
    path: Path = tmp_path_factory.mktemp("strip_prior") / "prior.pkl"
    prior.save(path)
    return path


@pytest.fixture(scope="module")
def plain_prior_path(prior, tmp_path_factory) -> Path:
    path: Path = tmp_path_factory.mktemp("strip_plain_prior") / "prior.pkl"
    prior.save(path)
    return path


@pytest.fixture(scope="module")
def keep(simulator_injector) -> np.ndarray:
    prior = create_prior(simulator_injector, nuisance_pars=["theta_1*"])
    return prior.nuisance_filter.cpu().numpy().astype(bool)


def _copy(merged: Path, tmp_path: Path) -> Path:
    data = tmp_path / "data"
    shutil.copytree(merged, data)
    return data


def test_strip_to_output_dir(merged, nuisance_prior_path, keep, tmp_path):
    out = tmp_path / "out"
    # A chunk size that does not divide the row count exercises the last partial chunk.
    st.strip_theta_module(merged, nuisance_prior_path, output_dir=out, chunk_rows=7)

    source = np.load(merged / "theta.npy")
    stripped = np.load(out / "theta.npy")
    assert 0 < keep.sum() < len(keep)
    np.testing.assert_array_equal(stripped, source[:, keep])

    # x is linked, not copied, and the source is untouched.
    assert (out / "x.npy").is_symlink()
    np.testing.assert_array_equal(np.load(out / "x.npy"), np.load(merged / "x.npy"))
    assert np.load(merged / "theta.npy").shape[1] == len(keep)

    meta = json.loads((out / METADATA_FILENAME).read_text())
    assert meta["theta_filtered"] is True
    assert meta["theta_dim"] == int(keep.sum())
    assert meta["n_theta_params_full"] == len(keep)
    assert meta["n_rows"] == N_SHARDS * ROWS_PER_SHARD
    assert meta["stripped_from"] == str(merged / "theta.npy")


def test_strip_in_place(merged, nuisance_prior_path, keep, tmp_path):
    data = _copy(merged, tmp_path)
    source = np.load(data / "theta.npy")

    st.strip_theta_module(data, nuisance_prior_path, in_place=True, chunk_rows=16)

    np.testing.assert_array_equal(np.load(data / "theta.npy"), source[:, keep])
    assert not (data / "theta.npy.tmp").exists()
    assert json.loads((data / METADATA_FILENAME).read_text())["theta_filtered"]


def test_already_stripped_data_is_left_alone(merged, nuisance_prior_path, tmp_path):
    out = tmp_path / "out"
    st.strip_theta_module(merged, nuisance_prior_path, output_dir=out)
    before = (out / "theta.npy").read_bytes()

    st.strip_theta_module(out, nuisance_prior_path, in_place=True)
    assert (out / "theta.npy").read_bytes() == before


def test_prior_without_nuisance_parameters_strips_nothing(
    merged, plain_prior_path, tmp_path
):
    out = tmp_path / "out"
    st.strip_theta_module(merged, plain_prior_path, output_dir=out)
    assert not (out / "theta.npy").exists()


def test_corrupt_source_metadata_is_replaced(merged, nuisance_prior_path, tmp_path):
    data = _copy(merged, tmp_path)
    (data / METADATA_FILENAME).write_text("{not json")
    out = tmp_path / "out"
    st.strip_theta_module(data, nuisance_prior_path, output_dir=out)
    assert json.loads((out / METADATA_FILENAME).read_text())["theta_filtered"]


@pytest.mark.parametrize("missing", ["theta.npy", "x.npy"])
def test_missing_input_is_refused(merged, nuisance_prior_path, tmp_path, missing):
    data = _copy(merged, tmp_path)
    (data / missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing):
        st.strip_theta_module(data, nuisance_prior_path, output_dir=tmp_path / "out")


def test_output_dir_is_required_unless_in_place(merged, nuisance_prior_path):
    with pytest.raises(ValueError, match="output_dir"):
        st.strip_theta_module(merged, nuisance_prior_path)


def test_output_dir_must_differ_from_data_dir(merged, nuisance_prior_path):
    with pytest.raises(ValueError, match="in_place"):
        st.strip_theta_module(merged, nuisance_prior_path, output_dir=merged)


def test_existing_output_is_not_overwritten(merged, nuisance_prior_path, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "theta.npy").write_bytes(b"keep me")
    with pytest.raises(FileExistsError):
        st.strip_theta_module(merged, nuisance_prior_path, output_dir=out)
    assert (out / "theta.npy").read_bytes() == b"keep me"


def test_prior_of_the_wrong_width_is_refused(
    merged, nuisance_prior_path, tmp_path, test_consts
):
    data = tmp_path / "data"
    data.mkdir()
    np.save(data / "theta.npy", np.zeros((5, test_consts.theta_dim + 3), np.float32))
    np.save(data / "x.npy", np.zeros((5, test_consts.x_dim), np.float32))
    with pytest.raises(ValueError, match="Wrong prior"):
        st.strip_theta_module(data, nuisance_prior_path, output_dir=tmp_path / "out")


def test_verify_catches_a_bad_row(tmp_path):
    source = np.arange(40, dtype=np.float32).reshape(10, 4)
    keep = np.array([True, False, True, False])
    dest = tmp_path / "theta.npy"
    bad = source[:, keep].copy()
    bad[3, 0] += 1
    np.save(dest, bad)
    with pytest.raises(RuntimeError, match="row 3"):
        st._verify(source, dest, keep, np.random.default_rng(0))


def test_memory_snapshot_is_a_string():
    assert isinstance(st._memory_snapshot(), str)


def test_strip_without_page_cache_control(
    merged, nuisance_prior_path, keep, tmp_path, monkeypatch
):
    """The fallback path (no posix_fadvise, as on macOS) produces the same file."""
    monkeypatch.setattr(st, "_CAN_DROP_CACHE", not st._CAN_DROP_CACHE)
    out = tmp_path / "out"
    st.strip_theta_module(merged, nuisance_prior_path, output_dir=out, chunk_rows=9)
    np.testing.assert_array_equal(
        np.load(out / "theta.npy"), np.load(merged / "theta.npy")[:, keep]
    )


def test_cli_strip_theta(merged, nuisance_prior_path, keep, tmp_path):
    out = tmp_path / "out"
    result = CliRunner().invoke(
        cli,
        [
            "strip-theta",
            "--data_dir",
            str(merged),
            "--prior_path",
            str(nuisance_prior_path),
            "--output_dir",
            str(out),
            "--chunk_rows",
            "11",
        ],
    )
    assert result.exit_code == 0, result.output
    assert np.load(out / "theta.npy").shape[1] == int(keep.sum())
