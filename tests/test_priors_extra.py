"""
Tests for the flipped-uniform prior, the compressed-prior wrapper, and the
page-cache helpers.
"""

import math

import numpy as np
import pytest
import torch

from mach3sbitools.data_processors import compressor_factory
from mach3sbitools.simulator.priors.compressed_prior import CompressedPriorWrapper
from mach3sbitools.simulator.priors.dataclasses import PriorData
from mach3sbitools.simulator.priors.flipped_uniform_distribution import (
    FlippedUniformDistribution,
)
from mach3sbitools.simulator.priors.prior import Prior
from mach3sbitools.utils import page_cache

# ─────────────────────────────────────────────────────────────────────────────
# FlippedUniformDistribution
# ─────────────────────────────────────────────────────────────────────────────

LOWER, UPPER = 0.5, 2.0


@pytest.fixture
def flipped():
    return FlippedUniformDistribution(torch.zeros(3), LOWER, UPPER)


@pytest.mark.parametrize("lower,upper", [(0.0, 1.0), (-1.0, 1.0), (2.0, 1.0)])
def test_flipped_rejects_bad_bounds(lower, upper):
    with pytest.raises(ValueError, match="0 < lower < upper"):
        FlippedUniformDistribution(torch.zeros(2), lower, upper)


def test_flipped_log_prob(flipped):
    inside = math.log(0.5 / (UPPER - LOWER))
    value = torch.tensor([1.0, -1.5, 0.2, -0.2, 2.5, -2.0])
    lp = flipped.log_prob(value)
    expected = torch.tensor([inside, inside, -math.inf, -math.inf, -math.inf, inside])
    torch.testing.assert_close(lp, expected.double())


def test_flipped_samples_fill_both_regions(flipped):
    torch.manual_seed(0)
    s = flipped.sample((20000,))
    assert s.shape == (20000, 3)
    assert torch.all((s.abs() >= LOWER) & (s.abs() <= UPPER))
    assert abs((s > 0).double().mean().item() - 0.5) < 0.02
    # Sample moments agree with the analytic ones.
    torch.testing.assert_close(s.mean(0), flipped.mean, atol=0.05, rtol=0)
    torch.testing.assert_close(s.var(0), flipped.variance, rtol=0.03, atol=0)


def test_flipped_sample_shapes(flipped):
    assert flipped.sample().shape == (3,)
    assert flipped.rsample((4, 5)).shape == (4, 5, 3)


def test_flipped_to_moves_every_tensor(flipped):
    moved = flipped.to("cpu")
    assert moved is flipped
    assert moved.device == torch.device("cpu")
    assert moved.log_prob(torch.tensor([1.0])).device.type == "cpu"


def _prior_with_flipped() -> Prior:
    n = 3
    data = PriorData(
        parameter_names=np.array(["a", "flip", "c"]),
        nominals=torch.tensor([0.0, 1.0, 0.0]),
        covariance_matrix=torch.eye(n),
        lower_bounds=torch.tensor([-5.0, LOWER, -5.0]),
        upper_bounds=torch.tensor([5.0, UPPER, 5.0]),
    )
    return Prior(data, flipped_parameters=["flip"])


def test_prior_with_a_flipped_parameter():
    torch.manual_seed(1)
    prior = _prior_with_flipped()
    s = prior.sample((5000,))
    assert torch.all((s[:, 1].abs() >= LOWER) & (s[:, 1].abs() <= UPPER))
    assert (s[:, 1] < 0).any() and (s[:, 1] > 0).any()
    assert torch.all(prior.check_bounds(s))
    assert torch.isfinite(prior.log_prob(s)).all()

    # The gap between -lower and +lower is outside the support.
    gap = torch.tensor([[0.0, 0.1, 0.0], [0.0, -0.4, 0.0]], dtype=torch.double)
    assert not prior.check_bounds(gap).any()


def test_flipped_parameter_needs_positive_bounds():
    data = PriorData(
        parameter_names=np.array(["flip"]),
        nominals=torch.tensor([0.0]),
        covariance_matrix=torch.eye(1),
        lower_bounds=torch.tensor([-1.0]),
        upper_bounds=torch.tensor([1.0]),
    )
    with pytest.raises(ValueError):
        Prior(data, flipped_parameters=["flip"])


# ─────────────────────────────────────────────────────────────────────────────
# CompressedPriorWrapper
# ─────────────────────────────────────────────────────────────────────────────


def _gaussian_prior(n: int = 4) -> Prior:
    data = PriorData(
        parameter_names=np.array([f"p{i}" for i in range(n)]),
        nominals=torch.zeros(n),
        covariance_matrix=torch.eye(n),
        lower_bounds=torch.full((n,), -5.0),
        upper_bounds=torch.full((n,), 5.0),
    )
    return Prior(data)


@pytest.fixture
def wrapped():
    """A prior wrapped by a PCA that keeps every component, so it is invertible."""
    torch.manual_seed(2)
    prior = _gaussian_prior()
    pca = compressor_factory("pca", n_components=4)
    pca.fit(prior.sample((2000,)).float())
    return prior, pca, CompressedPriorWrapper(prior, pca)


def test_compressed_prior_shapes(wrapped):
    _, _, w = wrapped
    assert w.event_shape == (4,)
    assert w.sample((7,)).shape == (7, 4)
    assert w.mean.shape == (4,)


def test_compressed_log_prob_matches_the_original(wrapped):
    prior, pca, w = wrapped
    theta = prior.sample((10,))
    z = pca.transform(theta.float())
    torch.testing.assert_close(
        w.log_prob(z), prior.log_prob(theta), atol=1e-4, rtol=1e-4
    )


def test_compressed_support_checks_the_original_bounds(wrapped):
    _, pca, w = wrapped
    inside = pca.transform(torch.zeros(1, 4))
    outside = pca.transform(torch.full((1, 4), 9.0))
    assert w.support.check(torch.cat([inside, outside])).tolist() == [True, False]
    assert bool(w.support.check(inside[0]))
    assert list(w.prior_data.parameter_names) == list(
        w._prior.prior_data.parameter_names
    )


# ─────────────────────────────────────────────────────────────────────────────
# page_cache
# ─────────────────────────────────────────────────────────────────────────────


def test_page_cache_hints_run_on_a_real_file(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"x" * 8192)
    with open(path, "rb") as f:
        page_cache.advise_sequential(f.fileno())
        page_cache.drop_from_cache(f.fileno(), 0, 4096)


def test_page_cache_hints_swallow_errors(monkeypatch):
    calls = []

    def failing(*args):
        calls.append(args)
        raise OSError("not supported here")

    monkeypatch.setattr(page_cache.os, "posix_fadvise", failing, raising=False)
    monkeypatch.setattr(page_cache.os, "POSIX_FADV_SEQUENTIAL", 2, raising=False)
    monkeypatch.setattr(page_cache.os, "POSIX_FADV_DONTNEED", 4, raising=False)
    page_cache.advise_sequential(3)
    page_cache.drop_from_cache(3, 10, 20)
    assert calls == [(3, 0, 0, 2), (3, 10, 20, 4)]


def test_page_cache_hints_are_noops_without_fadvise(monkeypatch):
    monkeypatch.delattr(page_cache.os, "posix_fadvise", raising=False)
    page_cache.advise_sequential(3)
    page_cache.drop_from_cache(3, 0, 1)


@pytest.mark.parametrize(
    "contents,expected",
    [
        ({"/sys/fs/cgroup/memory.max": "max"}, None),
        ({"/sys/fs/cgroup/memory.max": "1073741824\n"}, 1 << 30),
        ({"/sys/fs/cgroup/memory.max": "junk"}, None),
        ({"/sys/fs/cgroup/memory/memory.limit_in_bytes": str(1 << 63)}, None),
        ({"/sys/fs/cgroup/memory/memory.limit_in_bytes": "2048"}, 2048),
        ({}, None),
    ],
)
def test_cgroup_memory_limit(monkeypatch, contents, expected):
    import builtins
    import io

    real_open = builtins.open

    def fake_open(path, *args, **kwargs):
        if str(path).startswith("/sys/fs/cgroup"):
            if str(path) in contents:
                return io.StringIO(contents[str(path)])
            raise OSError("absent")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    assert page_cache.cgroup_memory_limit() == expected
