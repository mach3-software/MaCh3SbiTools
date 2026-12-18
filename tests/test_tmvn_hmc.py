"""Exact-HMC truncated MVN sampler against rejection sampling."""

import numpy as np
import pytest
from scipy import stats

from mach3sbitools.simulator.priors.tmvn_hmc import sample_tmvn


def _rejection(mean, cov, lower, upper, n, seed):
    rng = np.random.default_rng(seed)
    out = []
    got = 0
    while got < n:
        x = rng.multivariate_normal(mean, cov, size=200_000)
        x = x[np.all((x >= lower) & (x <= upper), axis=1)]
        out.append(x)
        got += len(x)
    return np.concatenate(out)[:n]


def _cases():
    rng = np.random.default_rng(0)
    # 1. Mean on a bound (half-Gaussian), correlated with a free parameter
    yield (
        "half_gaussian",
        np.array([0.0, 0.0, 1.0]),
        np.array([[1.0, 0.6, 0.0], [0.6, 1.0, 0.3], [0.0, 0.3, 0.5]]),
        np.array([0.0, -np.inf, -1.0]),
        np.array([1.0, np.inf, 3.0]),
    )
    # 2. Near-singular covariance (eigenvalue ~1e-6 of the correlation) with
    #    bounds 1-1.5 sd from the mean: the case the sequential sampler gets
    #    badly wrong
    d = 6
    a = rng.standard_normal((d, d - 1))
    cov = a @ a.T + 1e-6 * np.eye(d)
    sd = np.sqrt(np.diag(cov))
    yield (
        "near_singular",
        np.zeros(d),
        cov,
        np.array([-1.1, -1.5, -np.inf, -np.inf, -2.0, -np.inf]) * sd,
        np.array([np.inf, np.inf, 1.2, np.inf, np.inf, np.inf]) * sd,
    )


@pytest.mark.parametrize("case", list(_cases()), ids=lambda c: c[0])
def test_matches_rejection_sampling(case):
    _, mean, cov, lower, upper = case
    n = 40_000
    ref = _rejection(mean, cov, lower, upper, n, seed=1)
    x, diag = sample_tmvn(
        mean, cov, lower, upper, n, n_chains=2000, seed=2, return_diagnostics=True
    )
    assert np.all(x >= lower) and np.all(x <= upper)
    assert np.all(np.abs(diag["lag1_autocorr"]) < 0.5)
    sd = np.sqrt(np.diag(cov))
    # Means and covariances agree to sampling noise (both ~independent draws;
    # allow some autocorrelation in the HMC ones)
    np.testing.assert_allclose(x.mean(0), ref.mean(0), atol=0.04 * sd.max())
    np.testing.assert_allclose(
        np.cov(x.T), np.cov(ref.T), atol=0.05 * np.outer(sd, sd).max()
    )
    # Every marginal, and the thinnest whitened direction of the full
    # covariance, have the same distribution
    _w, v = np.linalg.eigh(cov)
    proj = [x @ v[:, 0], ref @ v[:, 0]]
    for k in range(len(mean)):
        assert stats.ks_2samp(x[:, k], ref[:, k]).pvalue > 1e-3
    assert stats.ks_2samp(*proj).pvalue > 1e-3
    np.testing.assert_allclose(proj[0].std(), proj[1].std(), rtol=0.05)


def test_unconstrained_is_independent_standard_normal():
    x, diag = sample_tmvn(
        np.zeros(5),
        np.eye(5),
        np.full(5, -np.inf),
        np.full(5, np.inf),
        20_000,
        n_chains=1000,
        seed=3,
        return_diagnostics=True,
    )
    assert np.all(np.abs(diag["lag1_autocorr"]) < 0.05)
    np.testing.assert_allclose(x.std(0), 1.0, atol=0.03)


def test_start_outside_box_is_rejected():
    with pytest.raises(ValueError):
        sample_tmvn(
            np.zeros(2),
            np.eye(2),
            np.zeros(2),
            np.ones(2),
            10,
            start=np.array([-1, 0.5]),
        )


def test_extra_walls_match_rejection_sampling():
    # A correlated Gaussian in a box, further cut by a slab |x0 + x1| <= 0.8
    # and a wall x2 - x0 <= 1, started away from the mean
    mean = np.array([0.0, 0.3, -0.2])
    cov = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, -0.3], [0.2, -0.3, 0.8]])
    lower, upper = np.array([-1.5, -np.inf, -2.0]), np.array([np.inf, 1.0, np.inf])
    a = np.array([[1.0, 1.0, 0.0], [-1.0, -1.0, 0.0], [-1.0, 0.0, 1.0]])
    c = np.array([0.8, 0.8, 1.0])
    rng = np.random.default_rng(4)
    ref = []
    while sum(len(r) for r in ref) < 40_000:
        x = rng.multivariate_normal(mean, cov, size=200_000)
        ok = np.all((x >= lower) & (x <= upper), 1) & np.all(x @ a.T <= c, 1)
        ref.append(x[ok])
    ref = np.concatenate(ref)[:40_000]
    x = sample_tmvn(
        mean,
        cov,
        lower,
        upper,
        40_000,
        n_chains=2000,
        seed=5,
        start=np.array([0.1, 0.0, 0.0]),
        extra_walls=(a, c),
    )
    assert np.all(x @ a.T <= c + 1e-9)
    for k in range(3):
        assert stats.ks_2samp(x[:, k], ref[:, k]).pvalue > 1e-3
    np.testing.assert_allclose(np.cov(x.T), np.cov(ref.T), atol=0.03)


def test_start_outside_extra_walls_is_rejected():
    with pytest.raises(ValueError):
        sample_tmvn(
            np.zeros(2),
            np.eye(2),
            np.full(2, -5.0),
            np.full(2, 5.0),
            10,
            start=np.array([1.0, 0.0]),
            extra_walls=(np.array([[1.0, 0.0]]), np.array([0.5])),
        )
