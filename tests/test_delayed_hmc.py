"""Delayed-acceptance samplers and suitability diagnostics on Gaussians, where the answers are known."""

import numpy as np
import pytest

from mach3sbitools.delayed_hmc import (
    DelayedNUTS,
    IndependenceDA,
    psis_khat,
    suitability,
)


def _gauss(mean, sd):
    mean, sd = np.asarray(mean, float), np.asarray(sd, float)

    def logp(t):
        return float(-0.5 * (((t - mean) / sd) ** 2).sum())

    def logp_grad(t):
        return logp(t), -(t - mean) / sd**2

    return logp, logp_grad


def test_suitability_perfect_surrogate():
    rng = np.random.default_rng(0)
    lq = rng.normal(size=20000)
    r = suitability(lq, lq)  # pi == q
    assert r.is_efficiency == pytest.approx(1.0)
    assert r.imh_acceptance == pytest.approx(1.0)
    assert r.sd_log_w == pytest.approx(0.0)


def test_suitability_lognormal_weights():
    # log w ~ N(0, s^2): IS efficiency exp(-s^2); IMH acceptance 2 Phi(-s / sqrt 2) under pi... check the order
    rng = np.random.default_rng(1)
    s = 0.5
    lw = rng.normal(0, s, 400_000)
    r = suitability(lw, np.zeros_like(lw))
    assert r.is_efficiency == pytest.approx(np.exp(-(s**2)), rel=0.03)
    assert 0.5 < r.imh_acceptance < 0.9
    assert r.khat < 0.5


def test_khat_heavy_tail():
    rng = np.random.default_rng(2)
    # Pareto weights with shape k = 1: log w = log of Pareto(alpha = 1) draws
    w = rng.pareto(1.0, 200_000) + 1
    assert psis_khat(np.log(w)) == pytest.approx(1.0, abs=0.15)
    w = rng.pareto(4.0, 200_000) + 1
    assert psis_khat(np.log(w)) == pytest.approx(0.25, abs=0.1)


def test_independence_da_recovers_pi():
    rng = np.random.default_rng(3)
    d = 3
    q_mean, q_sd = (
        np.zeros(d),
        np.full(d, 1.5),
    )  # wider than pi: the safe direction for an independence sampler
    log_pi, _ = _gauss([0.3, -0.2, 0.0], [1.0, 0.8, 1.2])
    draws = rng.normal(q_mean, q_sd, (40_001, d))
    log_q = -0.5 * (((draws - q_mean) / q_sd) ** 2).sum(1)
    res = IndependenceDA(draws, log_q, log_pi, seed=4).run(
        40_000, seconds_flow_per_draw=0.0
    )
    s = res.samples[2000:]
    assert np.allclose(s.mean(0), [0.3, -0.2, 0.0], atol=0.05)
    assert np.allclose(s.std(0), [1.0, 0.8, 1.2], rtol=0.06)


def test_delayed_nuts_recovers_pi():
    d = 4
    _, log_q_grad = _gauss(np.zeros(d), np.ones(d))
    log_pi, _ = _gauss(
        [0.2, -0.1, 0.0, 0.1], [1.1, 0.9, 1.0, 1.0]
    )  # q is close but not equal to pi
    sampler = DelayedNUTS(
        log_q_grad, log_pi, inv_metric=np.ones(d), max_depth=6, seed=5
    )
    res = sampler.run(np.zeros(d), n_warmup=300, n_samples=6000)
    s = res.samples
    assert res.acceptance > 0.6
    assert np.allclose(s.mean(0), [0.2, -0.1, 0.0, 0.1], atol=0.08)
    assert np.allclose(s.std(0), [1.1, 0.9, 1.0, 1.0], rtol=0.08)
    assert res.extra["divergences"] == 0


def test_delayed_nuts_q_equals_pi_accepts_everything():
    d = 3
    log_q, log_q_grad = _gauss(np.zeros(d), np.ones(d))
    res = DelayedNUTS(log_q_grad, log_q, inv_metric=np.ones(d), seed=6).run(
        np.zeros(d), 100, 500
    )
    assert res.acceptance == pytest.approx(
        1.0, abs=0.02
    )  # only exact repeats (prop == current) are "rejected"
