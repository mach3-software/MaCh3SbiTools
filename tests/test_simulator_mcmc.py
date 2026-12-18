"""
Tests for mach3sbitools.diagnostics.simulator_mcmc: the adaptive Metropolis
sampler that runs directly on the simulator likelihood.

The target is a small Gaussian with a known answer, so the tests check that
the chains sample it correctly, not only that the code runs.
"""

from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from mach3sbitools.diagnostics.simulator_mcmc import SimulatorMCMC
from mach3sbitools.simulator.priors.dataclasses import PriorData
from mach3sbitools.simulator.priors.prior import Prior

MU = np.array([0.5, -0.3])
SIGMA = np.array([0.4, 0.8])


class GaussianWrapper:
    """Simulator-wrapper stand-in whose log-likelihood is an independent Gaussian."""

    def __init__(self):
        self.simulated_with = None

    def get_data_bins(self):
        return [1.0, 2.0]

    def simulate(self, pars):
        self.simulated_with = list(pars)
        return [10.0, 20.0]

    def get_log_likelihood(self, pars):
        z = (np.asarray(pars) - MU) / SIGMA
        return float(-0.5 * np.sum(z**2))


def _prior(cyclical=None, flipped=None, lower=-5.0) -> Prior:
    n = len(MU)
    data = PriorData(
        parameter_names=np.array([f"p{i}" for i in range(n)]),
        nominals=torch.zeros(n),
        covariance_matrix=torch.eye(n) * 0.25,
        lower_bounds=torch.full((n,), lower),
        upper_bounds=torch.full((n,), 5.0),
    )
    return Prior(data, cyclical_parameters=cyclical, flipped_parameters=flipped)


def _mcmc(prior=None) -> SimulatorMCMC:
    sim = SimpleNamespace(prior=prior or _prior(), simulator_wrapper=GaussianWrapper())
    return SimulatorMCMC(sim)


def test_chains_recover_the_target(tmp_path):
    torch.manual_seed(0)
    out = tmp_path / "chain.parquet"
    mcmc = _mcmc()
    state = mcmc.run(
        n_steps=3000,
        n_chains=4,
        adapt_start=200,
        outfile=out,
        buffer_size=250,
        par_names=["a", "b"],
    )

    table = pq.read_table(out).to_pandas()
    assert list(table.columns) == ["step", "chain", "a", "b", "logl"]
    assert len(table) == 3000 * 4
    assert sorted(table["chain"].unique()) == [0, 1, 2, 3]

    kept = table[table["step"] > 500]
    np.testing.assert_allclose(kept[["a", "b"]].mean(), MU, atol=0.12)
    np.testing.assert_allclose(kept[["a", "b"]].std(), SIGMA, rtol=0.2)

    # logl is the negative log-likelihood of the stored point.
    row = table.iloc[-1]
    z = (np.array([row["a"], row["b"]]) - MU) / SIGMA
    assert row["logl"] == pytest.approx(0.5 * np.sum(z**2), rel=1e-6)

    rate = mcmc.acceptance_rate
    assert rate.shape == (4,)
    assert torch.all((rate > 0.1) & (rate < 0.9))
    assert state.total_steps == 3000
    assert state.adapt_counter == 3000 - 200 + 1


def test_adaptation_learns_the_target_covariance(tmp_path):
    torch.manual_seed(1)
    mcmc = _mcmc()
    state = mcmc.run(
        n_steps=4000, n_chains=2, adapt_start=1, outfile=tmp_path / "c.parquet"
    )
    # The adapted proposal is 2.38^2 / d times the target covariance.
    expected = (2.38**2 / 2) * np.diag(SIGMA**2)
    for c in range(2):
        np.testing.assert_allclose(
            np.diag(state.adaptive_matrix[c].numpy()), np.diag(expected), rtol=0.35
        )


def test_initial_values_and_default_names(tmp_path):
    torch.manual_seed(2)
    out = tmp_path / "c.parquet"
    start = torch.tensor([[0.5, -0.3]], dtype=torch.double)
    _mcmc().run(
        n_steps=5,
        n_chains=1,
        adapt_start=100,
        outfile=out,
        initial_values=start,
    )
    table = pq.read_table(out).to_pandas()
    assert list(table.columns) == ["step", "chain", "par_0", "par_1", "logl"]
    assert list(table["step"]) == [1, 2, 3, 4, 5]


def test_wrong_number_of_names_is_refused(tmp_path):
    with pytest.raises(ValueError, match="par_names"):
        _mcmc().run(
            n_steps=1,
            n_chains=1,
            adapt_start=1,
            outfile=tmp_path / "c.parquet",
            par_names=["only_one"],
        )


def test_acceptance_rate_needs_a_run():
    with pytest.raises(ValueError, match="run"):
        _ = _mcmc().acceptance_rate


def test_acceptance_rate_needs_steps(tmp_path):
    mcmc = _mcmc()
    mcmc.run(n_steps=0, n_chains=1, adapt_start=1, outfile=tmp_path / "c.parquet")
    with pytest.raises(ValueError, match="No steps"):
        _ = mcmc.acceptance_rate


def test_get_logl_is_the_negative_log_likelihood():
    pars = torch.tensor([[0.5, -0.3], [0.9, -0.3]], dtype=torch.double)
    logl = _mcmc().get_logl(pars)
    torch.testing.assert_close(
        logl, torch.tensor([0.0, 0.5], dtype=logl.dtype), atol=1e-12, rtol=0
    )


def test_create_asimov_data_uses_nominals_by_default():
    mcmc = _mcmc()
    mcmc.create_asimov_data(None)
    assert mcmc.simulator.simulator_wrapper.simulated_with == [0.0, 0.0]
    assert mcmc._data == [10.0, 20.0]

    mcmc.create_asimov_data([1.0, 2.0])
    assert mcmc.simulator.simulator_wrapper.simulated_with == [1.0, 2.0]


def test_cyclical_proposals_are_wrapped():
    torch.manual_seed(3)
    mcmc = _mcmc(_prior(cyclical=["p0"]))
    state = mcmc._init_state(64, torch.full((64, 2), 3.0, dtype=torch.double))
    state.adaptive_matrix = state.adaptive_matrix * 100
    prop = mcmc._propose_step(state)
    assert torch.all(prop[:, 0].abs() <= torch.pi)
    assert torch.any(prop[:, 1].abs() > torch.pi)


def test_flipped_proposals_take_both_signs():
    torch.manual_seed(4)
    mcmc = _mcmc(_prior(flipped=["p1"], lower=0.5))
    state = mcmc._init_state(200, torch.ones((200, 2), dtype=torch.double))
    state.adaptive_matrix = state.adaptive_matrix * 1e-6
    prop = mcmc._propose_step(state)
    assert torch.all(prop[:, 0] > 0)
    assert (prop[:, 1] < 0).any() and (prop[:, 1] > 0).any()
