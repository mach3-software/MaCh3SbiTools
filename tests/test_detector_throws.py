"""
Detector-systematics throws: the throw itself, the simulator option and the
per-batch training augmentation.
"""

from dataclasses import replace

import numpy as np
import pytest
import torch

from mach3sbitools.data_processors import DetectorThrows, load_frac_cov
from mach3sbitools.inference.lightning_module import SBILightningModule
from mach3sbitools.simulator.simulator import Simulator


def _frac_cov(n: int, sd: float = 0.05, rho: float = 0.6) -> np.ndarray:
    """Exponentially correlated fractional covariance with sd ``sd``."""
    i = np.arange(n)
    return sd**2 * rho ** np.abs(i[:, None] - i[None, :])


def test_scale_factors_have_the_requested_covariance():
    V = _frac_cov(6)
    f = DetectorThrows(torch.as_tensor(V)).scale_factors(
        400_000, torch.Generator().manual_seed(0)
    )
    torch.testing.assert_close(f.mean(0), torch.ones(6), atol=1e-3, rtol=0)
    torch.testing.assert_close(
        torch.cov(f.T.double()), torch.as_tensor(V), atol=2e-5, rtol=0
    )


def test_throws_on_poisson_data_add_the_detector_variance():
    """x ~ Poisson(mu), thrown: variance mu + mu^2 V (+ mu V, negligible)."""
    n, mu = 4, 2000.0
    V = _frac_cov(n, sd=0.08)
    g = torch.Generator().manual_seed(1)
    x = torch.poisson(torch.full((300_000, n), mu), generator=g)
    xt = DetectorThrows(torch.as_tensor(V))(x, g)
    expected = mu**2 * V + np.diag(np.full(n, mu)) * (1 + np.diag(V))
    cov = torch.cov(xt.T.double()).numpy()
    np.testing.assert_allclose(cov, expected, rtol=0.03, atol=0.03 * mu)
    assert abs(float(xt.mean()) / mu - 1) < 2e-3


def test_column_mask_cuts_the_covariance():
    V = _frac_cov(8)
    mask = torch.tensor([True, False, True, True, False, False, True, False])
    t = DetectorThrows(torch.as_tensor(V), mask)
    assert t.n_bins == 4
    torch.testing.assert_close(
        (t.tril.double() @ t.tril.double().T),
        torch.as_tensor(V[np.ix_(mask, mask)]),
        atol=1e-7,
        rtol=0,
    )


def test_throws_never_make_counts_negative():
    t = DetectorThrows(torch.eye(3) * 4.0)  # sd 2: 1 + delta is often negative
    out = t(torch.full((10_000, 3), 10.0), torch.Generator().manual_seed(2))
    assert bool((out >= 0).all())
    assert bool((out == 0).any())


def test_semidefinite_covariance_with_empty_bins():
    V = _frac_cov(5)
    V[2, :] = V[:, 2] = 0  # an empty bin: no variance at all
    t = DetectorThrows(torch.as_tensor(V))
    f = t.scale_factors(50_000, torch.Generator().manual_seed(3))
    assert float(f[:, 2].std()) < 1e-4
    assert torch.isfinite(f).all()


def test_wrong_width_is_refused():
    with pytest.raises(ValueError, match="bins"):
        DetectorThrows(torch.eye(3) * 0.01)(torch.ones(2, 4))


def test_load_frac_cov(tmp_path):
    V = _frac_cov(4)
    np.save(tmp_path / "v.npy", V)
    torch.save(torch.as_tensor(V), tmp_path / "v.pt")
    for f in ("v.npy", "v.pt"):
        np.testing.assert_allclose(load_frac_cov(tmp_path / f).numpy(), V)
    np.save(tmp_path / "bad.npy", np.ones((3, 4)))
    with pytest.raises(ValueError, match="shape"):
        load_frac_cov(tmp_path / "bad.npy")


def test_simulator_throws_before_the_poisson_draw(dummy_config, tmp_path, monkeypatch):
    n, mu = 12, 5000.0
    V = _frac_cov(n, sd=0.1)
    np.save(tmp_path / "v.npy", V)
    sim = Simulator(
        "dummy_simulator",
        "DummySimulator",
        dummy_config,
        detector_frac_cov=tmp_path / "v.npy",
    )
    monkeypatch.setattr(sim.simulator_wrapper, "simulate", lambda _: np.full(n, mu))
    torch.manual_seed(4)
    np.random.seed(4)
    _, x = sim.simulate(4000)
    var = x.var(0)
    np.testing.assert_allclose(var, mu + mu**2 * np.diag(V), rtol=0.1)

    plain = Simulator("dummy_simulator", "DummySimulator", dummy_config)
    monkeypatch.setattr(plain.simulator_wrapper, "simulate", lambda _: np.full(n, mu))
    _, x0 = plain.simulate(4000)
    np.testing.assert_allclose(x0.var(0), mu, rtol=0.1)


def test_simulator_refuses_a_covariance_of_the_wrong_size(dummy_config, tmp_path):
    np.save(tmp_path / "v.npy", _frac_cov(5))
    with pytest.raises(ValueError, match="bins"):
        Simulator(
            "dummy_simulator",
            "DummySimulator",
            dummy_config,
            detector_frac_cov=tmp_path / "v.npy",
        )


def test_module_throws_train_and_validation_batches():
    seen = []

    class Recorder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def loss(self, theta, x):
            seen.append(x.clone())
            return (theta.sum(-1) * 0 + self.w).expand(len(theta))

    from mach3sbitools.utils import TrainingConfig

    t = DetectorThrows(torch.as_tensor(_frac_cov(3, sd=0.2)))
    m = SBILightningModule(Recorder(), TrainingConfig(), detector_throws=t)
    m.log = lambda *a, **k: None  # no trainer attached
    batch = (torch.zeros(64, 2), torch.full((64, 3), 100.0))
    m.validation_step(batch, 0)
    assert not torch.equal(seen[-1], batch[1])
    assert len(m.state_dict()) == 1  # the factor is not saved into checkpoints


def test_handler_trains_with_throws_and_resumes(
    prior_save, merged_data_dir, posterior_config, training_config, tmp_path
):
    from mach3sbitools.inference import InferenceHandler

    handler = InferenceHandler(prior_save)
    handler.set_dataset(merged_data_dir)
    _, x = handler.dataset[:1]
    np.save(tmp_path / "v.npy", _frac_cov(x.shape[-1]))
    cfg = replace(
        training_config,
        save_path=tmp_path / "thrown.ckpt",
        max_epochs=2,
        x_frac_cov=tmp_path / "v.npy",
    )
    handler.set_detector_throws(cfg.x_frac_cov)
    handler.create_posterior(posterior_config)
    handler.train_posterior(cfg, model_config=posterior_config)
    assert cfg.save_path.exists()

    # Resume: the throws come from the config alone
    resumed = InferenceHandler(prior_save)
    resumed.set_dataset(merged_data_dir)
    resumed.resume_training(cfg.save_path, replace(cfg, max_epochs=3))
    assert resumed._detector_throws is not None


def test_handler_cuts_the_covariance_to_the_selected_bins(
    prior_save, merged_data_dir, tmp_path
):
    from mach3sbitools.inference import InferenceHandler

    handler = InferenceHandler(prior_save)
    handler.set_dataset(merged_data_dir, [(0, 3), (5, 7)])
    full = InferenceHandler(prior_save)
    full.set_dataset(merged_data_dir)
    _, x = full.dataset[:1]
    np.save(tmp_path / "v.npy", _frac_cov(x.shape[-1]))
    handler.set_detector_throws(tmp_path / "v.npy")
    assert handler._detector_throws is not None
    assert handler._detector_throws.n_bins == 5
