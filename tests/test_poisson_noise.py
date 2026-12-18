"""
Noise-free datasets: the folder stores mu (``mu.npy``) and every training batch
draws x ~ Poisson(mu) afresh; validation batches draw the same noise every epoch.
"""

from dataclasses import replace

import numpy as np
import torch

from mach3sbitools.data_processors import DetectorThrows
from mach3sbitools.inference.lightning_module import SBILightningModule
from mach3sbitools.utils import TrainingConfig


class _Recorder(torch.nn.Module):
    """A density estimator stand-in that records the x it is given."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.seen: list[torch.Tensor] = []

    def loss(self, theta, x):
        self.seen.append(x.clone())
        return (theta.sum(-1) * 0 + self.w).expand(len(theta))


def _module(poisson_noise: bool, throws: DetectorThrows | None = None):
    rec = _Recorder()
    m = SBILightningModule(
        rec, TrainingConfig(poisson_noise=poisson_noise), detector_throws=throws
    )
    m.log = lambda *a, **k: None  # no trainer attached
    return m, rec


def _batch(n=2000, mu=50.0):
    return torch.zeros(n, 2), torch.full((n, 3), mu)


def test_validation_noise_is_frozen_across_epochs():
    m, rec = _module(True)
    batch = _batch()
    m.validation_step(batch, 0)
    m.validation_step(batch, 0)
    m.validation_step(batch, 1)
    assert torch.equal(rec.seen[0], rec.seen[1])  # same batch, next epoch
    assert not torch.equal(rec.seen[0], rec.seen[2])  # another batch
    assert torch.equal(rec.seen[0], rec.seen[0].round())  # integer counts


def test_validation_noise_is_poisson():
    m, rec = _module(True)
    m.validation_step(_batch(200_000, 50.0), 0)
    x = rec.seen[0]
    assert abs(float(x.mean()) - 50.0) < 0.1
    assert abs(float(x.var()) - 50.0) < 1.0


def test_validation_frozen_with_throws_too():
    V = 0.04 * torch.eye(3)
    m, rec = _module(True, DetectorThrows(V))
    batch = _batch()
    m.validation_step(batch, 0)
    m.validation_step(batch, 0)
    assert torch.equal(rec.seen[0], rec.seen[1])
    # Poisson then throws: variance mu + mu^2 V
    m.validation_step(_batch(200_000, 50.0), 3)
    assert abs(float(rec.seen[-1].var()) - (50.0 + 2500 * 0.04)) < 3.0


def test_training_noise_is_fresh_each_step():
    m, _rec = _module(True)
    batch = _batch()
    m._throw(batch[1])
    m._throw(batch[1])
    a, b = (m._throw(batch[1]) for _ in range(2))
    assert not torch.equal(a, b)


def test_stored_x_is_unchanged_without_noise_or_throws():
    m, rec = _module(False)
    batch = _batch()
    m.validation_step(batch, 0)
    assert torch.equal(rec.seen[0], batch[1])


def test_handler_detects_mu_and_trains(
    prior_save, merged_data_dir, posterior_config, training_config, tmp_path
):
    from mach3sbitools.inference import InferenceHandler

    # A noise-free copy of the merged test set: the stored x as mu
    mu_dir = tmp_path / "mu_set"
    mu_dir.mkdir()
    (mu_dir / "theta.npy").symlink_to(merged_data_dir / "theta.npy")
    x = np.load(merged_data_dir / "x.npy")
    np.save(mu_dir / "mu.npy", np.abs(x).astype(np.float32))

    handler = InferenceHandler(prior_save)
    handler.set_dataset(mu_dir)
    assert handler.x_is_mu
    cfg = replace(training_config, save_path=tmp_path / "mu.ckpt", max_epochs=2)
    handler.create_posterior(posterior_config)
    handler.train_posterior(cfg, model_config=posterior_config)
    assert cfg.save_path.exists()

    plain = InferenceHandler(prior_save)
    plain.set_dataset(merged_data_dir)
    assert not plain.x_is_mu
