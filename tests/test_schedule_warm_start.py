"""
The cosine learning-rate schedule and warm starts from a checkpoint.
"""

import itertools
import math
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from mach3sbitools.inference.lightning_module import (
    SBILightningModule,
    cosine_lr_factor,
)
from mach3sbitools.utils import TrainingConfig


def test_cosine_factor_shape():
    f = cosine_lr_factor(cosine_epochs=110, warmup_epochs=10, min_lr_ratio=0.01)
    assert f(0) == pytest.approx(1 / 11)
    assert f(9) == pytest.approx(10 / 11)
    assert f(10) == pytest.approx(1.0)
    assert f(60) == pytest.approx(0.01 + 0.99 * 0.5)
    assert f(110) == pytest.approx(0.01)
    assert f(500) == pytest.approx(0.01)  # flat after the schedule, never rising again
    vals = [f(e) for e in range(10, 111)]
    assert all(a >= b for a, b in itertools.pairwise(vals))


def test_cosine_without_warmup_starts_at_full_rate():
    f = cosine_lr_factor(cosine_epochs=4)
    assert f(0) == 1.0
    assert f(2) == pytest.approx(0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi / 2)))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"cosine_epochs": None}, "cosine_epochs"),
        ({"cosine_epochs": 5, "warmup_epochs": 5}, "cosine_epochs"),
        ({"cosine_epochs": 5, "min_lr_ratio": 2.0}, "min_lr_ratio"),
    ],
)
def test_cosine_factor_rejects_bad_settings(kwargs, match):
    with pytest.raises(ValueError, match=match):
        cosine_lr_factor(**kwargs)


def _module(**cfg):
    net = torch.nn.Linear(2, 2)
    net.loss = lambda theta, x: theta.sum(-1)  # type: ignore[attr-defined]
    return SBILightningModule(net, TrainingConfig(learning_rate=1e-3, **cfg))


def test_configure_optimizers_cosine_steps_per_epoch():
    out = _module(
        lr_schedule="cosine", cosine_epochs=20, warmup_epochs=2
    ).configure_optimizers()
    sched = out["lr_scheduler"]
    assert sched["interval"] == "epoch"
    assert isinstance(sched["scheduler"], torch.optim.lr_scheduler.LambdaLR)
    opt = out["optimizer"]
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-3 / 3)
    for _ in range(2):
        opt.step()
        sched["scheduler"].step()
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)


def test_configure_optimizers_plateau_is_the_default():
    sched = _module().configure_optimizers()["lr_scheduler"]
    assert isinstance(sched["scheduler"], torch.optim.lr_scheduler.ReduceLROnPlateau)
    with pytest.raises(ValueError, match="lr_schedule"):
        _module(lr_schedule="step").configure_optimizers()


def test_warm_start_loads_weights_and_starts_fresh(
    prior_save, merged_data_dir, posterior_config, training_config, tmp_path
):
    from mach3sbitools.inference import InferenceHandler

    first = InferenceHandler(prior_save)
    first.set_dataset(merged_data_dir)
    first.create_posterior(posterior_config)
    cfg = replace(training_config, save_path=tmp_path / "first.ckpt", max_epochs=2)
    first.train_posterior(cfg, model_config=posterior_config)

    from mach3sbitools.inference.model_loader import ModelLoader

    saved = ModelLoader(cfg.save_path).state_dict
    captured = {}

    def fake_fit(self, density_estimator, config, model_config, ckpt_path):
        captured.update(
            state={k: v.clone() for k, v in density_estimator.state_dict().items()},
            ckpt_path=ckpt_path,
            training=density_estimator.training,
            model_config=model_config,
        )

    second = InferenceHandler(prior_save)
    second.set_dataset(merged_data_dir)
    with patch.object(InferenceHandler, "_fit", fake_fit):
        second.warm_start_training(
            cfg.save_path,
            replace(
                cfg,
                save_path=tmp_path / "second.ckpt",
                lr_schedule="cosine",
                cosine_epochs=5,
            ),
        )
    assert (
        captured["ckpt_path"] is None
    )  # a new run: no optimizer or epoch state carried over
    assert captured["training"]
    assert captured["model_config"].model == posterior_config.model
    for k, v in saved.items():
        torch.testing.assert_close(captured["state"][k].cpu(), v.cpu())

    # And for real: the warm-started run trains and saves
    second.warm_start_training(
        cfg.save_path,
        replace(
            cfg,
            save_path=tmp_path / "second.ckpt",
            max_epochs=2,
            lr_schedule="cosine",
            cosine_epochs=4,
        ),
    )
    assert (tmp_path / "second.ckpt").exists()


def test_resume_continues_the_cosine_schedule(
    prior_save, merged_data_dir, posterior_config, training_config, tmp_path
):
    """A run split over two jobs: the second picks up the epoch count and LR where the first stopped."""
    from mach3sbitools.inference import InferenceHandler

    cfg = replace(
        training_config,
        save_path=tmp_path / "run.ckpt",
        max_epochs=2,
        autosave_every=1,
        stop_after_epochs=100,
        lr_schedule="cosine",
        cosine_epochs=6,
        warmup_epochs=1,
    )
    first = InferenceHandler(prior_save)
    first.set_dataset(merged_data_dir)
    first.create_posterior(posterior_config)
    first.train_posterior(cfg, model_config=posterior_config)

    def sched(path):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        (s,) = ck["lr_schedulers"]
        return ck["epoch"], s["last_epoch"], s["_last_lr"][0]

    ep, last, lr = sched(cfg.save_path)
    f = cosine_lr_factor(6, 1, cfg.min_lr_ratio)
    assert last == 2
    assert lr == pytest.approx(cfg.learning_rate * f(2))

    resumed = InferenceHandler(prior_save)
    resumed.set_dataset(merged_data_dir)
    resumed.resume_training(cfg.save_path, replace(cfg, max_epochs=4))
    ep2, last2, lr2 = sched(cfg.save_path)
    assert ep2 > ep
    assert last2 == 4
    assert lr2 == pytest.approx(cfg.learning_rate * f(4))
