"""
Which PosteriorConfig settings reach posterior_nn, and what the network ends up as.
"""

from unittest.mock import MagicMock

import pytest
import torch
from sbi.neural_nets import posterior_nn

from mach3sbitools.inference import inference_utils
from mach3sbitools.inference.inference_utils import select_model_kwargs
from mach3sbitools.utils import PosteriorConfig


@pytest.fixture
def log(monkeypatch):
    # The package logger does not propagate, so caplog would see nothing
    mock = MagicMock()
    monkeypatch.setattr(inference_utils, "logger", mock)
    return mock


def _warnings(log) -> str:
    return " ".join(str(c.args[0] % c.args[1:]) for c in log.warning.call_args_list)


def _conditioner_linear_layers(net) -> list[int]:
    """Linear layers in each transform's conditioner network."""
    counts = []
    for name, module in net.named_modules():
        if name.endswith(".hyper"):
            counts.append(
                sum(1 for m in module.modules() if isinstance(m, torch.nn.Linear))
            )
    return counts


def test_zuko_maf_warns_about_ignored_settings(log):
    cfg = PosteriorConfig(
        model="zuko_maf", dropout_probability=0.2, num_blocks=3, num_bins=5
    )
    kwargs = select_model_kwargs(cfg)
    assert kwargs == {
        "hidden_features": [cfg.hidden_features] * cfg.num_transforms,
        "num_transforms": cfg.num_transforms,
    }
    warned = _warnings(log)
    assert "dropout_probability=0.2" in warned
    assert "num_blocks=3" in warned
    assert "num_bins=5" in warned
    assert "passes" not in warned


def test_classic_maf_keeps_dropout(log):
    kwargs = select_model_kwargs(PosteriorConfig(model="maf", dropout_probability=0.2))
    assert kwargs["dropout_probability"] == 0.2
    log.warning.assert_not_called()


def test_zuko_nsf_takes_num_transforms(log):
    kwargs = select_model_kwargs(PosteriorConfig(model="zuko_nsf", num_transforms=7))
    assert kwargs["num_transforms"] == 7


def test_hidden_layers_sets_zuko_depth(log):
    cfg = PosteriorConfig(
        model="zuko_maf", hidden_features=16, num_transforms=4, hidden_layers=2
    )
    kwargs = select_model_kwargs(cfg)
    assert kwargs["hidden_features"] == [16, 16]

    net = posterior_nn(model="zuko_maf", **kwargs)(
        torch.randn(50, 5), torch.randn(50, 3)
    )
    # 2 hidden layers -> 3 linear layers, in each of the 4 transforms
    assert _conditioner_linear_layers(net) == [3, 3, 3, 3]


def test_hidden_layers_unset_follows_num_transforms(log):
    """The depth every existing checkpoint has, whatever the sbi version.

    sbi up to 0.27 expanded an integer hidden size to num_transforms layers and
    0.28 makes it two, so the depth is passed explicitly.
    """
    cfg = PosteriorConfig(model="zuko_maf", hidden_features=16, num_transforms=4)
    kwargs = select_model_kwargs(cfg)
    assert kwargs["hidden_features"] == [16, 16, 16, 16]

    net = posterior_nn(model="zuko_maf", **kwargs)(
        torch.randn(50, 5), torch.randn(50, 3)
    )
    assert _conditioner_linear_layers(net) == [5, 5, 5, 5]
    log.info.assert_called_once()


def test_hidden_layers_ignored_by_classic_flow(log):
    kwargs = select_model_kwargs(PosteriorConfig(model="maf", hidden_layers=3))
    assert "hidden_layers" not in kwargs
    assert "hidden_layers=3" in _warnings(log)


def test_hidden_layers_must_be_positive(log):
    with pytest.raises(ValueError, match="hidden_layers"):
        select_model_kwargs(PosteriorConfig(model="zuko_maf", hidden_layers=0))


def test_config_from_old_checkpoint_has_no_hidden_layers(log):
    """Configs unpickled from old checkpoints lack the field in their __dict__."""
    cfg = PosteriorConfig(model="zuko_maf", hidden_features=16, num_transforms=4)
    del cfg.__dict__["hidden_layers"]
    assert select_model_kwargs(cfg)["hidden_features"] == [16, 16, 16, 16]
