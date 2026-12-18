from typing import Any, TypedDict

import torch
from lightning.pytorch.strategies import ModelParallelStrategy

from mach3sbitools.utils import PosteriorConfig, get_logger

logger = get_logger()


class ModelState(TypedDict):
    model_state: dict
    model_config: PosteriorConfig
    epoch: int
    theta_dim: int
    theta_compressor: dict | None
    x_dim: int
    x_compressor: dict | None


def select_accelerator_and_strategy(
    use_model_parallel: bool = False,
) -> tuple[str, str | ModelParallelStrategy]:
    """Generates the model strategy + accelerator"""
    if torch.cuda.is_available():
        return "gpu", ModelParallelStrategy() if use_model_parallel else "ddp"
    if torch.backends.mps.is_available():
        return "mps", "auto"
    return "cpu", "auto"


def select_model_kwargs(config: PosteriorConfig) -> dict:
    """
    The ``posterior_nn`` kwargs that *config*'s model actually uses.

    Settings the model does not take (dropout and ``num_blocks`` for zuko
    flows, for instance) are left out, with a warning: they used to be
    dropped at DEBUG level, so a config could ask for dropout and silently
    train without it.

    For zuko flows, ``hidden_features`` is always passed as a list, one entry
    per hidden layer of every conditioner: ``hidden_layers`` of them, or
    ``num_transforms`` when it is unset. sbi up to 0.27 expanded a plain
    integer to ``[hidden_features] * num_transforms``, so every existing
    checkpoint has that depth; sbi 0.28 turns it into two layers instead, so
    passing the integer would rebuild old checkpoints with the wrong shape.
    """

    model_factory: dict[str, set[str]] = {
        # Classic sbi flows — accept the full PosteriorConfig surface
        "maf": {
            "hidden_features",
            "num_transforms",
            "dropout_probability",
            "num_blocks",
            "num_bins",
        },
        "nsf": {
            "hidden_features",
            "num_transforms",
            "dropout_probability",
            "num_blocks",
            "num_bins",
        },
        "mdn": {
            "hidden_features",
            "num_transforms",
            "dropout_probability",
            "num_blocks",
            "num_bins",
        },
        # Zuko-backed flows — num_blocks is a MAF/MLP concept not accepted by zuko
        "zuko_maf": {"hidden_features", "num_transforms"},
        # num_transforms was missing here, so --transforms was ignored and
        # sbi's default of 5 used whatever was asked for
        "zuko_nsf": {"hidden_features", "num_transforms", "num_bins", "passes"},
        "zuko_bpf": {"hidden_features", "num_transforms", "num_bins"},
        "zuko_ncsf": {"hidden_features", "num_transforms", "num_bins"},
        "zuko_nice": {"hidden_features", "num_transforms"},
        "zuko_gf": {"hidden_features", "num_transforms"},
        "zuko_unaf": {"hidden_features", "num_transforms"},
        "zuko_saf": {"hidden_features", "num_transforms"},
    }

    # Fallback: all kwargs. Unknown model names pass everything and let sbi raise.
    all_kwargs: dict[str, Any] = {
        "hidden_features": config.hidden_features,
        "num_transforms": config.num_transforms,
        "dropout_probability": config.dropout_probability,
        "num_blocks": config.num_blocks,
        "num_bins": config.num_bins,
        "passes": 4,
    }

    model_name = config.model.lower()
    accepted = model_factory.get(model_name, set(all_kwargs.keys()))
    filtered = {k: v for k, v in all_kwargs.items() if k in accepted}

    # `passes` is not a PosteriorConfig field, so leaving it out is no news
    dropped = sorted(set(all_kwargs) - set(filtered) - {"passes"})
    # getattr: configs unpickled from old checkpoints predate the field
    hidden_layers = getattr(config, "hidden_layers", None)
    is_zuko = model_name.startswith("zuko_")

    if hidden_layers is not None:
        if hidden_layers < 1:
            raise ValueError(f"hidden_layers must be at least 1, got {hidden_layers}")
        if not is_zuko:
            dropped.append("hidden_layers")
    if is_zuko:
        # Explicit depth, whatever sbi does with an integer (see the docstring)
        depth = config.num_transforms if hidden_layers is None else hidden_layers
        filtered["hidden_features"] = [config.hidden_features] * depth

    if dropped:
        logger.warning(
            "Model '%s' ignores %s",
            config.model,
            ", ".join(f"{k}={getattr(config, k)}" for k in dropped),
        )
    if is_zuko and hidden_layers is None:
        logger.info(
            "Model '%s': each conditioner has num_transforms=%d hidden layers of "
            "%d units (the depth every older checkpoint has); set "
            "hidden_layers to choose the depth",
            config.model,
            config.num_transforms,
            config.hidden_features,
        )
    return filtered
