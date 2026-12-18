"""Train application module."""

import warnings
from pathlib import Path

import click
import lightning
import torch

from mach3sbitools.inference import InferenceHandler
from mach3sbitools.utils import PosteriorConfig, TrainingConfig, get_logger

# Suppress the LeafSpec deprecation warnings stemming from lightning/torch interaction
# 1. Suppress the LeafSpec deprecation warnings stemming from torch/lightning pytree
warnings.filterwarnings("ignore", category=UserWarning, module=".*_pytree.*")
warnings.filterwarnings("ignore", message=".*LeafSpec.*")
warnings.filterwarnings("ignore", message=".*It is recommended to use.*")


def train_module(
    save_file: Path,
    prior_path: Path,
    dataset: Path,
    model: str,
    hidden: int,
    hidden_layers: int | None,
    theta_transform: str,
    logit_edge_mass: float,
    x_transform: str,
    linear_residual: bool,
    dropout: float,
    num_blocks: int,
    transforms: int,
    num_bins: int,
    batch_size: int,
    max_epochs: int,
    ema_alpha: float,
    learning_rate: float,
    stop_after_epochs: int,
    validation_fraction: float,
    num_workers: int,
    prefetch_factor: int,
    shuffle_block_size: int,
    val_batch_multiplier: int,
    autosave_every: int,
    resume_checkpoint: Path | None,
    use_amp: bool,
    print_interval: int,
    tensorboard_dir: Path | None,
    scheduler_patience: int,
    show_progress: bool,
    compile_model: bool,
    prune_model: float | None,
    compress_x: bool,
    compress_theta: bool,
    compress_x_components: int | None,
    compress_theta_components: int | None,
    x_bin_range: list[tuple[int, int]] | None,
    x_frac_cov: Path | None = None,
    lr_schedule: str = "plateau",
    cosine_epochs: int | None = None,
    warmup_epochs: int = 0,
    min_lr_ratio: float = 0.01,
    init_from: Path | None = None,
    seed: int | None = None,
) -> None:
    """Train a Neural Posterior Estimation (NPE) density estimator.

    Loads simulations from ``--dataset``, builds an NPE model with the
    specified architecture, and trains it with a custom loop featuring
    linear warm-up, ReduceLROnPlateau scheduling, EMA-based early stopping,
    and periodic checkpointing.

    When ``--resume_checkpoint`` is supplied the architecture is read directly
    from that checkpoint — no ``--model`` / ``--hidden`` / etc. flags are
    needed and any that are passed are silently ignored.

    Example::

        mach3sbi train \\
            -r prior.pkl -d sims/ -s models/run.pt \\
            --model maf --hidden 128 --transforms 8 \\
            --max_epochs 50000 --stop_after_epochs 200

    Resume::

        mach3sbi train \\
            -r prior.pkl -d sims/ -s models/run.pt \\
            --resume_checkpoint models/last.ckpt \\
            --max_epochs 50000 --stop_after_epochs 200
    """
    logger = get_logger()

    # Checked before any expensive setup so a usage error surfaces immediately
    # rather than after the prior and dataset have been opened. Skipped when
    # resuming, where the architecture flags are read from the checkpoint and
    # any passed here are ignored.
    if resume_checkpoint and init_from:
        raise click.UsageError(
            "--resume_checkpoint continues a run; --init_from starts a new run "
            "from its weights. Pass one or the other."
        )
    if lr_schedule == "cosine" and (
        cosine_epochs is None or cosine_epochs <= warmup_epochs
    ):
        raise click.UsageError(
            "--lr_schedule cosine needs --cosine_epochs greater than --warmup_epochs"
        )
    if not resume_checkpoint:
        if compress_theta and compress_theta_components is None:
            raise click.UsageError(
                "--compress_theta requires --compress_theta_components N"
            )
        if compress_x and compress_x_components is None:
            raise click.UsageError("--compress_x requires --compress_x_components N")

    save_file = Path(save_file)
    save_file.parent.mkdir(parents=True, exist_ok=True)

    training_config = TrainingConfig(
        save_path=save_file,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_epochs=max_epochs,
        stop_after_epochs=stop_after_epochs,
        validation_fraction=validation_fraction,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        shuffle_block_size=shuffle_block_size,
        val_batch_multiplier=val_batch_multiplier,
        autosave_every=autosave_every,
        resume_checkpoint=Path(resume_checkpoint) if resume_checkpoint else None,
        use_amp=use_amp,
        print_interval=print_interval,
        show_progress=show_progress,
        tensorboard_dir=Path(tensorboard_dir) if tensorboard_dir else None,
        scheduler_patience=scheduler_patience,
        compile=compile_model,
        ema_alpha=ema_alpha,
        prune_model=prune_model,
        x_frac_cov=Path(x_frac_cov) if x_frac_cov else None,
        lr_schedule=lr_schedule,
        cosine_epochs=cosine_epochs,
        warmup_epochs=warmup_epochs,
        min_lr_ratio=min_lr_ratio,
    )

    if seed is not None:
        # Network initialisation, noise draws and data order all follow the seed
        lightning.seed_everything(seed, workers=True)
        training_config.shuffle_seed = seed

    # Dataset loading is always required — shared CPU tensor, single load.
    handler = InferenceHandler(Path(prior_path))
    handler.set_dataset(Path(dataset), x_bin_range)
    handler.set_detector_throws(training_config.x_frac_cov)
    # All ranks must wait for rank 0 to finish loading before proceeding.
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()

    if resume_checkpoint:
        # ── Resume path ────────────────────────────────────────────────────
        # Architecture is read from the checkpoint; user-supplied model flags
        # are intentionally not used here to avoid silent mismatches.
        logger.info(f"Resuming from checkpoint: [cyan]{resume_checkpoint}[/]")
        handler.resume_training(Path(resume_checkpoint), training_config)
    elif init_from:
        # Architecture and weights from the checkpoint; model flags are ignored
        logger.info(f"Warm start from: [cyan]{init_from}[/]")
        handler.warm_start_training(Path(init_from), training_config)
    else:
        # ── Fresh training path ────────────────────────────────────────────
        if compress_theta:
            handler.fit_theta_compressor("pca", n_components=compress_theta_components)

        if compress_x:
            handler.fit_x_compressor("pca", n_components=compress_x_components)

        posterior_config = PosteriorConfig(
            model=model,
            hidden_features=hidden,
            num_transforms=transforms,
            dropout_probability=dropout,
            num_blocks=num_blocks,
            num_bins=num_bins,
            hidden_layers=hidden_layers,
            theta_transform=theta_transform,
            logit_edge_mass=logit_edge_mass,
            x_transform=x_transform,
            linear_residual=linear_residual,
        )
        handler.create_posterior(posterior_config)
        handler.train_posterior(training_config, model_config=posterior_config)
