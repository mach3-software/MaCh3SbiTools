"""
Configuration dataclasses for model architecture and training.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainingConfig:
    """
    Configuration for the SBI training loop.

    :param save_path: Directory to write model checkpoints. ``None`` disables
        checkpointing.
    :param batch_size: Number of samples per training batch.
    :param learning_rate: Initial learning rate for the Adam optimiser.
    :param max_epochs: Hard upper limit on training epochs.
    :param stop_after_epochs: Stop if the validation loss has not improved
        for this many consecutive epochs.
    :param scheduler_patience: Epochs without improvement before
        :class:`~torch.optim.lr_scheduler.ReduceLROnPlateau` halves the LR.
    :param validation_fraction: Fraction of data held out for validation.
    :param num_workers: Number of DataLoader worker processes.
    :param prefetch_factor: Batches each worker stages ahead. Host RAM used
        is roughly ``num_workers x prefetch_factor x batch_size x row_bytes``,
        pinned, so raise this only once the batch size is modest.
    :param autosave_every: Every *N* epochs, keep the checkpoint if it is among
        the three with the lowest validation loss. ``save_path`` itself is
        rewritten after every epoch.
    :param resume_checkpoint: Path to a checkpoint to resume from.
    :param use_amp: Enable automatic mixed precision.
    :param print_interval: Log a training summary every *N* epochs.
    :param show_progress: Show the two-level fit/epoch progress bars.
        Works correctly in both CLI terminals and Jupyter notebooks.
        Set to ``False`` for non-interactive / CI environments.
    :param tensorboard_dir: Directory for TensorBoard event files.
        ``None`` disables TensorBoard logging.
    :param ema_alpha: EMA smoothing factor for validation loss used in early
        stopping. Smaller values are smoother.
    :param compile: Compile the model with ``torch.compile``.
    :param shuffle_block_size: Rows per contiguous block in
        :class:`~mach3sbitools.data_loaders.BlockShuffleSampler`. Blocks are
        shuffled, not rows, so each read stays one filesystem record wide.
        Size it to the storage: ~128 rows is one 128 KiB ZFS record at ~1 KiB
        per row. Larger reads faster but decorrelates less.
    :param shuffle_seed: Base seed for block shuffling. The epoch is added to
        it, so all ranks agree within an epoch and differ between epochs.
    :param val_batch_multiplier: Validation batch size relative to training.
        Validation runs under ``no_grad``, so a larger batch costs no extra
        memory.
    :param lr_schedule: ``"plateau"`` halves the learning rate when the EMA
        validation loss stalls for ``scheduler_patience`` epochs. ``"cosine"``
        ramps it up linearly over ``warmup_epochs``, then follows a cosine
        from ``learning_rate`` down to ``learning_rate * min_lr_ratio`` at
        epoch ``cosine_epochs``, and holds it there.
    :param cosine_epochs: Length of the cosine schedule (warmup included).
        Required for ``"cosine"``.
    :param warmup_epochs: Linear warmup at the start of the cosine schedule.
    :param min_lr_ratio: Final learning rate of the cosine schedule, as a
        fraction of ``learning_rate``.
    :param x_frac_cov: Fractional covariance over the x bins (``.npy`` or
        ``.pt``, covering the full x before any ``--select_x_bins`` cut).
        Every training and validation batch is thrown, ``x -> x (1 + delta)``
        with a fresh ``delta ~ N(0, V)``, so the network learns the posterior
        marginalised over these systematics. This adds detector systematics
        to simulations that were made without them; see
        :mod:`mach3sbitools.data_processors.detector_throws`.
    :param poisson_noise: The dataset stores noise-free predictions ``mu``
        (``mu.npy``, from ``simulate_fdnd.py --save mu``) rather than one
        Poisson draw each. Every training batch draws ``x ~ Poisson(mu)``
        afresh, before any detector throws; validation batches use a seeded
        draw that is the same every epoch. Set automatically from the
        dataset folder.
    """

    save_path: Path | None = None
    batch_size: int = 2048
    learning_rate: float = 5e-4
    max_epochs: int = 500
    stop_after_epochs: int = 100
    scheduler_patience: int = 20
    validation_fraction: float = 0.1
    num_workers: int = 1
    prefetch_factor: int = 4
    autosave_every: int = 10
    resume_checkpoint: Path | None = None
    use_amp: bool = False
    print_interval: int = 10
    show_progress: bool = False
    tensorboard_dir: Path | None = None
    ema_alpha: float = 0.05
    compile: bool = False
    prune_model: float | None = None
    shuffle_block_size: int = 128
    shuffle_seed: int = 42
    val_batch_multiplier: int = 4
    x_frac_cov: Path | None = None
    poisson_noise: bool = False
    lr_schedule: str = "plateau"
    cosine_epochs: int | None = None
    warmup_epochs: int = 0
    min_lr_ratio: float = 0.01


@dataclass
class PosteriorConfig:
    """
    Configuration for the NPE density estimator architecture.

    Not every field applies to every model: see
    :func:`~mach3sbitools.inference.inference_utils.select_model_kwargs`,
    which warns about the ones a model ignores.

    :param model: An sbi model name, e.g. ``"maf"``, ``"nsf"`` (classic sbi
        flows) or ``"zuko_maf"``, ``"zuko_nsf"`` (zuko-backed flows).
    :param hidden_features: Number of hidden units per layer.
    :param num_transforms: Number of flow transforms.
    :param dropout_probability: Dropout probability during training. Classic
        sbi flows only: zuko flows have no dropout.
    :param num_blocks: Number of residual blocks per transform. Classic sbi
        flows only.
    :param num_bins: Number of spline bins (spline flows only).
    :param hidden_layers: Hidden layers in each transform's conditioner
        network. Zuko flows only. ``None`` gives ``num_transforms`` layers, so
        the conditioner depth follows the number of transforms: what sbi up
        to 0.27 built from an integer ``hidden_features``, and so the depth
        of every older checkpoint, which is why it stays the default.
    :param theta_transform: ``"logit"`` maps theta from the prior's bounds to
        an unbounded space before the flow, so no probability falls outside
        the prior; ``"none"`` z-scores it as before. Zuko flows only.
    :param logit_edge_mass: With ``theta_transform="logit"``, also give the
        logit to bounded parameters whose prior puts over this fraction of its
        mass within 5% of the range from a bound, so posteriors that sit
        against a hard bound are not cut off there. 0 turns it off (the rule
        before 30 Nov 2026: the logit only for parameters x barely
        constrains).
    :param x_transform: ``"log1p"`` feeds the flow log(1 + x) instead of x
        (both are then z-scored per bin). Zuko flows only.
    :param linear_residual: Make the flow's first layer a linear-Gaussian fit
        of theta on the transformed x, so the flow learns only what that
        misses. Zuko flows only. See :mod:`mach3sbitools.inference.residual_flow`.
    """

    model: str = "maf"
    hidden_features: int = 128
    num_transforms: int = 6
    dropout_probability: float = 0.1
    num_blocks: int = 2
    num_bins: int = 10
    hidden_layers: int | None = None
    theta_transform: str = "none"
    logit_edge_mass: float = 0.01
    x_transform: str = "none"
    linear_residual: bool = False
