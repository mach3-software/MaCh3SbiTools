from collections.abc import Callable
from pathlib import Path
from typing import Any

import click
from click_option_group import optgroup

from mach3sbitools.utils import (
    MaCh3Logger,
)

from .diagnostics import diagnostics_module
from .importance_sample import importance_sample_module
from .inference import inference as inference_module
from .merge_shards import merge_shards_module
from .save_data import save_data_module
from .save_prior import save_prior_module
from .simulate import simulate_module
from .strip_theta import strip_theta_module
from .train import train_module


# ── Shared option helpers ──────────────────────────────────────────────────────
def apply_options(
    options: list[Any],
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Generic decorator factory for any list of click options."""

    def decorator(f: Callable[..., Any]) -> Callable[..., Any]:
        for option in reversed(options):
            f = option(f)
        return f

    return decorator


_LOGGER_OPTIONS = [
    click.option(
        "--log-level",
        help="Console logging level. One of DEBUG, INFO, WARNING, ERROR.",
        default="INFO",
    ),
    click.option("--log_file", help="Optional path to write a plain-text log file."),
]

_SIMULATOR_OPTIONS = [
    click.option(
        "--output_file", "-o", help="Name of file to output to", required=True
    ),
    click.option(
        "--simulator_module",
        "-m",
        help="Dotted Python module path containing the simulator class (e.g. 'mypackage.simulator').",
        required=True,
    ),
    click.option(
        "--simulator_class",
        "-s",
        help="Name of the simulator class within the module. Must implement SimulatorProtocol.",
        required=True,
    ),
    click.option(
        "--config",
        "-c",
        type=Path,
        help="Path to the simulator configuration file (e.g. a MaCh3 fitter YAML).",
        required=True,
    ),
    click.option(
        "--nuisance_pars",
        "-p",
        multiple=True,
        help="Parameter name patterns (fnmatch-style, e.g. 'syst_*') to exclude from the prior and training.",
    ),
    click.option(
        "--cyclical_pars",
        "--cy",
        type=Path,
        multiple=True,
        help="Parameter name patterns (fnmatch-style) that should use a cyclical sinusoidal prior over [-2π, 2π].",
    ),
    click.option(
        "--flipped_pars",
        "--fl",
        type=Path,
        multiple=True,
        help="Parameter name patterns (fnmatch-style) that should flip around 0",
    ),
]


# ── CLI root ───────────────────────────────────────────────────────────────────


@click.group()
@apply_options(_LOGGER_OPTIONS)
def cli(log_file: Path | None, log_level: str) -> None:
    """mach3sbi — simulation-based inference tools for MaCh3.

    Run ``mach3sbi COMMAND --help`` for detailed usage of each subcommand.
    """
    MaCh3Logger(
        name="mach3sbi",
        level=log_level,
        log_file=Path(log_file) if log_file else None,
    )


# ── create_prior ──────────────────────────────────────────────────────────────
@cli.command(
    "create_prior", short_help="Generate and save a prior from a simulator instance."
)
@apply_options(_SIMULATOR_OPTIONS)
def save_prior(
    simulator_module: str,
    simulator_class: str,
    config: Path,
    output_file: Path,
    nuisance_pars: list[str],
    cyclical_pars: list[str],
    flipped_pars: list[str],
) -> None:
    """Generate a Prior from a simulator and save it to disk.

    Instantiates the simulator, reads its parameter names, bounds, nominals,
    and covariance, then constructs and pickles a Prior object ready for use
    in training and inference.

    Example::

        mach3sbi create_prior \\
            -m mypackage.simulator -s MySimulator \\
            -c config.yaml -o prior.pkl
    """
    save_prior_module(
        simulator_module,
        simulator_class,
        config,
        output_file,
        nuisance_pars,
        cyclical_pars,
        flipped_pars,
    )


# ── simulate ──────────────────────────────────────────────────────────────────
@cli.command("simulate", short_help="Run simulations and save to feather files.")
@apply_options(_SIMULATOR_OPTIONS)
@click.option(
    "--n_simulations",
    "-n",
    required=True,
    type=int,
    help="Number of simulation samples to generate.",
)
@click.option(
    "--prior_file",
    "-r",
    type=Path,
    help="Optional path to also save the prior used for this run.",
)
@click.option(
    "--detector_frac_cov",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Fractional covariance over the output bins (.npy or .pt). Each "
    "simulation is thrown, x ~ Poisson(mu (1 + delta)) with delta ~ N(0, V), "
    "so the network marginalises over detector systematics.",
)
def simulate(
    simulator_module: str,
    simulator_class: str,
    config: Path,
    n_simulations: int,
    output_file: Path,
    nuisance_pars: list[str],
    cyclical_pars: list[str],
    flipped_pars: list[str],
    prior_file: Path | None,
    detector_frac_cov: Path | None,
) -> None:
    """Draw samples from the prior and run the simulator for each.

    Samples ``n_simulations`` parameter vectors θ from the prior, passes each
    through the simulator, applies Poisson smearing to the output, and saves
    the (θ, x) pairs as a feather file. Failed simulations are skipped with a
    warning.

    Example::

        mach3sbi simulate \\
            -m mypackage.simulator -s MySimulator \\
            -c config.yaml -n 100000 -o sims.feather
    """
    simulate_module(
        simulator_module,
        simulator_class,
        config,
        n_simulations,
        output_file,
        nuisance_pars,
        cyclical_pars,
        flipped_pars,
        prior_file,
        detector_frac_cov,
    )


# ── save_data ─────────────────────────────────────────────────────────────────
@cli.command(
    "save_data",
    short_help="Save observed data bins from the simulator to parquet.",
)
@apply_options(_SIMULATOR_OPTIONS)
def save_data(
    simulator_module: str,
    simulator_class: str,
    config: Path,
    output_file: Path,
    nuisance_pars: list[str],
    cyclical_pars: list[str],
    flipped_pars: list[str],
) -> None:
    save_data_module(
        simulator_module,
        simulator_class,
        config,
        output_file,
        nuisance_pars,
        cyclical_pars,
        flipped_pars,
    )


# ── train ─────────────────────────────────────────────────────────────────────
@cli.command("train", short_help="Train the NPE density estimator.")
# I/O
@optgroup.group("Input / Output")
@optgroup.option(
    "--save_file",
    "-s",
    required=True,
    help="Base path for saving the model. Checkpoints are written relative to this.",
)
@optgroup.option(
    "--dataset",
    "-d",
    type=click.Path(exists=True),
    required=True,
    help="Folder containing the merged theta.npy and x.npy (see merge-shards).",
)
@optgroup.option(
    "--prior_path",
    "-r",
    required=True,
    help="Path to a saved Prior .pkl file.",
)
# Model architecture
@optgroup.group("Model Architecture")
@optgroup.option(
    "--model",
    default="zuko_maf",
    show_default=True,
    help="Density estimator architecture: 'maf' (Masked Autoregressive Flow) or 'nse' (Neural Spline Flow).",
)
@optgroup.option(
    "--hidden",
    default=64,
    type=int,
    show_default=True,
    help="Number of hidden units per layer.",
)
@optgroup.option(
    "--hidden_layers",
    default=None,
    type=click.IntRange(min=1),
    help="Hidden layers in each transform's conditioner network (zuko flows "
    "only). Unset gives as many layers as --transforms, the depth of "
    "checkpoints from before this option.",
)
@optgroup.option(
    "--theta_transform",
    type=click.Choice(["none", "logit"]),
    default="none",
    show_default=True,
    help="'logit' maps theta from the prior's bounds to an unbounded space "
    "before the flow, so no probability falls outside the prior (zuko flows only).",
)
@optgroup.option(
    "--logit_edge_mass",
    default=0.01,
    type=click.FloatRange(min=0, max=1),
    show_default=True,
    help="With --theta_transform logit, also give the logit to bounded "
    "parameters whose prior puts over this fraction of its mass within 5%% of "
    "the range from a bound, so posteriors that sit against a hard bound are "
    "not cut off there. 0 turns it off.",
)
@optgroup.option(
    "--x_transform",
    type=click.Choice(["none", "log1p"]),
    default="none",
    show_default=True,
    help="'log1p' feeds the flow log(1 + x) instead of x (zuko flows only).",
)
@optgroup.option(
    "--linear_residual",
    is_flag=True,
    default=False,
    help="Make the flow's first layer a linear-Gaussian fit of theta on the "
    "transformed x, so the flow learns only what it misses (zuko flows only).",
)
@optgroup.option(
    "--num_blocks",
    default=2,
    type=int,
    show_default=True,
    help="Number of residual blocks (classic sbi flows only).",
)
@optgroup.option(
    "--dropout",
    default=0.2,
    type=float,
    show_default=True,
    help="Dropout probability applied during training (classic sbi flows "
    "only; zuko flows have no dropout).",
)
@optgroup.option(
    "--transforms",
    default=5,
    type=int,
    show_default=True,
    help="Number of autoregressive transforms (MAF only).",
)
@optgroup.option(
    "--num_bins",
    default=10,
    type=int,
    show_default=True,
    help="Number of spline bins (NSF only).",
)
# Training
@optgroup.group("Training")
@optgroup.option(
    "--batch_size",
    default=2048,
    type=int,
    show_default=True,
    help="Number of samples per training batch.",
)
@optgroup.option(
    "--max_epochs",
    default=int(1e5),
    type=int,
    show_default=True,
    help="Maximum number of training epochs.",
)
@optgroup.option(
    "--learning_rate",
    default=5e-4,
    type=float,
    show_default=True,
    help="Initial learning rate for the Adam optimiser.",
)
@optgroup.option(
    "--ema_alpha",
    default=0.01,
    type=float,
    show_default=True,
    help="Smoothing factor for the EMA of validation loss used in early stopping.",
)
@optgroup.option(
    "--stop_after_epochs",
    default=100,
    type=int,
    show_default=True,
    help="Stop if EMA validation loss has not improved for this many epochs.",
)
@optgroup.option(
    "--validation_fraction",
    default=0.1,
    type=float,
    show_default=True,
    help="Fraction of data held out for validation.",
)
@optgroup.option(
    "--scheduler_patience",
    default=50,
    type=int,
    show_default=True,
    help="Epochs without improvement before ReduceLROnPlateau halves the learning rate.",
)
# Performance
@optgroup.group("Performance")
@optgroup.option(
    "--num_workers",
    default=1,
    type=int,
    show_default=True,
    help="Number of DataLoader worker processes.",
)
@optgroup.option(
    "--prefetch_factor",
    default=4,
    type=int,
    show_default=True,
    help=(
        "Batches each worker stages ahead. Host RAM is roughly "
        "num_workers x prefetch_factor x batch_size x row_bytes, all pinned."
    ),
)
@optgroup.option(
    "--seed",
    type=int,
    default=None,
    help="Seed the network initialisation, the noise draws and the data order "
    "(lightning.seed_everything and the shuffle seed), for repeat runs that "
    "differ only by seed. Unset: unseeded initialisation, shuffle seed 42.",
)
@optgroup.option(
    "--shuffle_block_size",
    default=128,
    type=int,
    show_default=True,
    help=(
        "Rows per contiguous block; blocks are shuffled, rows are not. Size "
        "to one filesystem record (128 rows of ~1 KiB = one 128 KiB ZFS "
        "record). Raise on high-latency storage, lower to decorrelate more."
    ),
)
@optgroup.option(
    "--val_batch_multiplier",
    default=4,
    type=int,
    show_default=True,
    help="Validation batch size as a multiple of --batch_size. Validation is "
    "no-grad, so a larger batch costs no extra memory.",
)
@optgroup.option(
    "--use_amp",
    is_flag=True,
    default=False,
    help="Enable automatic mixed precision (AMP). May not improve performance on all hardware.",
)
@optgroup.option(
    "--compile_model",
    is_flag=True,
    default=False,
    help="Compile with torch.compile. Reduces per-step time on supported hardware but increases startup time.",
)
@optgroup.option(
    "--prune_model",
    type=float,
    default=None,
    help="Prune the model. This reduces the number of nodes dynamically but may compromise accuracy.",
)
@optgroup.option(
    "--compress_x",
    is_flag=True,
    default=False,
    help="Apply PCA compression to X (if resuming this has not effect)",
)
@optgroup.option(
    "--compress_x_components",
    type=int,
    help="How many components to compress X down to",
)
@optgroup.option(
    "--compress_theta",
    is_flag=True,
    default=False,
    help="Apply PCA compression to  (if resuming this has not effect)",
)
@optgroup.option(
    "--compress_theta_components",
    type=int,
    help="How many components to compress theta down to",
)
@optgroup.option(
    "--select_x_bins",
    # Without an explicit name click calls this select_x_bins, which train()
    # does not take, so every train invocation failed with a TypeError
    "x_bin_range",
    type=(int, int),
    multiple=True,
    help="Keep only x bins in the half-open range START END. Repeat for "
    "several ranges. Not stored in the checkpoint: pass the same ranges "
    "when resuming.",
)
@optgroup.option(
    "--lr_schedule",
    type=click.Choice(["plateau", "cosine"]),
    default="plateau",
    show_default=True,
    help="plateau: halve the LR when the EMA validation loss stalls for "
    "--scheduler_patience epochs. cosine: linear warmup over --warmup_epochs, "
    "then a cosine down to LR x --min_lr_ratio at --cosine_epochs, then flat.",
)
@optgroup.option(
    "--cosine_epochs",
    type=click.IntRange(min=1),
    default=None,
    help="Length of the cosine schedule, warmup included (required for cosine).",
)
@optgroup.option(
    "--warmup_epochs",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Linear warmup epochs at the start of the cosine schedule.",
)
@optgroup.option(
    "--min_lr_ratio",
    type=click.FloatRange(0, 1),
    default=0.01,
    show_default=True,
    help="Final cosine learning rate as a fraction of --learning_rate.",
)
@optgroup.option(
    "--init_from",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Start a new run from this checkpoint's architecture and weights, "
    "with a fresh optimizer, schedule and early stopping (unlike "
    "--resume_checkpoint, which continues the old run). Model flags are ignored.",
)
@optgroup.option(
    "--x_frac_cov",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Fractional covariance over the full x bins (.npy or .pt). Every "
    "batch is thrown, x -> x (1 + delta) with delta ~ N(0, V), so the network "
    "marginalises over these (detector) systematics. Adds them to existing "
    "simulations without re-simulating. Pass it again when resuming.",
)
# Checkpointing & logging
@optgroup.group("Checkpointing & Logging")
@optgroup.option(
    "--autosave_every",
    default=1,
    type=int,
    show_default=True,
    help="Save a periodic checkpoint every N epochs (best-model saves are always written).",
)
@optgroup.option(
    "--resume_checkpoint",
    type=click.Path(exists=True),
    default=None,
    help="Path to a checkpoint file to resume training from.",
)
@optgroup.option(
    "--print_interval",
    default=1,
    type=int,
    show_default=True,
    help="Log training progress every N epochs.",
)
@optgroup.option(
    "--tensorboard_dir",
    default=None,
    help="Directory for TensorBoard event files. Omit to disable TensorBoard logging.",
)
@optgroup.option(
    "--show_progress",
    is_flag=True,
    default=False,
    help="Show two-level fit/epoch progress bars (works in CLI and Jupyter).",
)
def train(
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
    # click hands multiple=True options over as a tuple, empty when not given
    x_bin_range: tuple[tuple[int, int], ...],
    x_frac_cov: Path | None,
    lr_schedule: str,
    cosine_epochs: int | None,
    warmup_epochs: int,
    min_lr_ratio: float,
    init_from: Path | None,
    seed: int | None,
) -> None:
    """Train a Neural Posterior Estimation (NPE) density estimator.

    Loads simulations from ``--dataset``, builds an NPE model with the
    specified architecture, and trains it with a custom loop featuring
    linear warm-up, ReduceLROnPlateau scheduling, EMA-based early stopping,
    and periodic checkpointing.

    The full model configuration (architecture + hyperparameters) is embedded
    in every checkpoint, so ``inference`` requires no architecture flags.

    Example::

        mach3sbi train \\
            -r prior.pkl -d sims/ -s models/run.pt \\
            --model maf --hidden 128 --transforms 8 \\
            --max_epochs 50000 --stop_after_epochs 200
    """

    train_module(
        save_file,
        prior_path,
        dataset,
        model,
        hidden,
        hidden_layers,
        theta_transform,
        logit_edge_mass,
        x_transform,
        linear_residual,
        dropout,
        num_blocks,
        transforms,
        num_bins,
        batch_size,
        max_epochs,
        ema_alpha,
        learning_rate,
        stop_after_epochs,
        validation_fraction,
        num_workers,
        prefetch_factor,
        shuffle_block_size,
        val_batch_multiplier,
        autosave_every,
        resume_checkpoint,
        use_amp,
        print_interval,
        tensorboard_dir,
        scheduler_patience,
        show_progress,
        compile_model,
        prune_model,
        compress_x,
        compress_theta,
        compress_x_components,
        compress_theta_components,
        list(x_bin_range) or None,
        x_frac_cov=x_frac_cov,
        lr_schedule=lr_schedule,
        cosine_epochs=cosine_epochs,
        warmup_epochs=warmup_epochs,
        min_lr_ratio=min_lr_ratio,
        init_from=init_from,
        seed=seed,
    )


# ── inference ─────────────────────────────────────────────────────────────────
@cli.command(short_help="Sample the posterior given observed data.")
# I/O
@optgroup.group("Input / Output")
@optgroup.option(
    "--posterior",
    "-i",
    type=click.Path(exists=True),
    required=True,
    help="Path to a saved density estimator checkpoint (.pt / .ckpt). "
    "The model architecture is read directly from the checkpoint — "
    "no architecture flags are needed.",
)
@optgroup.option(
    "--observed_data_file",
    "-o",
    type=click.Path(exists=True),
    required=True,
    help="Path to the observed data parquet file (produced by save_data).",
)
@optgroup.option(
    "--save_file",
    "-s",
    required=True,
    help="Where to save the posterior samples (parquet).",
)
@optgroup.option(
    "--prior_path",
    "-r",
    required=True,
    help="Path to a saved Prior .pkl file.",
)
@optgroup.option(
    "--nuisance_pars",
    "-p",
    multiple=True,
    help="Parameter name patterns to exclude (must match those used during training).",
)
# Sampling
@optgroup.group("Sampling")
@optgroup.option(
    "--n_samples",
    "-n",
    required=True,
    type=int,
    help="Number of posterior samples to draw.",
)
def inference(
    posterior: Path,
    prior_path: Path,
    save_file: Path,
    n_samples: int,
    observed_data_file: Path,
    nuisance_pars: list[str],
) -> None:
    """Sample the posterior distribution conditioned on observed data.

    Loads a trained density estimator checkpoint, reads the model architecture
    directly from it (no ``--model`` / ``--hidden`` / etc. flags required),
    conditions the posterior on the observed data vector, draws
    ``--n_samples`` samples, and writes them as a parquet file with one column
    per parameter.

    Example::

        mach3sbi inference \\
            -i models/best.pt -r prior.pkl \\
            -n 100000 -o observed.parquet -s samples.parquet
    """
    inference_module(
        posterior,
        prior_path,
        save_file,
        n_samples,
        observed_data_file,
        nuisance_pars,
    )


# ── Importance sampling ─────────────────────────────────────────────────────────────────
@cli.command(short_help="Importance sample the posterior given observed data.")
@optgroup.group("Input / Output")
@optgroup.option(
    "--posterior",
    "-i",
    type=click.Path(exists=True),
    required=True,
    help="Path to a saved density estimator checkpoint (.pt / .ckpt). "
    "The model architecture is read directly from the checkpoint — "
    "no architecture flags are needed.",
)
# Sampling
@optgroup.group("Sampling")
@optgroup.option(
    "--n_samples",
    "-n",
    required=True,
    type=int,
    help="Number of posterior samples to draw.",
)
@optgroup.option(
    "--oversampling_factor",
    required=False,
    default=5,
    type=int,
    help="Oversampling rate.",
)
@optgroup.option(
    "--max-sampling-batch",
    required=False,
    default=10_000,
    type=int,
    help="Max sampling batch size.",
)
@apply_options(_SIMULATOR_OPTIONS)
def importance_sample(
    simulator_module: str,
    simulator_class: str,
    config: Path,
    output_file: Path,
    n_samples: int,
    oversampling_factor: int,
    max_sampling_batch: int,
    posterior: Path,
    nuisance_pars: list[str],
    cyclical_pars: list[str],
    flipped_pars: list[str],
):
    importance_sample_module(
        simulator_module,
        simulator_class,
        config,
        output_file,
        n_samples,
        oversampling_factor,
        max_sampling_batch,
        posterior,
        nuisance_pars,
        cyclical_pars,
        flipped_pars,
    )


@cli.command(short_help="Run model diagnostics")
@apply_options(_SIMULATOR_OPTIONS)
@optgroup.group("Input / Output")
@optgroup.option(
    "--posterior",
    "-i",
    type=click.Path(exists=True),
    required=True,
    help="Path to a saved density estimator checkpoint (.pt / .ckpt). "
    "The model architecture is read directly from the checkpoint — "
    "no architecture flags are needed.",
)
@optgroup.group("Diagnostic Types")
@optgroup.option(
    "--make_sbc_rank",
    is_flag=True,
    default=False,
)
@optgroup.option(
    "--make_expected_coverage",
    is_flag=True,
    default=False,
)
@optgroup.option(
    "--make_tarp",
    is_flag=True,
    default=False,
)
@optgroup.option(
    "--make_logl_comp",
    is_flag=True,
    default=False,
)
@optgroup.option("--n_prior_samples", "-n", type=int, default=200)
@optgroup.option("--n_posterior_samples", type=int, default=1000)
def diagnostics(
    simulator_module: str,
    simulator_class: str,
    config: Path,
    posterior: Path,
    output_file: Path,
    nuisance_pars: list[str],
    cyclical_pars: list[str],
    flipped_pars: list[str],
    # Plot opts.
    make_sbc_rank: bool,
    make_expected_coverage: bool,
    make_tarp: bool,
    make_logl_comp: bool,
    n_prior_samples: int,
    n_posterior_samples: int,
) -> None:

    diagnostics_module(
        simulator_module,
        simulator_class,
        config,
        posterior,
        output_file,
        nuisance_pars,
        cyclical_pars,
        flipped_pars,
        make_sbc_rank,
        make_expected_coverage,
        make_tarp,
        make_logl_comp,
        n_prior_samples,
        n_posterior_samples,
    )


@cli.command(short_help="Merge feather files")
@click.option("--simulation_dir", "-s")
@click.option("--output_file", "-o")
@click.option(
    "--prior_path",
    "-r",
    type=click.Path(exists=True),
    default=None,
    help=(
        "Drop theta columns excluded by this prior's nuisance filter. "
        "Masking at read time saves no I/O (row-major pages pull whole rows), "
        "so this is the only way to stop paying to read unused parameters. "
        "Bakes the nuisance choice into the output -- changing it means re-merging."
    ),
)
@click.option(
    "--shuffle",
    is_flag=True,
    default=False,
    help=(
        "Randomise shard order and permute rows within a sliding window. "
        "Training reads sequentially and splits train/val contiguously, so "
        "without this the validation set is just the tail of the shard order."
    ),
)
@click.option(
    "--shuffle_buffer_rows",
    type=int,
    default=5_000_000,
    show_default=True,
    help="Shuffle window size in rows. Costs ~rows x (x_dim + theta_dim) x 4 bytes of RAM.",
)
@click.option(
    "--seed",
    type=int,
    default=42,
    show_default=True,
    help="Seed for shard ordering and window permutation.",
)
def merge_shards(
    simulation_dir: Path,
    output_file: Path,
    prior_path: Path | None,
    shuffle: bool,
    shuffle_buffer_rows: int,
    seed: int,
):
    merge_shards_module(
        Path(simulation_dir),
        Path(output_file),
        prior_path=Path(prior_path) if prior_path else None,
        shuffle=shuffle,
        shuffle_buffer_rows=shuffle_buffer_rows,
        seed=seed,
    )


@cli.command(short_help="Drop nuisance theta columns from merged .npy data")
@click.option(
    "--data_dir",
    "-d",
    required=True,
    type=click.Path(exists=True),
    help="Directory containing the merged theta.npy and x.npy.",
)
@click.option(
    "--prior_path",
    "-r",
    required=True,
    type=click.Path(exists=True),
    help="Prior whose nuisance filter selects the columns to keep.",
)
@click.option(
    "--output_dir",
    "-o",
    default=None,
    help="Destination for the narrowed theta.npy (x.npy is symlinked, not copied).",
)
@click.option(
    "--in_place",
    is_flag=True,
    default=False,
    help=(
        "Replace theta.npy in data_dir via a temp file and atomic rename. "
        "Destroys the unfiltered theta -- recovering it means re-merging."
    ),
)
@click.option(
    "--chunk_rows",
    type=int,
    default=262_144,
    show_default=True,
    help="Rows per streamed chunk.",
)
def strip_theta(
    data_dir: Path,
    prior_path: Path,
    output_dir: Path | None,
    in_place: bool,
    chunk_rows: int,
):
    strip_theta_module(
        Path(data_dir),
        Path(prior_path),
        output_dir=Path(output_dir) if output_dir else None,
        in_place=in_place,
        chunk_rows=chunk_rows,
    )
