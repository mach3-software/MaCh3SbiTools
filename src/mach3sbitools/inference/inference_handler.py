"""
HW: Code to perform inference
"""

# builtin
import os
from dataclasses import replace
from pathlib import Path, PosixPath, WindowsPath
from typing import cast

import lightning

# Non-builtin but standard
import numpy as np

# Torch
import torch
import torch.nn as nn

# Lighting
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import TensorBoardLogger

# SBI
from sbi.inference import NPE, DirectPosterior
from sbi.inference.posteriors.posterior_parameters import DirectPosteriorParameters
from sbi.neural_nets import posterior_nn
from sbi.samplers.rejection import rejection
from sbi.utils.user_input_checks import process_x
from tqdm.auto import tqdm

from mach3sbitools.data_loaders import SBIDataModule, TrainingDataset
from mach3sbitools.data_processors import (
    CompressorBase,
    DetectorThrows,
    compressor_factory,
    restore_compressor,
)
from mach3sbitools.simulator import CompressedPriorWrapper, load_prior
from mach3sbitools.types import SimulatorData

# SBI Tools
from mach3sbitools.utils import (
    PosteriorConfig,
    TorchDeviceHandler,
    TrainingConfig,
    get_logger,
)

from .inference_utils import select_accelerator_and_strategy, select_model_kwargs
from .lightning_module import SBILightningModule
from .model_loader import ModelLoader
from .residual_flow import build_residual_flow_builder

# Standard boiler plate
logger = get_logger()
torch.set_float32_matmul_precision("medium")

torch.serialization.add_safe_globals(
    [
        TrainingConfig,
        PosteriorConfig,
        PosixPath,
        WindowsPath,
        Path,
    ]
)


class InferenceHandler:
    def __init__(
        self,
        prior_path: Path,
    ) -> None:
        """
        Initialise the handler and load the prior.

        :param prior_path: Path to a pickled :class:`~mach3sbitools.simulator.Prior`.
        """
        self.device_handler = TorchDeviceHandler()
        self.prior = load_prior(prior_path).to(self.device_handler.device)
        self.parameter_names = self.prior.prior_data.parameter_names

        # if len(
        #     self.prior.prior_data[self.prior._nuisance_filter].parameter_names
        # ) != len(self.prior.prior_data.parameter_names):
        #     raise ValueError(
        #         "Prior must have same nuisance params as inference handler!"
        #     )

        self.dataset: TrainingDataset | None = None
        self.x_is_mu = False
        self._detector_throws: DetectorThrows | None = None
        self.inference: NPE | None = None
        self.posterior = None
        self._density_estimator: nn.Module | None = None

        # Compression for X/Theta
        self._theta_compressor: CompressorBase | None = None
        self._x_compressor: CompressorBase | None = None

    def set_dataset(
        self, data_folder: Path, x_bin_range: list[tuple[int, int]] | None = None
    ) -> None:
        """
        Point the handler at a folder of ``.feather`` simulation files.

        :param data_folder: Directory containing ``.feather`` files.
        """

        x_data = data_folder / "x.npy"
        theta_data = data_folder / "theta.npy"
        mu_data = data_folder / "mu.npy"

        # A noise-free set stores mu; x ~ Poisson(mu) is drawn at training time
        self.x_is_mu = not x_data.is_file() and mu_data.is_file()
        if self.x_is_mu:
            x_data = mu_data
            logger.info(
                "Dataset stores noise-free mu: Poisson noise is drawn per batch"
            )
        if not x_data.is_file():
            raise FileNotFoundError(f"Cannot find x data file: {x_data} (or mu.npy)")

        if not theta_data.is_file():
            raise FileNotFoundError(f"Cannot find theta data file: {theta_data}")

        self.dataset = TrainingDataset(theta_data, x_data, self.prior, x_bin_range)
        logger.info(
            f"Dataset set: [bold]{len(self.dataset)}[/] files in [cyan]{data_folder}[/]"
        )

    def fit_x_compressor(self, compressor: str, **kwargs):
        """
        Compress X dim
        """

        assert self.dataset is not None
        if self.x_is_mu:
            raise RuntimeError(
                "x compression is fitted on stored x, but this dataset stores "
                "noise-free mu (noise is drawn per batch). Not supported."
            )
        if self.dataset.has_compressors:
            raise RuntimeError(
                "Compressors are already attached to the dataset; fitting now "
                "would fit on already-compressed data. Build a fresh handler."
            )
        n_probe = min(100000, len(self.dataset))
        _, x = self.dataset[:n_probe]

        self._x_compressor = compressor_factory(compressor, **kwargs).fit(x)
        self.dataset.release_buffers()
        logger.info(f"Fitted x with {compressor}")

    def fit_theta_compressor(self, compressor: str, **kwargs):
        """
        Compress theta dim
        """
        if self.dataset is None:
            raise ValueError("No data provided")

        if self.dataset.has_compressors:
            raise RuntimeError(
                "Compressors are already attached to the dataset; fitting now "
                "would fit on already-compressed data. Build a fresh handler."
            )
        n_probe = min(100000, len(self.dataset))
        theta, _ = self.dataset[:n_probe]
        self._theta_compressor = compressor_factory(compressor, **kwargs).fit(theta)
        self.dataset.release_buffers()
        logger.info(f"Fitted theta with {compressor}")

    def _apply_compression(self) -> None:
        """
        Attach the fitted compressors to the dataset.

        Everything downstream reads through the dataset -- including
        :meth:`_build_density_estimator_from_inference`, which sizes the
        network -- so attaching here is what makes the network, the training
        batches and the validation batches agree on the compressed
        dimensionality. Previously this method transformed a throwaway probe
        and discarded it, leaving the network sized for uncompressed x while
        ``sample_posterior`` compressed its input, so sampling failed on a
        shape mismatch.

        Idempotent, and a no-op when no compressor has been fitted.
        """
        if self.dataset is None:
            raise ValueError("call set_dataset before applying compression")

        if self._theta_compressor is None and self._x_compressor is None:
            return

        if self.dataset.has_compressors:
            return  # already attached; nothing to do and nothing to re-log

        self.dataset.set_compressors(self._theta_compressor, self._x_compressor)

        theta, x = self.dataset[:2]
        logger.info(
            "Compression active — theta dim: [cyan]%d[/] | x dim: [cyan]%d[/]",
            theta.shape[-1],
            x.shape[-1],
        )

    def set_detector_throws(self, frac_cov_path: Path | None) -> None:
        """
        Throw detector systematics on the training data, ``x -> x (1 + delta)``
        with ``delta ~ N(0, V)``: on the batch the network is built from, and
        on every training and validation batch.

        Call after :meth:`set_dataset` (the covariance is cut to its x-bin
        selection) and before :meth:`create_posterior`.

        :param frac_cov_path: Fractional covariance over the full, uncut x
            bins, or ``None`` to turn throws off.
        """
        if frac_cov_path is None:
            self._detector_throws = None
            return
        if self.dataset is None:
            raise ValueError("Call set_dataset() before set_detector_throws().")
        throws = DetectorThrows.from_file(
            Path(frac_cov_path), self.dataset.x_column_mask
        )
        _, x = self.dataset[:1]
        if x.shape[-1] != throws.n_bins:
            raise ValueError(
                f"Detector covariance covers {throws.n_bins} bins after the "
                f"x-bin selection, the dataset has {x.shape[-1]}"
            )
        self._detector_throws = throws
        logger.info(
            f"Detector throws on x: {throws.n_bins} bins, median fractional "
            f"sd {float(throws.tril.pow(2).sum(1).sqrt().median()):.3f}"
        )

    def create_posterior(self, config: PosteriorConfig) -> None:
        """
        Build the NPE inference object and density estimator network.

        Only the kwargs that the chosen model family actually accepts are
        forwarded to ``posterior_nn``; unsupported kwargs (e.g. ``num_blocks``
        for zuko-backed flows) are dropped with a DEBUG log line rather than
        raising a ``TypeError`` at runtime.

        :param config: Architecture and hyperparameter settings.
        """
        kwargs = select_model_kwargs(config)
        # getattr: configs unpickled from older checkpoints lack these fields
        theta_transform = getattr(config, "theta_transform", "none")
        x_transform = getattr(config, "x_transform", "none")
        linear_residual = getattr(config, "linear_residual", False)
        # Configs from before the edge rule: their logit mask is restored from
        # the checkpoint's buffers anyway, so the value here only shapes a build
        logit_edge_mass = getattr(config, "logit_edge_mass", 0.0)
        if theta_transform != "none" or x_transform != "none" or linear_residual:
            neural_net = build_residual_flow_builder(
                config.model,
                self.prior,
                theta_transform=theta_transform,
                x_transform=x_transform,
                linear_residual=linear_residual,
                logit_edge_mass=logit_edge_mass,
                **kwargs,
            )
            kwargs = {
                **kwargs,
                "theta_transform": theta_transform,
                "x_transform": x_transform,
                "linear_residual": linear_residual,
                "logit_edge_mass": logit_edge_mass,
            }
        else:
            neural_net = posterior_nn(
                model=config.model,
                z_score_x="independent",
                z_score_theta="independent",
                **kwargs,
            )
        self.inference = NPE(
            prior=self.prior,
            density_estimator=neural_net,
            device=self.device_handler.device,
        )
        # Only what the model actually received: printing every config field
        # suggested that settings like num_blocks applied when they did not
        logger.info(
            f"NPE created | {config.model} | "
            + " ".join(f"{k}=[cyan]{v}[/]" for k, v in kwargs.items())
        )

    def train_posterior(
        self,
        config: TrainingConfig,
        model_config: PosteriorConfig | None = None,
    ) -> None:
        """
        Train the density estimator from scratch using PyTorch Lightning.

        Requires :meth:`set_dataset` and :meth:`create_posterior` to have
        been called first.

        :param config: Training loop settings.
        :param model_config: Architecture config embedded in every checkpoint.
        :raises ValueError: If training data or the NPE object are missing.
        """
        if self.dataset is None:
            raise ValueError("Call set_dataset() before train_posterior().")
        if self.inference is None:
            raise ValueError("Call create_posterior() before train_posterior().")

        # _fit applies compression too (it has to, for the resume path), but
        # it must be attached before the estimator is sized from the dataset.
        self._apply_compression()
        density_estimator = self._build_density_estimator_from_inference()
        self._fit(density_estimator, config, model_config, ckpt_path=None)

    def resume_training(
        self,
        checkpoint_path: Path,
        config: TrainingConfig,
    ) -> None:
        model_loader = ModelLoader(checkpoint_path)
        self._load_posterior(model_loader)

        assert self._density_estimator is not None
        self._check_dataset_matches(model_loader)

        self._fit(
            self._density_estimator,
            config,
            model_loader.model_config,
            str(checkpoint_path),
        )

    def warm_start_training(
        self,
        checkpoint_path: Path,
        config: TrainingConfig,
    ) -> None:
        """
        Train a new run starting from another run's weights.

        The architecture and weights (including the fitted z-scoring and any
        linear first layer) come from *checkpoint_path*. Unlike
        :meth:`resume_training`, the optimizer, learning-rate schedule, epoch
        count and early-stopping state start fresh, so the new run is not
        judged against the old run's validation loss: use it when the data or
        training setup changes (detector throws, a different schedule).

        :param checkpoint_path: Checkpoint to take the weights from.
        :param config: Training settings for the new run.
        """
        model_loader = ModelLoader(checkpoint_path)
        self._load_posterior(model_loader)
        assert self._density_estimator is not None
        self._check_dataset_matches(model_loader)
        logger.info(f"Warm start from [cyan]{checkpoint_path}[/]: weights only")
        self._fit(
            self._density_estimator.train(),
            config,
            model_loader.model_config,
            ckpt_path=None,
        )

    # ================================================
    # Internal Methods
    # ================================================
    def _check_dataset_matches(self, model_loader: ModelLoader) -> None:
        """
        Refuse to resume when the dataset's widths differ from the network's.

        Otherwise the first training step fails deep inside sbi with a bare
        broadcast error. The usual cause is an x-bin selection that was used
        for the original run but not passed again, since it is not stored in
        the checkpoint.
        """
        assert self.dataset is not None
        self._apply_compression()
        theta, x = self.dataset[:1]
        problems = []
        if x.shape[-1] != model_loader.x_dim:
            problems.append(
                f"x has {x.shape[-1]} columns but the checkpoint was trained on "
                f"{model_loader.x_dim}. If the original run used --select_x_bins, "
                "pass the same ranges again (they are not stored in the checkpoint)."
            )
        if theta.shape[-1] != model_loader.theta_dim:
            problems.append(
                f"theta has {theta.shape[-1]} columns but the checkpoint was "
                f"trained on {model_loader.theta_dim}. Check the prior matches."
            )
        if problems:
            raise ValueError(
                "Dataset does not match checkpoint:\n  " + "\n  ".join(problems)
            )

    def _fit(
        self,
        density_estimator: nn.Module,
        config: TrainingConfig,
        model_config: PosteriorConfig | None,
        ckpt_path: str | None,
    ) -> None:
        """Internal: run the Lightning training loop."""
        assert self.dataset

        # Also covers resume_training, which restores compressors from the
        # checkpoint: without this the network would expect compressed input
        # while the dataloader yielded raw rows.
        self._apply_compression()

        if self.x_is_mu != getattr(config, "poisson_noise", False):
            # Follows the dataset: noise is drawn per batch exactly when it stores mu
            config = replace(config, poisson_noise=self.x_is_mu)
        x_frac_cov = getattr(config, "x_frac_cov", None)
        if x_frac_cov is not None and self._detector_throws is None:
            # The resume path: the network already exists, only training needs them
            self.set_detector_throws(Path(x_frac_cov))
        lightning_module = SBILightningModule(
            density_estimator,
            config,
            model_config,
            self._x_compressor,
            self._theta_compressor,
            self._detector_throws,
        )

        # Compilation currently just seems really slow... (but adding it in for completeness!)
        if config.compile:
            logger.warning(
                "Requested model compilation. In testing this has been shown to be slower."
            )
            # Only loss_fn. training_step/validation_step call that, never
            # forward, so compiling the module itself buys nothing and only
            # wraps it in an OptimizedModule whose parameter names pick up an
            # `_orig_mod.` prefix in the logged weight/grad histograms.
            lightning_module.loss_fn = torch.compile(
                lightning_module.model.loss, dynamic=False
            )

        data_module = SBIDataModule(self.dataset, config)
        trainer = self._build_trainer(config)

        trainer.fit(lightning_module, datamodule=data_module, ckpt_path=ckpt_path)

        self._density_estimator = lightning_module.model
        self._density_estimator.to(self.device_handler.device).eval()

        if config.save_path is None:
            raise ValueError(
                "TrainingConfig.save_path must be set to save the final model."
            )
        trainer.save_checkpoint(config.save_path)
        logger.info(f"Final checkpoint saved to [cyan]{config.save_path}[/]")

    # ================================================
    # Sampling
    # ================================================
    # inference/inference_handler.py  — only the two methods below change

    def build_posterior(self) -> None:
        if self._density_estimator is None:
            raise ValueError("Train or load a density estimator first.")
        if self.inference is None:
            raise ValueError("Call create_posterior() before build_posterior().")

        # If theta was compressed during training, sbi must see the compressed
        # prior so that its support checks operate in the right space.
        if self._theta_compressor is not None:
            prior_for_sbi = CompressedPriorWrapper(self.prior, self._theta_compressor)
            # Temporarily swap the prior on the NPE object so build_posterior
            # picks up the wrapped version.
            original_prior = self.inference._prior
            self.inference._prior = prior_for_sbi
        else:
            original_prior = None

        pars = DirectPosteriorParameters(enable_transform=True)
        self.posterior = self.inference.build_posterior(
            self._density_estimator, posterior_parameters=pars
        )

        # Restore the real prior so the NPE object stays consistent for
        # any subsequent training or reloading.
        if original_prior is not None:
            self.inference._prior = original_prior

    def sample_posterior(
        self,
        num_samples: int,
        x: list[float] | np.ndarray,
        **kwargs,
    ) -> torch.Tensor:
        logger.info(f"Sampling [bold]{num_samples:,}[/] points from posterior")
        self.build_posterior()
        if self.posterior is None:
            raise ValueError("Train or load a density estimator first.")

        x_tensor = self.device_handler.to_tensor(x).to(self.device_handler.device)
        # A single 1-D observation gets (num_samples, theta_dim) back; a batch
        # of observations keeps the sampler's (num_samples, n_obs, theta_dim).
        single_observation = x_tensor.dim() == 1

        if self._x_compressor is not None:
            x_tensor = self._x_compressor.transform(x_tensor).to(
                self.device_handler.device
            )

        # ── Define the vectorized boundary force ──────────────────────────────
        def strict_prior_mask(theta_proposed: torch.Tensor) -> torch.Tensor:
            """Prior mask check"""
            # If the flow is working in compressed space, decompress it to check actual bounds
            if self._theta_compressor is not None:
                theta_checking = self._theta_compressor.inverse_transform(
                    theta_proposed
                )
            else:
                theta_checking = theta_proposed

            # prior.check_bounds returns a tensor of 1s and 0s (on its own device)
            # Convert to boolean and ensure it aligns with the sample's device
            return (
                self.prior.check_bounds(theta_checking).bool().to(theta_proposed.device)
            )

        # Inject rejection arguments into kwargs if not already overridden
        kwargs.setdefault("sample_with", "rejection")
        kwargs.setdefault("accept_reject_fn", strict_prior_mask)

        # Posterior samples arrive in compressed space; decompress before returning.
        # samples_compressed = cast(
        #     torch.Tensor,
        #     self.posterior.sample((num_samples,), x=x_tensor, **kwargs),
        # )

        samples_compressed = rejection.accept_reject_sample(
            proposal=self.posterior.posterior_estimator.sample,
            accept_reject_fn=lambda theta: strict_prior_mask(theta),
            num_samples=num_samples,
            show_progress_bars=kwargs.get("show_progress_bars", True),
            max_sampling_batch_size=kwargs.get("max_sampling_batch_size", 10_000),
            proposal_sampling_kwargs={"condition": process_x(x_tensor)},
            alternative_method="build_posterior(..., sample_with='mcmc')",
            max_sampling_time=kwargs.get("max_sampling_time", None),
            return_partial_on_timeout=True,
        )[0]

        if single_observation:
            samples_compressed = samples_compressed.squeeze(1)

        if self._theta_compressor is not None:
            return self._theta_compressor.inverse_transform(samples_compressed)
        return samples_compressed

    def get_log_likelihood(
        self, theta: SimulatorData, x: list[float] | np.ndarray, **kwargs
    ) -> torch.Tensor:
        """
        Evaluate the log-likelihood of *theta* given observed data *x*.

        :param theta: Parameter array of shape ``(n_samples, n_params)``.
        :param x: Observed data vector *x_o*.
        :returns: Log-probability tensor of shape ``(n_samples,)``.
        """
        self.build_posterior()
        if self.posterior is None:
            raise ValueError("Train or load a density estimator first.")
        x_tensor = torch.tensor(
            np.array([x]), dtype=torch.float32, device=self.device_handler.device
        )
        theta_tensor = torch.tensor(
            np.array(theta), dtype=torch.float32, device=self.device_handler.device
        )

        if self._x_compressor:
            x_tensor = self._x_compressor.transform(x_tensor)
        if self._theta_compressor:
            theta_tensor = self._theta_compressor.transform(theta_tensor)

        return cast(
            torch.Tensor,
            cast(DirectPosterior, self.posterior).log_prob(
                theta=theta_tensor, x=x_tensor, **kwargs
            ),
        )

    # ================================================
    # Loading
    # ================================================
    def load_posterior(self, checkpoint_path: Path):
        """
        Load a trained density estimator from a checkpoint for **inference only**.

        The ``PosteriorConfig`` is read from the checkpoint's ``"model_config"``
        key. ``_build_posterior_nn_kwargs`` filtering applies, so loading a
        zuko checkpoint works even if ``num_blocks`` is present in the stored
        config (it will simply be dropped).

        :param checkpoint_path: Path to a ``.pt`` / ``.ckpt`` checkpoint.
        :raises FileNotFoundError: If *checkpoint_path* does not exist.
        :raises ValueError: If no model config can be determined.
        """

        loader = ModelLoader(checkpoint_path)

        self._load_posterior(loader)
        logger.info(f"Density estimator loaded from [cyan]{checkpoint_path}[/]")

    def _load_posterior(self, loader: ModelLoader):
        self.create_posterior(loader.model_config)

        device = self.device_handler.device
        density_estimator = self.inference._build_neural_net(  # type: ignore[union-attr]
            torch.zeros(2, loader.theta_dim, device=device),
            torch.zeros(2, loader.x_dim, device=device),
        )
        density_estimator.load_state_dict(loader.state_dict)

        if x_comp := loader.x_compressor:
            self._x_compressor = restore_compressor(x_comp)

        if theta_comp := loader.theta_compressor:
            self._theta_compressor = restore_compressor(theta_comp)

        density_estimator.to(device).eval()
        self._density_estimator = density_estimator

    # ================================================
    # Builders
    # ================================================
    def _build_callbacks(self, config: TrainingConfig) -> list:
        """Construct the standard callback stack from *config*."""
        if config.save_path is None:
            raise ValueError("TrainingConfig.save_path must be set before training.")

        # Rank kept checkpoints, and stop early, on the raw validation loss. The EMA
        # is a diagnostic only: one diverging epoch can push it to ~1e17, after which
        # nothing ranks in the top k for hundreds of epochs.
        model_checkpoint = ModelCheckpoint(
            dirpath=config.save_path.parent,
            filename=f"{config.save_path.stem}_" + "{epoch}",
            monitor="val/loss",
            save_top_k=3,
            every_n_epochs=config.autosave_every,
            save_last=False,
        )

        return [
            EarlyStopping(
                monitor="val/loss", patience=config.stop_after_epochs, mode="min"
            ),
            model_checkpoint,
            # save_path itself, rewritten every epoch. Lightning writes ``save_last`` only
            # alongside a top-k save, so it can go stale; a monitor-less checkpoint can't.
            # Saved at the end of the training epoch, as Lightning's own checkpoints are,
            # so resuming from it starts cleanly at the next epoch.
            ModelCheckpoint(
                dirpath=config.save_path.parent,
                filename=config.save_path.stem,
                monitor=None,
                save_top_k=1,
                every_n_epochs=1,
                enable_version_counter=False,
            ),
            LearningRateMonitor(logging_interval="epoch"),
        ]

    def _build_density_estimator_from_inference(self) -> nn.Module:
        if self.inference is None:
            raise ValueError("inference is None — call create_posterior() first.")
        assert self.dataset is not None

        # Use a large representative batch for accurate z-score statistics
        # 10 samples (the previous value) gives wildly inaccurate mean/std
        n_probe = min(100_000, len(self.dataset))
        sample_theta, sample_x = self.dataset[:n_probe]
        if self.x_is_mu:
            # Fit the z-scoring to data like the training batches: one seeded Poisson draw
            sample_x = torch.poisson(
                sample_x, generator=torch.Generator().manual_seed(0)
            )
        if self._detector_throws is not None:
            # The z-scoring (and any linear first layer) is fitted to this
            # batch, so it must see the data the network will be trained on
            sample_x = self._detector_throws(sample_x)
        net = cast(nn.Module, self.inference._build_neural_net(sample_theta, sample_x))
        # The 100k-row read sized the dataset's reusable buffers to 100k rows,
        # and they only ever grow. Left attached they would be forked into
        # every DataLoader worker for the rest of training.
        self.dataset.release_buffers()
        return net

    def _build_trainer(self, config: TrainingConfig) -> lightning.Trainer:
        """Construct a Lightning Trainer from *config*."""
        acc, _strat = select_accelerator_and_strategy(use_model_parallel=False)
        tb_logger = (
            TensorBoardLogger(save_dir=str(config.tensorboard_dir))
            if config.tensorboard_dir
            else True
        )
        return lightning.Trainer(
            max_epochs=config.max_epochs,
            callbacks=self._build_callbacks(config),
            logger=tb_logger,
            precision="bf16-mixed" if config.use_amp else "32-true",
            gradient_clip_val=20.0,
            enable_progress_bar=config.show_progress,
            log_every_n_steps=50,
            strategy="auto",
            # BlockShuffleSampler already gives each rank a disjoint,
            # equal-length share. Letting Lightning swap in a DistributedSampler
            # would replace it and put us back on row-granular shuffling.
            use_distributed_sampler=False,
            accelerator=acc,
            devices="auto",
            num_nodes=int(os.environ.get("SLURM_NNODES", 1)),
            num_sanity_val_steps=0,
        )

    def sample_posterior_chunked(
        self,
        num_samples_per_x: int,
        x: list[float] | np.ndarray,
        chunk_size: int = 500,
        show_chunk_progress: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        """
        Draw `num_samples_per_x` posterior sample(s) for each row of `x`,
        processing `chunk_size` observations at a time so the rejection
        sampler's internal (max_sampling_batch_size x n_conditions) broadcast
        stays bounded regardless of how large `x` or `num_samples_per_x` are.

        :returns: Tensor of shape ``(n_observations, num_samples_per_x, theta_dim)``,
            or ``(n_observations, theta_dim)`` if ``num_samples_per_x == 1``.
        """
        x_arr = np.asarray(x)
        n_obs = x_arr.shape[0]
        kwargs.setdefault("show_progress_bars", False)

        chunk_iter = range(0, n_obs, chunk_size)
        if show_chunk_progress:
            chunk_iter = tqdm(
                chunk_iter,
                desc=f"Sampling posterior in chunks of {chunk_size}",
                total=(n_obs + chunk_size - 1) // chunk_size,
            )

        chunks = []
        for start in chunk_iter:
            end = min(start + chunk_size, n_obs)
            x_chunk = x_arr[start:end]
            samples_chunk = self.sample_posterior(
                num_samples_per_x, x=x_chunk, **kwargs
            ).cpu()
            # shape (num_samples_per_x, chunk_len, theta_dim)
            chunks.append(samples_chunk)
            if self.device_handler.device == "cuda":
                torch.cuda.empty_cache()

        # Reassemble the full observation axis (was split across chunks on dim=1)
        samples = torch.cat(chunks, dim=1)  # (num_samples_per_x, n_obs, theta_dim)

        # (n_obs, num_samples_per_x, theta_dim) is the more natural layout —
        # matches thetas/xs indexing by observation.
        samples = samples.permute(1, 0, 2)

        if num_samples_per_x == 1:
            samples = samples.squeeze(1)  # (n_obs, theta_dim), for LC2ST-style calls

        return samples
