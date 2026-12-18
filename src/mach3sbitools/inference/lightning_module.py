"""
PyTorch Lightning module for SBI density estimator training.
"""

import math
import time
from typing import cast

import lightning as L
import torch
from sbi.neural_nets.estimators.base import ConditionalEstimator
from torch.distributed._composable.fsdp import fully_shard
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
)

from mach3sbitools.data_processors import CompressorBase, DetectorThrows
from mach3sbitools.utils import PosteriorConfig, TrainingConfig, get_logger

logger = get_logger()

_EXPENSIVE_LOG_EVERY_N_EPOCHS = 10

# torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)


def cosine_lr_factor(
    cosine_epochs: int | None, warmup_epochs: int = 0, min_lr_ratio: float = 0.01
):
    """
    Learning-rate multiplier per epoch: linear warmup from ``1/(warmup+1)``
    to 1, then a cosine down to ``min_lr_ratio`` at ``cosine_epochs``, then
    flat. (torch's CosineAnnealingLR would rise again after its period.)
    """
    if cosine_epochs is None or cosine_epochs <= warmup_epochs:
        raise ValueError(
            "The cosine schedule needs cosine_epochs greater than warmup_epochs "
            f"(got cosine_epochs={cosine_epochs}, warmup_epochs={warmup_epochs})"
        )
    if not 0 <= min_lr_ratio <= 1:
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")
    span = cosine_epochs - warmup_epochs

    def factor(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / (warmup_epochs + 1)
        t = min(epoch - warmup_epochs, span) / span
        return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t))

    return factor


class SBILightningModule(L.LightningModule):
    """
    Lightning wrapper for an ``sbi`` density estimator.

    Handles the training and validation steps, EMA-smoothed validation loss
    tracking, and the learning rate scheduler.

    Metrics logged to TensorBoard
    ------------------------------
    Every epoch:
        train/loss, train/loss_std          — training loss mean and spread
        val/loss, val/loss_std              — validation loss mean and spread
        val/ema_loss                        — EMA-smoothed validation loss
        diagnostics/train_val_gap           — overfitting signal
        diagnostics/loss_improvement        — absolute epoch-on-epoch improvement
        diagnostics/relative_improvement    — scale-independent convergence signal
        diagnostics/ema_stability           — EMA bounce (high = LR too large)
        perf/samples_per_sec                — training throughput
        perf/epoch_time_sec                 — wall-clock epoch time
        perf/steps_per_epoch                — batches processed
        perf/effective_batch_size           — batch_size x world_size
        optim/lr_group_N                    — current learning rate(s)
        gpu/allocated_mb                    — VRAM allocated
        gpu/reserved_mb                     — VRAM reserved
        gpu/memory_pressure                 — fraction of total VRAM used

    Every ``_EXPENSIVE_LOG_EVERY_N_EPOCHS`` epochs:
        train/grad_norm                     — global gradient norm
        train/param_norm                    — global parameter norm
        grad_norms/<layer>                  — per-layer gradient norms
        weights/<layer>/std                 — per-layer weight standard deviation
        weights/<layer>/max_abs             — per-layer maximum absolute weight
        diagnostics/ema_clipped             — validation epochs clipped as spikes before entering the EMA
    """

    # Largest step (nats) above the current EMA that one validation epoch may feed into it, see
    # on_validation_epoch_end. Bigger jumps are spikes; 1% of |EMA| is used when larger.
    EMA_CLIP: float = 10.0

    def __init__(
        self,
        density_estimator: ConditionalEstimator,
        config: TrainingConfig,
        model_config: PosteriorConfig | None = None,
        x_compressor: CompressorBase | None = None,
        theta_compressor: CompressorBase | None = None,
        detector_throws: DetectorThrows | None = None,
    ):
        """
        :param density_estimator: The ``sbi`` density estimator to train.
        :param config: Training loop hyperparameters.
        :param model_config: Architecture config embedded in every checkpoint.
        :param detector_throws: If given, every training and validation batch
            has its x thrown, ``x -> x (1 + delta)``, before the loss.
        """
        super().__init__()
        self.model = density_estimator
        self.loss_fn = density_estimator.loss
        self.config = config
        self.model_config = model_config
        # Needed for scheduling
        self.lr = config.learning_rate
        # The compressors are persisted as plain state dicts in
        # on_save_checkpoint. Letting save_hyperparameters also stash the live
        # objects puts arbitrary classes in the checkpoint, which
        # torch.load(weights_only=True) -- Lightning's default on resume --
        # refuses to unpickle, so resuming a compressed run would fail.
        self.save_hyperparameters(
            ignore=[
                "density_estimator",
                "x_compressor",
                "theta_compressor",
                "detector_throws",
            ]
        )

        # EMA state
        self.ema_val_loss: float = float("inf")
        self._ema_clipped: int = (
            0  # validation epochs clipped as spikes, see on_validation_epoch_end
        )

        # Diagnostics state
        self._prev_val_loss: float = float("inf")
        self._prev_ema_loss: float = float("inf")

        # Throughput state
        self._epoch_start_time: float = 0.0
        self._train_samples_seen: int = 0

        # Reset each epoch; see on_before_optimizer_step.
        self._grad_norms_logged_this_epoch: bool = False

        self._x_compressor = x_compressor
        self._theta_compressor = theta_compressor
        if detector_throws is not None and x_compressor is not None:
            raise ValueError(
                "Detector throws act on the binned x, but x is compressed before "
                "it reaches the module. Use one or the other."
            )
        # A submodule, so its (non-persistent) Cholesky factor follows the
        # module to the GPU
        self.detector_throws = detector_throws

    def _throw(
        self, x: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """
        Turn a batch's stored x into training data: ``x ~ Poisson(mu)`` when the
        dataset stores noise-free mu (``config.poisson_noise``), then detector
        throws, if configured. A no-op for stored x without throws.
        """
        if getattr(self.config, "poisson_noise", False):
            if x.device.type == "mps":
                # No Poisson sampler on MPS: draw on the CPU (the generator is a CPU one there)
                x = torch.poisson(x.cpu(), generator=generator).to(x.device)
            else:
                x = torch.poisson(x, generator=generator)
        if self.detector_throws is None:
            return x
        return cast(torch.Tensor, self.detector_throws(x, generator))

    def _val_generator(self, x: torch.Tensor, batch_idx: int) -> torch.Generator | None:
        """
        A seeded generator for one validation batch when noise is drawn here,
        so the validation set is the same every epoch (the validation loader is
        not shuffled, so batch ``batch_idx`` on a rank always holds the same rows).
        """
        if not getattr(self.config, "poisson_noise", False):
            return None
        # MPS draws its Poisson noise on the CPU (see _throw), so seed a CPU generator there
        g = torch.Generator(device="cpu" if x.device.type == "mps" else x.device)
        g.manual_seed(
            1_000_003 * (self.config.shuffle_seed + 1)
            + 7_919 * self.global_rank
            + batch_idx
        )
        return g

    # ── Forward ───────────────────────────────────────────────────────────────
    def configure_model(self) -> None:
        """Apply FSDP2 sharding for ModelParallelStrategy."""
        if self.device_mesh is None:
            return  # not using ModelParallelStrategy — nothing to do

        # Shard leaf modules first, then the top-level model.
        # Adjust the module types below to match your density estimator's
        # actual submodules (e.g. its flow transform blocks / MLPs).
        for module in self.model.modules():
            if isinstance(module, (torch.nn.Linear,)):
                fully_shard(module, mesh=self.device_mesh)

        fully_shard(self.model, mesh=self.device_mesh)

    def forward(self, theta: torch.Tensor, x: torch.Tensor):
        """
        Forward pass — delegates to the density estimator's loss method.

        :param theta: Parameter tensor of shape ``(batch_size, n_params)``.
        :param x: Observable tensor of shape ``(batch_size, n_bins)``.
        :returns: Per-sample loss tensor of shape ``(batch_size,)``.
        """
        return self.model.loss(theta, x)

    # ── Training ──────────────────────────────────────────────────────────────

    def on_train_epoch_start(self) -> None:
        """Record epoch start time and reset sample counter."""
        self._epoch_start_time = time.perf_counter()
        self._train_samples_seen = 0
        self._grad_norms_logged_this_epoch = False

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        """
        Compute and log the training loss for one batch.

        :param batch: Tuple of ``(theta, x)`` tensors.
        :param batch_idx: Index of the current batch.
        :returns: Scalar mean loss.
        """
        theta, x = batch
        # loss_fn, not model.loss: _fit() may have replaced it with a
        # torch.compile'd version, which model.loss would bypass.
        loss_per_sample = self.loss_fn(theta, self._throw(x))
        loss = loss_per_sample.mean()

        self._train_samples_seen += theta.shape[0]

        # sync_dist on a per-step log is a collective on every step. The
        # epoch-level aggregate below is reduced once instead; the per-step
        # trace stays rank-local, which is all it is used for.
        self.log(
            "train/loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=False,
        )
        self.log(
            "train/loss_std",
            loss_per_sample.std(),
            on_step=True,
            on_epoch=False,
            sync_dist=False,
        )
        return loss

    def on_train_epoch_end(self) -> None:
        elapsed = time.perf_counter() - self._epoch_start_time
        do_expensive = self.current_epoch % _EXPENSIVE_LOG_EVERY_N_EPOCHS == 0

        # ── Throughput ────────────────────────────────────────────────────
        self.log(
            "perf/samples_per_sec",
            self._train_samples_seen / max(elapsed, 1e-6),
            sync_dist=True,
        )
        self.log("perf/epoch_time_sec", elapsed, sync_dist=True)
        self.log(
            "perf/steps_per_epoch",
            float(self._train_samples_seen) / self.config.batch_size,
            sync_dist=True,
        )
        self.log(
            "perf/effective_batch_size",
            float(self.config.batch_size * self.trainer.world_size),
            sync_dist=True,
        )

        # ── Learning rate ─────────────────────────────────────────────────
        for i, pg in enumerate(self.optimizers().param_groups):  # type: ignore
            self.log(f"optim/lr_group_{i}", pg["lr"], sync_dist=True)

        # ── GPU memory ────────────────────────────────────────────────────
        if torch.cuda.is_available() and self.device.type == "cuda":
            allocated = torch.cuda.memory_allocated() / 1024**2
            reserved = torch.cuda.memory_reserved() / 1024**2
            total = torch.cuda.get_device_properties(self.device).total_memory / 1024**2
            self.log("gpu/allocated_mb", allocated, sync_dist=True)
            self.log("gpu/reserved_mb", reserved, sync_dist=True)
            self.log("gpu/memory_pressure", allocated / total, sync_dist=True)

        # ── Expensive: weight statistics ──────────────────────────────────
        if do_expensive and self.trainer.is_global_zero:
            total_param_norm_sq = 0.0
            for name, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                # REMOVED logger_kwargs
                self.log(f"weights/{name}/std", p.data.std(), sync_dist=False)
                self.log(f"weights/{name}/max_abs", p.data.abs().max(), sync_dist=False)
                total_param_norm_sq += p.data.norm(2).item() ** 2
            self.log("train/param_norm", total_param_norm_sq**0.5, sync_dist=False)

    def on_before_optimizer_step(self, optimizer) -> None:
        # Every .item() below is a blocking GPU->CPU sync, and there is one
        # per parameter tensor. Running that on every step drains the
        # pipeline hundreds of times per step and dominates wall time once
        # the batch size is small enough to give a high step count -- so
        # sample it once per epoch rather than once per step.
        if (
            self.current_epoch % _EXPENSIVE_LOG_EVERY_N_EPOCHS != 0
            or self._grad_norms_logged_this_epoch
            or not self.trainer.is_global_zero
        ):
            return

        self._grad_norms_logged_this_epoch = True

        total_grad_norm_sq = 0.0
        for name, p in self.model.named_parameters():
            if not p.requires_grad or p.grad is None:
                continue
            layer_grad_norm = p.grad.data.norm(2).item()
            total_grad_norm_sq += layer_grad_norm**2
            # REMOVED logger_kwargs
            self.log(f"grad_norms/{name}", layer_grad_norm, sync_dist=False)

        self.log("train/grad_norm", total_grad_norm_sq**0.5, sync_dist=False)

    # ── Validation ────────────────────────────────────────────────────────────

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        """
        Compute and log the validation loss for one batch.

        :param batch: Tuple of ``(theta, x)`` tensors.
        :param batch_idx: Index of the current batch.
        :returns: Scalar mean loss.
        """
        theta, x = batch
        loss_per_sample = self.loss_fn(
            theta, self._throw(x, self._val_generator(x, batch_idx))
        )
        loss = loss_per_sample.mean()

        self.log(
            "val/loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log(
            "val/loss_std",
            loss_per_sample.std(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        return loss

    def on_validation_epoch_end(self) -> None:
        """
        Update EMA loss and log convergence diagnostics.
        """
        val_loss = float(self.trainer.callback_metrics.get("val/loss", float("inf")))

        # ── EMA update ────────────────────────────────────────────────────
        # The plateau scheduler watches this EMA, so one bad validation epoch must not poison it. 18 Dec 2026:
        # single-epoch spikes of 1e9-1e14 early in training (the raw loss recovered the next epoch) lifted the EMA
        # to ~1e11, and at ema_alpha 0.005 it stayed above its pre-spike best for 13k-23k optimiser steps, so the
        # scheduler halved the LR on a timer (11 halvings) while the model was improving fast. So the value fed in
        # is clipped to at most EMA_CLIP nats (or 1% of |EMA|) above the current EMA; non-finite counts as a spike.
        # A real, lasting regression still pulls the EMA up, just more slowly. The raw val/loss is untouched.
        if self.ema_val_loss == float("inf"):
            if math.isfinite(val_loss):
                self.ema_val_loss = val_loss
        else:
            cap = self.ema_val_loss + max(self.EMA_CLIP, 0.01 * abs(self.ema_val_loss))
            fed = val_loss if math.isfinite(val_loss) else cap
            if fed > cap:
                fed = cap
            if fed != val_loss:
                self._ema_clipped += 1
                logger.warning(
                    f"val/loss {val_loss:.6g} at epoch {self.current_epoch} is a spike above the EMA "
                    f"{self.ema_val_loss:.6g}; fed to the EMA as {fed:.6g} ({self._ema_clipped} clipped so far)"
                )
            self.ema_val_loss = (
                self.config.ema_alpha * fed
                + (1 - self.config.ema_alpha) * self.ema_val_loss
            )
        self.log("val/ema_loss", self.ema_val_loss, sync_dist=True, prog_bar=True)
        self.log("diagnostics/ema_clipped", float(self._ema_clipped), sync_dist=True)

        # ── EMA stability — large value means LR is too high ──────────────
        if self._prev_ema_loss != float("inf"):
            self.log(
                "diagnostics/ema_stability",
                abs(self.ema_val_loss - self._prev_ema_loss),
                sync_dist=True,
            )
        self._prev_ema_loss = self.ema_val_loss

        # ── Train / val gap — widening gap means overfitting ──────────────
        train_loss = self.trainer.callback_metrics.get("train/loss_epoch", float("inf"))
        if train_loss != float("inf"):
            self.log(
                "diagnostics/train_val_gap",
                val_loss - float(train_loss),
                sync_dist=True,
            )

        # ── Loss improvement ──────────────────────────────────────────────
        if self._prev_val_loss != float("inf"):
            improvement = self._prev_val_loss - val_loss
            self.log("diagnostics/loss_improvement", improvement, sync_dist=True)
            self.log(
                "diagnostics/relative_improvement",
                improvement / (abs(self._prev_val_loss) + 1e-8),
                sync_dist=True,
            )
        self._prev_val_loss = val_loss

    # ── Optimiser ─────────────────────────────────────────────────────────────

    def configure_optimizers(self):
        """Adam with ReduceLROnPlateau on ``val/ema_loss``, or a warmup + cosine schedule."""
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=1e-5,
        )
        # getattr: TrainingConfigs pickled before these fields existed
        schedule = getattr(self.config, "lr_schedule", "plateau")
        if schedule == "cosine":
            factor = cosine_lr_factor(
                cosine_epochs=self.config.cosine_epochs,
                warmup_epochs=getattr(self.config, "warmup_epochs", 0),
                min_lr_ratio=getattr(self.config, "min_lr_ratio", 0.01),
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, factor),
                    "interval": "epoch",
                },
            }
        if schedule != "plateau":
            raise ValueError(
                f"Unknown lr_schedule {schedule!r}: use 'plateau' or 'cosine'"
            )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            patience=self.config.scheduler_patience,
            factor=0.5,
            min_lr=1e-8,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/ema_loss",
            },
        }

    # ── Checkpoint ────────────────────────────────────────────────────────────
    def on_save_checkpoint(self, checkpoint: dict) -> None:
        """Embed model weights, architecture config, and epoch into checkpoint."""
        options = StateDictOptions(full_state_dict=True, cpu_offload=True)
        checkpoint["model_state"] = get_model_state_dict(self.model, options=options)
        checkpoint["model_config"] = self.model_config
        checkpoint["epoch"] = self.current_epoch

        checkpoint["ema_val_loss"] = self.ema_val_loss
        checkpoint["prev_val_loss"] = self._prev_val_loss
        checkpoint["prev_ema_loss"] = self._prev_ema_loss
        checkpoint["ema_clipped"] = self._ema_clipped

        # Lets us load everything from a single checkpoint
        checkpoint["theta_dim"] = self.model.input_shape[0]
        checkpoint["theta_compressor"] = (
            self._theta_compressor.state_dict() if self._theta_compressor else None
        )

        checkpoint["x_dim"] = self.model.condition_shape[0]
        checkpoint["x_compressor"] = (
            self._x_compressor.state_dict() if self._x_compressor else None
        )

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Restore EMA/diagnostics state saved by on_save_checkpoint."""
        if "ema_val_loss" not in checkpoint:
            logger.warning("Checkpoint predates EMA-state saving; cold-starting EMA.")
        self.ema_val_loss = checkpoint.get("ema_val_loss", float("inf"))
        self._prev_val_loss = checkpoint.get("prev_val_loss", float("inf"))
        self._prev_ema_loss = checkpoint.get("prev_ema_loss", float("inf"))
        self._ema_clipped = checkpoint.get("ema_clipped", 0)
