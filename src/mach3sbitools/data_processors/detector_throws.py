"""
Detector-systematics throws on the binned observable.

A fractional covariance ``V`` over the x bins (for example a near-detector
detector-systematics matrix) describes correlated, multiplicative bin
shifts. A throw draws ``delta ~ N(0, V)`` and scales every bin by
``(1 + delta)``, clamped at zero.

Two places use it:

* :class:`~mach3sbitools.simulator.Simulator` throws before the Poisson draw,
  ``x ~ Poisson(mu (1 + delta))``, for new simulations.
* Training throws on stored simulations, ``x -> x (1 + delta)``, with a fresh
  ``delta`` every batch. For ``x ~ Poisson(mu)`` this has mean ``mu`` and
  variance ``mu + mu^2 V_ii + mu V_ii``, against ``mu + mu^2 V_ii`` for a
  throw before the Poisson draw. The extra ``mu V_ii`` is negligible next to
  ``mu`` whenever ``V_ii`` is small, so stored simulations can be given
  detector systematics without simulating again.

The network then learns the posterior marginalised over the detector
systematics, exactly as it marginalises over any simulator parameter that is
left out of theta.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn


def load_frac_cov(path: Path) -> Tensor:
    """Load a square fractional covariance from ``.npy`` or ``.pt``."""
    path = Path(path)
    if path.suffix == ".npy":
        cov = torch.as_tensor(np.load(path), dtype=torch.float64)
    elif path.suffix in (".pt", ".pth"):
        cov = torch.as_tensor(torch.load(path, weights_only=True), dtype=torch.float64)
    else:
        raise ValueError(f"Unsupported covariance file {path}: use .npy or .pt")
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"Covariance in {path} has shape {tuple(cov.shape)}")
    return cov


def _cholesky_psd(cov: Tensor) -> Tensor:
    """Cholesky factor of a symmetric matrix, clipping negative eigenvalues.

    Covariances read from files are often positive semi-definite only to
    rounding, or have empty bins with zero variance.
    """
    cov = 0.5 * (cov + cov.T)
    w, v = torch.linalg.eigh(cov)
    scale = float(w.abs().max()) if w.numel() else 1.0
    w = w.clamp_min(1e-12 * scale)
    return cast(Tensor, torch.linalg.cholesky((v * w) @ v.T))


class DetectorThrows(nn.Module):
    """
    Multiplicative correlated throws ``x -> x * clamp(1 + delta, 0)``,
    ``delta ~ N(0, V)``.

    :param frac_cov: Fractional covariance ``V`` over the full x bins.
    :param column_mask: Boolean mask of the x bins kept by an x-bin
        selection (``TrainingDataset``'s ``x_bin_range``). The throws for the
        kept bins are the marginal of the full throw, so ``V`` is cut to the
        kept rows and columns.
    """

    tril: Tensor

    def __init__(self, frac_cov: Tensor, column_mask: Tensor | None = None):
        super().__init__()
        cov = torch.as_tensor(frac_cov, dtype=torch.float64)
        if column_mask is not None:
            mask = torch.as_tensor(column_mask, dtype=torch.bool)
            if mask.numel() != cov.shape[0]:
                raise ValueError(
                    f"column mask has {mask.numel()} entries, covariance is "
                    f"{cov.shape[0]} x {cov.shape[0]}"
                )
            cov = cov[mask][:, mask]
        # Not persistent: it comes from the file named in the training config,
        # and checkpoints trained without throws must still load into a
        # module that has them (and the other way round).
        self.register_buffer("tril", _cholesky_psd(cov).float(), persistent=False)

    @classmethod
    def from_file(cls, path: Path, column_mask: Tensor | None = None) -> DetectorThrows:
        return cls(load_frac_cov(path), column_mask)

    @property
    def n_bins(self) -> int:
        return int(self.tril.shape[0])

    def scale_factors(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """``n`` draws of ``clamp(1 + delta, 0)``, shape ``(n, n_bins)``."""
        # Draw on the generator's device (a CPU generator may drive throws on
        # MPS, which has no Poisson sampler and so seeds on the CPU), then move
        z = torch.randn(
            n,
            self.n_bins,
            generator=generator,
            device=generator.device if generator is not None else self.tril.device,
            dtype=self.tril.dtype,
        ).to(self.tril.device)
        return (1 + z @ self.tril.T).clamp_min(0)

    def forward(self, x: Tensor, generator: torch.Generator | None = None) -> Tensor:
        if x.shape[-1] != self.n_bins:
            raise ValueError(
                f"x has {x.shape[-1]} bins but the detector covariance has "
                f"{self.n_bins}. If x was cut with --select_x_bins, the "
                "covariance must cover the full, uncut x."
            )
        flat = x.reshape(-1, x.shape[-1])
        f = self.scale_factors(len(flat), generator).to(flat.dtype)
        return (flat * f).reshape(x.shape)
