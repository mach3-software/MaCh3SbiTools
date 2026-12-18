"""The trained flow as a surrogate posterior: exact ``log q(theta | x)``, its gradient, and draws."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import torch
from sbi.neural_nets.estimators import ConditionalDensityEstimator

from mach3sbitools.inference import InferenceHandler


class FlowSurrogate:
    """
    ``q(theta | x)`` from a trained checkpoint, at one fixed observation.

    Density evaluation is a single pass through the flow; drawing inverts it one dimension at a time and is
    far slower, so samplers that need many evaluations should use :meth:`log_q_and_grad`.
    """

    def __init__(self, prior_path: Path, checkpoint: Path, x: np.ndarray):
        self.handler = InferenceHandler(Path(prior_path))
        self.handler.load_posterior(Path(checkpoint))
        est = self.handler._density_estimator
        assert est is not None  # narrowed here so self.est is never Optional
        # The handler types it as a plain nn.Module; every model it builds is an sbi density estimator.
        self.est = cast(ConditionalDensityEstimator, est.cpu().eval())
        self.prior = self.handler.prior
        self.names = [str(n) for n in self.prior.prior_data.parameter_names]
        self.dim = len(self.names)
        self.x = torch.as_tensor(np.asarray(x), dtype=torch.float32)[None]
        support = self.prior.support.base_constraint
        self.lower = support.lower_bound.detach().cpu().numpy().astype(np.float64)
        self.upper = support.upper_bound.detach().cpu().numpy().astype(np.float64)

    def inside(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        ok: np.ndarray = np.all(
            (theta >= self.lower) & (theta <= self.upper), axis=-1
        ) & np.all(np.isfinite(theta), -1)
        return ok

    def log_q(self, theta: np.ndarray, batch: int = 4096) -> np.ndarray:
        """``log q`` for a batch of points (``-inf`` outside the prior support)."""
        theta = np.atleast_2d(np.asarray(theta, dtype=np.float32))
        out = np.full(len(theta), -np.inf)
        ok = self.inside(theta)
        idx = np.flatnonzero(ok)
        with torch.no_grad():
            for i in range(0, len(idx), batch):
                j = idx[i : i + batch]
                t = torch.as_tensor(theta[j])[None]
                out[j] = (
                    self.est.log_prob(t, condition=self.x).reshape(-1).double().numpy()
                )
        out[~np.isfinite(out)] = -np.inf
        return out

    def log_q_and_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        """``log q`` and its gradient at one point; ``(-inf, nan)`` outside the support."""
        theta = np.asarray(theta, dtype=np.float64)
        if not self.inside(theta)[0]:
            return -np.inf, np.full(self.dim, np.nan)
        t = torch.as_tensor(theta, dtype=torch.float32)[None, None].requires_grad_(True)
        lp = self.est.log_prob(t, condition=self.x).sum()
        (g,) = torch.autograd.grad(lp, t)
        v = float(lp)
        if not np.isfinite(v):
            return -np.inf, np.full(self.dim, np.nan)
        return v, g.reshape(-1).double().numpy()

    def sample(self, n: int, batch: int = 1000) -> np.ndarray:
        """Independent draws from ``q`` (outside-support draws dropped, so possibly fewer than ``n``)."""
        parts = []
        with torch.no_grad():
            for i in range(0, n, batch):
                b = min(batch, n - i)
                parts.append(
                    self.est.sample((b,), condition=self.x)
                    .reshape(b, -1)
                    .double()
                    .numpy()
                )
        s = np.concatenate(parts)
        kept: np.ndarray = s[self.inside(s)]
        return kept

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        """The SBI prior's log density (the prior ``q`` was trained under)."""
        t = torch.as_tensor(np.atleast_2d(theta), dtype=torch.float32)
        with torch.no_grad():
            return self.prior.log_prob(t).double().cpu().numpy().reshape(-1)
