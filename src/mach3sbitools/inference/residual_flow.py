"""
Zuko flows with an x transform and a conditional linear-Gaussian first layer.

For the DUNE ND posterior a plain linear-Gaussian model, theta ~ N(A f(x) + b, S)
with f(x) = log(1 + x), beats a zuko MAF trained for days on held-out loss. So
the flow is given that model as its first layer and only has to learn what it
misses: after it, a perfectly linear-Gaussian posterior is a standard normal,
which is what the flow's base distribution already is. The density stays
exact.

The flow sees, in order:

1. ``theta_transform="logit"``: parameters that x barely constrains mapped
   from their prior interval to R by a logit; then every parameter z-scored.
   Otherwise theta is only z-scored, as before.

   Only barely constrained parameters, because those are the ones whose
   posterior reaches the prior bounds, where an unbounded flow leaks
   probability outside the prior. For a well constrained one the posterior
   is narrow but can sit anywhere in the box, and the logit stretches it by
   an amount that depends on where: a global linear-Gaussian fit then does
   badly. On dune_nd the held-out linear-Gaussian loss is 13.11 with no
   logit, 20.32 with a logit on all 55 parameters and 12.97 with one on the
   7 whose residual spread is over 0.9 of their prior spread (the default
   ``logit_min_ratio``). The ratio is measured on the build batch, by the
   same linear fit, and the choice is stored in the checkpoint.

   A parameter with a hard physical bound and a prior that is largest at
   it (a [0, 1] fraction with a half-Gaussian prior, say) also gets the
   logit, however well x constrains it: its posterior often sits against
   the bound, which an unbounded flow can only approach smoothly, so it
   spills probability past the bound and leaves too little at the edge.
   On dune_nd that left ThetaDelta2NPi, CCQEPauliSupViaKF and the 2p2h
   parameters with a third to a half of the MCMC's mass near 0. Such a
   parameter is one whose build-batch theta (prior draws) puts over
   ``logit_edge_mass`` within 5% of the range from either bound; a prior
   truncated far out in its tails, at 3-4 sigma, puts almost none there.

   (sbi's own ``transform_to_unconstrained`` keeps the bounds in a plain
   torch transform that never moves to the GPU with the model, so it is not
   used.)
2. ``linear_residual=True``: u = L^-1 (theta' - A c - b), where c is the
   embedded x and L the Cholesky factor of the residual covariance. A, b and
   L are least-squares fits on the batch the estimator is built from, stored
   as buffers so checkpoints restore them.
3. The zuko flow layers, conditioned on c. With ``linear_residual`` their
   output layers start at zero, so each is the identity and the untrained
   model is exactly the linear-Gaussian fit.

c is ``x_transform`` applied to x ("log1p" or "none"), then z-scored per bin.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
from sbi.neural_nets import posterior_nn
from torch import Tensor, nn
from torch.distributions import Distribution, Transform, constraints
from zuko.lazy import Flow, LazyComposedTransform, LazyTransform, UnconditionalTransform

from mach3sbitools.utils import get_logger

logger = get_logger()

#: Ridge added to the residual covariance, relative to its mean diagonal.
#: Keeps the Cholesky factor defined when a parameter is fully determined by x.
_COV_RIDGE = 1e-6


class XEmbedding(nn.Module):
    """Optional log(1 + x), then a per-bin z-score fitted on a batch."""

    def __init__(self, batch_x: Tensor, x_transform: str) -> None:
        super().__init__()
        if x_transform not in ("none", "log1p"):
            raise ValueError(
                f"x_transform must be 'none' or 'log1p', got {x_transform!r}"
            )
        self.x_transform = x_transform
        f = self._transform(batch_x)
        std = f.std(0)
        # Constant bins (and the all-zero batch a checkpoint is loaded with)
        std = torch.where(std > 0, std, torch.ones_like(std))
        # Frozen parameters rather than buffers: sbi finds an embedding net's
        # device from its first parameter, and fails on a module with none
        self.mean = nn.Parameter(f.mean(0), requires_grad=False)
        self.std = nn.Parameter(std, requires_grad=False)

    def _transform(self, x: Tensor) -> Tensor:
        if self.x_transform == "log1p":
            # Counts are non-negative; clamp guards against round-off below zero
            return torch.log1p(x.clamp_min(0))
        return x

    def forward(self, x: Tensor) -> Tensor:
        return cast(Tensor, (self._transform(x) - self.mean) / self.std)


#: Theta is kept this far (as a fraction of its interval) inside its bounds,
#: so a value sitting exactly on a bound maps to a large finite number
_BOUND_EPS = 1e-6


class _BoxLogit(Transform):
    """
    z = (logit((theta - lo) / (hi - lo)) - mean) / std where the bounds are
    finite, (theta - mean) / std elsewhere.
    """

    domain = constraints.independent(constraints.real, 1)
    codomain = constraints.independent(constraints.real, 1)
    bijective = True

    def __init__(
        self, lo: Tensor, width: Tensor, bounded: Tensor, mean: Tensor, std: Tensor
    ):
        super().__init__(cache_size=0)
        self.lo, self.width, self.bounded = lo, width, bounded.bool()
        self.mean, self.std = mean, std

    def _unit(self, theta: Tensor) -> Tensor:
        return ((theta - self.lo) / self.width).clamp(_BOUND_EPS, 1 - _BOUND_EPS)

    def _call(self, theta: Tensor) -> Tensor:
        u = self._unit(theta)
        v = torch.where(self.bounded, torch.log(u) - torch.log1p(-u), theta)
        return (v - self.mean) / self.std

    def _inverse(self, z: Tensor) -> Tensor:
        v = z * self.std + self.mean
        return torch.where(self.bounded, self.lo + self.width * torch.sigmoid(v), v)

    def log_abs_det_jacobian(self, theta: Tensor, z: Tensor) -> Tensor:
        u = self._unit(theta)
        # d logit(u)/d theta = 1 / (width u (1 - u))
        ladj_bounded = -torch.log(self.width) - torch.log(u) - torch.log1p(-u)
        ladj = torch.where(self.bounded, ladj_bounded, torch.zeros_like(u))
        return (ladj - torch.log(self.std)).sum(-1)


def _linear_fit(y: Tensor, c: Tensor) -> tuple[Tensor, Tensor]:
    """
    Least-squares y ~ c @ weight + bias, as (weight, bias), in double on the CPU.

    Constant x bins give all-zero columns of c, so the design is rank
    deficient. torch's default driver (gelsy) then returns a badly wrong
    solution -- on dune_nd it put 42 parameters' residual spread over 0.9 of
    their prior spread where the true count is 7 -- so the zero columns are
    dropped and the SVD driver used. Their weights are zero.
    """
    y, c = y.double().cpu(), c.double().cpu()
    keep = c.abs().amax(0) > 0
    design = torch.cat([c[:, keep], torch.ones(len(c), 1, dtype=c.dtype)], dim=1)
    coef = torch.linalg.lstsq(design, y, driver="gelsd").solution
    weight = torch.zeros(c.shape[-1], y.shape[-1], dtype=y.dtype)
    weight[keep] = coef[:-1]
    return weight, coef[-1]


def _residual_ratio(theta: Tensor, c: Tensor) -> Tensor:
    """Per parameter, residual spread of a linear fit on c over the spread of theta."""
    weight, bias = _linear_fit(theta, c)
    theta, c = theta.double().cpu(), c.double().cpu()
    spread = theta.std(0)
    ratio = (theta - c @ weight - bias).std(0) / torch.where(spread > 0, spread, 1)
    return torch.where(torch.isfinite(ratio), ratio, torch.ones_like(ratio)).float()


_EDGE_FRACTION = 0.05  # "near a bound": within this fraction of the range


def _edge_mass(theta: Tensor, lo: Tensor, hi: Tensor) -> Tensor:
    """Per parameter, the larger fraction of *theta* within 5% of the range of either bound."""
    near = _EDGE_FRACTION * (hi - lo)
    at_lo = (theta <= lo + near).float().mean(0)
    at_hi = (theta >= hi - near).float().mean(0)
    return torch.maximum(at_lo, at_hi)


def _box_logit_layer(
    prior: Distribution,
    batch_theta: Tensor,
    c: Tensor,
    min_ratio: float,
    edge_mass: float = 0.0,
) -> LazyTransform:
    """
    The logit-and-z-score first layer, with every tensor a buffer.

    The logit applies to parameters with finite bounds whose residual spread
    after a linear fit on *c* is over *min_ratio* of their spread, or whose
    prior (the build batch) puts over *edge_mass* near a bound. ``edge_mass``
    0 turns the second test off.
    """
    support: Any = prior.support
    base: Any = getattr(support, "base_constraint", support)
    n = batch_theta.shape[-1]
    # The prior may live on the GPU; the layer is built on the CPU like the
    # rest of the estimator, and Lightning moves its buffers afterwards
    lo = torch.as_tensor(base.lower_bound, dtype=torch.float32).cpu().expand(n).clone()
    hi = torch.as_tensor(base.upper_bound, dtype=torch.float32).cpu().expand(n).clone()
    finite = torch.isfinite(lo) & torch.isfinite(hi)
    bounded = finite.clone()
    if len(batch_theta) > c.shape[-1] + 1:
        weak = _residual_ratio(batch_theta, c) > min_ratio
        if edge_mass > 0:
            safe_lo = torch.where(finite, lo, torch.zeros_like(lo))
            safe_hi = torch.where(finite, hi, torch.ones_like(hi))
            weak |= _edge_mass(batch_theta.float(), safe_lo, safe_hi) > edge_mass
        bounded &= weak
    lo = torch.where(bounded, lo, torch.zeros_like(lo))
    width = torch.where(bounded, hi - lo, torch.ones_like(hi))
    ones, zeros = torch.ones(n), torch.zeros(n)
    v = _BoxLogit(lo, width, bounded, zeros, ones)(batch_theta.float())
    mean, std = v.mean(0), v.std(0)
    ok = torch.isfinite(mean) & torch.isfinite(std) & (std > 0)
    mean = torch.where(ok, mean, zeros)
    std = torch.where(ok, std, ones)
    return UnconditionalTransform(
        _BoxLogit, lo, width, bounded.float(), mean, std, buffer=True
    )


class _TrilAffine(Transform):
    """z = L^-1 (x - loc), with a lower-triangular L shared across the batch."""

    domain = constraints.independent(constraints.real, 1)
    codomain = constraints.independent(constraints.real, 1)
    bijective = True

    def __init__(self, loc: Tensor, tril: Tensor, tril_inv: Tensor, log_det: Tensor):
        super().__init__(cache_size=0)
        self.loc = loc
        self.tril = tril
        self.tril_inv = tril_inv
        self.log_det = log_det  # log |det L|

    def _call(self, x: Tensor) -> Tensor:
        return (x - self.loc) @ self.tril_inv.T

    def _inverse(self, z: Tensor) -> Tensor:
        return self.loc + z @ self.tril.T

    def log_abs_det_jacobian(self, x: Tensor, z: Tensor) -> Tensor:
        return (-self.log_det).expand(x.shape[:-1])


class LinearResidual(LazyTransform):
    """
    Conditional whitening by a linear-Gaussian fit of u on the context c.

    Built from batches of u (theta after any earlier transform) and c (embedded
    x). A degenerate or non-finite batch -- the all-zero batch a checkpoint is
    loaded with, for instance -- gives the identity, which the stored buffers
    then overwrite.
    """

    def __init__(self, u: Tensor, c: Tensor) -> None:
        super().__init__()
        n_u, n_c = u.shape[-1], c.shape[-1]
        fit = self._fit(u.double().cpu(), c.double().cpu())
        if fit is None:
            fit = (
                torch.zeros(n_c, n_u, dtype=torch.double),
                torch.zeros(n_u, dtype=torch.double),
                torch.eye(n_u, dtype=torch.double),
            )
        weight, bias, tril = fit
        tril_inv = torch.linalg.inv(tril)
        self.register_buffer("weight", weight.float())
        self.register_buffer("bias", bias.float())
        self.register_buffer("tril", tril.float())
        self.register_buffer("tril_inv", tril_inv.float())
        self.register_buffer("log_det", torch.log(torch.diagonal(tril)).sum().float())

    @staticmethod
    def _fit(u: Tensor, c: Tensor) -> tuple[Tensor, Tensor, Tensor] | None:
        if (
            not (torch.isfinite(u).all() and torch.isfinite(c).all())
            or len(u) <= c.shape[-1] + 1
        ):
            return None
        weight, bias = _linear_fit(u, c)
        resid = u - c @ weight - bias
        cov = resid.T @ resid / len(resid)
        scale = torch.diagonal(cov).mean()
        if not torch.isfinite(scale) or scale <= 0:
            return None
        cov = cov + _COV_RIDGE * scale * torch.eye(len(cov), dtype=cov.dtype)
        tril, info = torch.linalg.cholesky_ex(cov)
        if info != 0:
            return None
        return weight, bias, tril

    def forward(self, c: Tensor | None = None) -> Transform:
        if c is None:
            raise ValueError("LinearResidual needs a context")
        return _TrilAffine(
            c @ self.weight + self.bias, self.tril, self.tril_inv, self.log_det
        )


def build_residual_flow_builder(
    model: str,
    prior: Distribution,
    *,
    theta_transform: str,
    x_transform: str,
    linear_residual: bool,
    logit_min_ratio: float = 0.9,
    logit_edge_mass: float = 0.0,
    **flow_kwargs,
) -> Callable[[Tensor, Tensor], nn.Module]:
    """
    A density-estimator builder for ``NPE(density_estimator=...)``.

    :param model: A zuko model name, e.g. ``"zuko_maf"``.
    :param prior: The prior, whose support bounds ``theta_transform="logit"``.
    :param theta_transform: ``"logit"`` or ``"none"`` (z-score as before).
    :param x_transform: ``"log1p"`` or ``"none"``.
    :param linear_residual: Put the linear-Gaussian layer first.
    :param logit_min_ratio: With the logit, apply it to parameters whose
        residual spread after a linear fit on x is over this fraction of their
        spread (0 applies it to every bounded parameter).
    :param logit_edge_mass: With the logit, also apply it to bounded
        parameters whose prior puts over this fraction of its mass within 5%
        of the range from a bound (0 turns this off).
    :param flow_kwargs: Passed to ``posterior_nn`` (hidden_features, ...).
    """
    if not model.lower().startswith("zuko_"):
        raise ValueError(
            f"theta_transform/x_transform/linear_residual need a zuko model, got {model!r}"
        )
    if theta_transform not in ("none", "logit"):
        raise ValueError(
            f"theta_transform must be 'none' or 'logit', got {theta_transform!r}"
        )

    def build(batch_theta: Tensor, batch_x: Tensor) -> nn.Module:
        # Built on the CPU whatever device the batch or prior is on
        batch_theta, batch_x = batch_theta.float().cpu(), batch_x.float().cpu()
        embedding = XEmbedding(batch_x, x_transform)
        logit = theta_transform == "logit"
        estimator = posterior_nn(
            model=model,
            # With the logit our own first layer z-scores theta instead
            z_score_theta="none" if logit else "independent",
            z_score_x="none",
            embedding_net=embedding,
            **flow_kwargs,
        )(batch_theta, batch_x)

        flow: Flow = estimator.net
        layers = list(flow.transform.transforms)
        if logit:
            with torch.no_grad():
                c = embedding(batch_x.float())
            layer = _box_logit_layer(
                prior, batch_theta.float(), c, logit_min_ratio, logit_edge_mass
            )
            mask = layer().bounded
            logger.info(
                "Logit applied to %d of %d parameters: %s",
                int(mask.sum()),
                batch_theta.shape[-1],
                torch.where(mask)[0].tolist(),
            )
            layers.insert(0, layer)
        if linear_residual:
            # layers[0] is the theta transform (logit or z-score) that comes first
            with torch.no_grad():
                u = layers[0]()(batch_theta.float())
                c = embedding(batch_x.float())
            layers.insert(1, LinearResidual(u, c))
            # Zero each flow layer's output layer so it starts as the identity
            # (exactly, for zuko's affine and spline layers): the untrained
            # model is then the linear-Gaussian fit, not a random scramble of
            # it, which put a dune_nd model at 44.5 nats where the fit is 13.
            for layer in layers[2:]:
                linears = [m for m in layer.modules() if isinstance(m, nn.Linear)]
                if linears:
                    nn.init.zeros_(linears[-1].weight)
                    nn.init.zeros_(linears[-1].bias)
        estimator.net = Flow(LazyComposedTransform(*layers), flow.base)
        return cast(nn.Module, estimator)

    return build
