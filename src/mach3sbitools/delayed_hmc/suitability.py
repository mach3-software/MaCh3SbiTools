"""
How well does ``q`` match ``pi``? Everything here works from draws ``theta_i ~ q`` and the log ratio
``w_i = log pi(theta_i) - log q(theta_i)`` (known up to a constant).

* Importance-sampling efficiency ``ESS / N = (sum W)^2 / (N sum W^2)``: the fraction of draws that count after
  reweighting.
* PSIS ``k-hat`` (Vehtari et al. 2024): the tail shape of the weights. Below 0.5 reweighting is reliable,
  0.5 to 0.7 usable, above 0.7 the weights have too heavy a tail for any estimate to be trusted.
* The independence sampler's acceptance rate at stationarity,
  ``E_{theta ~ pi, theta' ~ q} min(1, W(theta') / W(theta))``: also the stage-two acceptance of delayed
  acceptance when stage one proposes far away, so the floor for :class:`~.samplers.IndependenceDA`.
* ``sd(w)``: for near-Gaussian ``w``, IS efficiency is about ``exp(-sd^2)``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class SuitabilityReport:
    n: int
    sd_log_w: float
    is_efficiency: float
    khat: float
    imh_acceptance: float
    log_w_quantiles: dict

    def as_dict(self) -> dict:
        return asdict(self)


def psis_khat(log_w: np.ndarray) -> float:
    """Generalised-Pareto shape fitted to the largest weights (Zhang & Stephens 2009, as in PSIS)."""
    log_w = np.asarray(log_w, dtype=np.float64)
    log_w = log_w[np.isfinite(log_w)]
    n = len(log_w)
    m = int(min(0.2 * n, 3 * np.sqrt(n)))
    if m < 5:
        return float("nan")
    srt = np.sort(log_w)
    cutoff = srt[-m - 1]
    tail = np.exp(srt[-m:] - srt[-1]) - np.exp(
        cutoff - srt[-1]
    )  # exceedances, rescaled
    tail = tail[tail > 0]
    if len(tail) < 5:  # weights (nearly) all equal: no tail at all
        return float("-inf")
    return _gpd_k(tail)


def _gpd_k(x: np.ndarray) -> float:
    x = np.sort(x)
    n = len(x)
    prior_bs, prior_k = 3, 10
    m = 30 + int(np.sqrt(n))
    bs = 1 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))
    bs = bs / (prior_bs * x[int(n / 4 + 0.5) - 1]) + 1 / x[-1]
    ks = np.log1p(-bs[:, None] * x).mean(1)
    L = n * (np.log(-bs / ks) - ks - 1)
    w = 1 / np.exp(L - L[:, None]).sum(1)
    w /= w.sum()
    b = (bs * w).sum()
    k = np.log1p(-b * x).mean()
    k = (n * k + prior_k * 0.5) / (
        n + prior_k
    )  # weakly regularised towards 0.5, as in PSIS
    return float(k)


def imh_acceptance(log_w: np.ndarray) -> float:
    """``E_{theta ~ pi, theta' ~ q} min(1, W'/W)``, with the pi expectation done by self-normalised weights."""
    lw = np.asarray(log_w, dtype=np.float64)
    lw = lw[np.isfinite(lw)]
    w_pi = np.exp(lw - lw.max())
    w_pi /= w_pi.sum()
    srt = np.sort(lw)
    n = len(srt)
    # for each current point i: mean_j min(1, exp(lw_j - lw_i)) over proposals j ~ q
    # = (#{j: lw_j >= lw_i} + sum_{j: lw_j < lw_i} exp(lw_j - lw_i)) / n
    csum = np.cumsum(np.exp(srt - srt[-1]))  # prefix sums of exp(lw_j - max)
    pos = np.searchsorted(srt, lw, side="left")
    with np.errstate(divide="ignore"):
        log_below = (
            np.log(csum[np.maximum(pos - 1, 0)]) + srt[-1] - lw
        )  # <= log(pos), cannot overflow
    below = np.where(pos > 0, np.exp(log_below), 0.0)
    acc_i = ((n - pos) + below) / n
    return float((w_pi * acc_i).sum())


def suitability(log_pi: np.ndarray, log_q: np.ndarray) -> SuitabilityReport:
    lw = np.asarray(log_pi, dtype=np.float64) - np.asarray(log_q, dtype=np.float64)
    ok = np.isfinite(lw)
    lwf = lw[ok]
    w = np.exp(lwf - lwf.max())
    eff = float(w.sum() ** 2 / (len(w) * (w**2).sum()))
    q = np.percentile(lwf - np.median(lwf), [1, 5, 25, 50, 75, 95, 99])
    return SuitabilityReport(
        n=int(ok.sum()),
        sd_log_w=float(lwf.std()),
        is_efficiency=eff,
        khat=psis_khat(lwf),
        imh_acceptance=imh_acceptance(lwf),
        log_w_quantiles={
            k: float(v) for k, v in zip(["1", "5", "25", "50", "75", "95", "99"], q)
        },
    )
