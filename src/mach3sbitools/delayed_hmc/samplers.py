"""
Two delayed-acceptance samplers for ``pi`` with the flow ``q`` as stage one.

:class:`DelayedNUTS`
    Stage one is a NUTS transition on ``log q`` (multinomial sampling, endpoint no-U-turn criterion, diagonal
    metric), which leaves ``q`` invariant and is reversible. Stage two accepts the NUTS output ``theta'`` with
    probability ``min(1, exp(w' - w))``, ``w = log pi - log q``. Step size and metric are tuned on ``q`` alone
    during warmup and frozen afterwards; only frozen transitions keep the chain exact.

:class:`IndependenceDA`
    Stage one is an independent draw from ``q``; stage two is then the independence Metropolis-Hastings test.
    Draws are made in batches up front, since drawing from a flow is much slower per point than evaluating it.

Both count MaCh3 calls and time spent in MaCh3 and in the flow separately, which is what the speed comparison
needs.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

LogFn = Callable[[np.ndarray], float]


@dataclass
class SamplerResult:
    samples: np.ndarray
    log_pi: np.ndarray
    accepted: np.ndarray  # stage-two acceptance per step
    seconds_mach3: float
    seconds_flow: float
    seconds_total: float
    n_mach3: int
    extra: dict = field(default_factory=dict)

    @property
    def acceptance(self) -> float:
        return float(self.accepted.mean()) if len(self.accepted) else float("nan")


# ------------------------------------------------------------------------------------------------ NUTS on q
class DelayedNUTS:
    def __init__(
        self,
        log_q_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
        log_pi: LogFn,
        inv_metric: np.ndarray,
        max_depth: int = 8,
        target_accept: float = 0.8,
        seed: int = 0,
        max_energy_error: float = 1000.0,
    ):
        self.f = log_q_grad
        self.log_pi = log_pi
        self.inv_metric = np.asarray(inv_metric, dtype=np.float64)
        self.max_depth = max_depth
        self.target_accept = target_accept
        self.rng = np.random.default_rng(seed)
        self.max_energy_error = max_energy_error
        self.step_size = 0.1
        self.t_flow = 0.0

    def _grad(self, theta):
        t0 = time.perf_counter()
        v, g = self.f(theta)
        self.t_flow += time.perf_counter() - t0
        return v, g

    def _leapfrog(self, theta, p, g, eps):
        p = p + 0.5 * eps * g
        theta = theta + eps * self.inv_metric * p
        lq, g = self._grad(theta)
        if np.isfinite(lq):
            p = p + 0.5 * eps * g
        return theta, p, g, lq

    def _kinetic(self, p):
        return 0.5 * float(p @ (self.inv_metric * p))

    def _no_uturn(self, th_minus, th_plus, p_minus, p_plus):
        d = th_plus - th_minus
        return (
            d @ (self.inv_metric * p_minus) >= 0 and d @ (self.inv_metric * p_plus) >= 0
        )

    def _build(self, theta, p, g, direction, depth, eps, H0):
        """Recursive tree: returns edges, a multinomial pick, its log weight, accept stats, flags."""
        if depth == 0:
            th, pp, gg, lq = self._leapfrog(theta, p, g, direction * eps)
            H = -lq + self._kinetic(pp) if np.isfinite(lq) else np.inf
            dE = H - H0
            diverging = not np.isfinite(dE) or dE > self.max_energy_error
            logw = -dE if np.isfinite(dE) else -np.inf
            acc = min(1.0, np.exp(-dE)) if np.isfinite(dE) else 0.0
            return dict(
                tm=th,
                pm=pp,
                gm=gg,
                tp=th,
                pp=pp,
                gp=gg,
                prop=th,
                lq_prop=lq,
                g_prop=gg,
                logw=logw,
                n=1,
                acc=acc,
                div=diverging,
                stop=diverging,
            )
        a = self._build(theta, p, g, direction, depth - 1, eps, H0)
        if a["stop"]:
            return a
        if direction > 0:
            b = self._build(a["tp"], a["pp"], a["gp"], direction, depth - 1, eps, H0)
            tm, pm, gm, tp, pp, gp = (
                a["tm"],
                a["pm"],
                a["gm"],
                b["tp"],
                b["pp"],
                b["gp"],
            )
        else:
            b = self._build(a["tm"], a["pm"], a["gm"], direction, depth - 1, eps, H0)
            tm, pm, gm, tp, pp, gp = (
                b["tm"],
                b["pm"],
                b["gm"],
                a["tp"],
                a["pp"],
                a["gp"],
            )
        logw = np.logaddexp(a["logw"], b["logw"])
        pick_b = (
            np.log(self.rng.uniform()) < b["logw"] - logw
            if np.isfinite(logw)
            else False
        )
        src = b if pick_b else a
        stop = b["stop"] or not self._no_uturn(tm, tp, pm, pp)
        return dict(
            tm=tm,
            pm=pm,
            gm=gm,
            tp=tp,
            pp=pp,
            gp=gp,
            prop=src["prop"],
            lq_prop=src["lq_prop"],
            g_prop=src["g_prop"],
            logw=logw,
            n=a["n"] + b["n"],
            acc=a["acc"] + b["acc"],
            div=a["div"] or b["div"],
            stop=stop,
        )

    def _transition(self, theta, lq, g, eps):
        p0 = self.rng.normal(size=theta.shape) / np.sqrt(self.inv_metric)
        H0 = -lq + self._kinetic(p0)
        tm = tp = theta
        pm = pp = p0
        gm = gp = g
        prop, lq_prop, g_prop = theta, lq, g
        logw_total, n, acc_sum, div, depth = 0.0, 0, 0.0, False, 0
        while depth < self.max_depth:
            direction = 1 if self.rng.uniform() < 0.5 else -1
            if direction > 0:
                t = self._build(tp, pp, gp, 1, depth, eps, H0)
                tp, pp, gp = t["tp"], t["pp"], t["gp"]
            else:
                t = self._build(tm, pm, gm, -1, depth, eps, H0)
                tm, pm, gm = t["tm"], t["pm"], t["gm"]
            n += t["n"]
            acc_sum += t["acc"]
            div = div or t["div"]
            if t["stop"]:
                break
            # biased progressive sampling at the top level (Betancourt 2017)
            if np.log(self.rng.uniform()) < t["logw"] - logw_total:
                prop, lq_prop, g_prop = t["prop"], t["lq_prop"], t["g_prop"]
            logw_total = np.logaddexp(logw_total, t["logw"])
            depth += 1
            if not self._no_uturn(tm, tp, pm, pp):
                break
        return prop, lq_prop, g_prop, acc_sum / max(n, 1), n, depth, div

    def _find_initial_step(self, theta, lq, g):
        eps = self.step_size
        p = self.rng.normal(size=theta.shape) / np.sqrt(self.inv_metric)
        H0 = -lq + self._kinetic(p)
        _, p1, _, lq1 = self._leapfrog(theta, p, g, eps)
        dir_ = (
            1
            if np.isfinite(lq1) and (H0 - (-lq1 + self._kinetic(p1))) > np.log(0.8)
            else -1
        )
        for _ in range(50):
            _, p1, _, lq1 = self._leapfrog(theta, p, g, eps)
            dH = H0 - (-lq1 + self._kinetic(p1)) if np.isfinite(lq1) else -np.inf
            if (dir_ == 1 and not dH > np.log(0.8)) or (
                dir_ == -1 and dH > np.log(0.8)
            ):
                break
            eps = eps * 2.0 if dir_ == 1 else eps / 2.0
        return eps

    def run(
        self,
        theta0: np.ndarray,
        n_warmup: int,
        n_samples: int,
        progress: Callable | None = None,
    ):
        """Warmup tunes step size on q only (no MaCh3 calls); sampling does delayed acceptance."""
        t_start = time.perf_counter()
        theta = np.asarray(theta0, dtype=np.float64)
        lq, g = self._grad(theta)
        if not np.isfinite(lq):
            raise ValueError("start point outside the flow's support")
        self.step_size = self._find_initial_step(theta, lq, g)
        # dual averaging (Hoffman & Gelman 2014)
        mu, gamma, t0, kappa = np.log(10 * self.step_size), 0.05, 10.0, 0.75
        hbar, log_eps_bar = 0.0, 0.0
        for m in range(1, n_warmup + 1):
            theta, lq, g, acc, _, _, _ = self._transition(theta, lq, g, self.step_size)
            hbar = (1 - 1 / (m + t0)) * hbar + (self.target_accept - acc) / (m + t0)
            log_eps = mu - np.sqrt(m) / gamma * hbar
            eta = m**-kappa
            log_eps_bar = eta * log_eps + (1 - eta) * log_eps_bar
            self.step_size = float(np.exp(log_eps))
            if progress:
                progress("warmup", m, n_warmup)
        if n_warmup:
            self.step_size = float(np.exp(log_eps_bar))
        warm_flow = self.t_flow
        t_mach3 = 0.0
        t0_ = time.perf_counter()
        lp = self.log_pi(theta)
        t_mach3 += time.perf_counter() - t0_
        n_mach3 = 1
        out = np.empty((n_samples, len(theta)))
        lps = np.empty(n_samples)
        accepted = np.zeros(n_samples, bool)
        leapfrogs, depths, divs, acc1 = [], [], 0, []
        for i in range(n_samples):
            prop, lq_p, g_p, a1, n_lf, depth, div = self._transition(
                theta, lq, g, self.step_size
            )
            leapfrogs.append(n_lf)
            depths.append(depth)
            divs += int(div)
            acc1.append(a1)
            if prop is not theta and not np.array_equal(prop, theta):
                t0_ = time.perf_counter()
                lp_p = self.log_pi(prop)
                t_mach3 += time.perf_counter() - t0_
                n_mach3 += 1
                if np.isfinite(lp_p) and np.log(self.rng.uniform()) < (lp_p - lq_p) - (
                    lp - lq
                ):
                    theta, lq, g, lp = prop, lq_p, g_p, lp_p
                    accepted[i] = True
            out[i] = theta
            lps[i] = lp
            if progress:
                progress("sample", i + 1, n_samples)
        return SamplerResult(
            samples=out,
            log_pi=lps,
            accepted=accepted,
            seconds_mach3=t_mach3,
            seconds_flow=self.t_flow - warm_flow,
            seconds_total=time.perf_counter() - t_start,
            n_mach3=n_mach3,
            extra=dict(
                step_size=self.step_size,
                mean_leapfrog=float(np.mean(leapfrogs)),
                mean_depth=float(np.mean(depths)),
                divergences=divs,
                stage1_accept=float(np.mean(acc1)),
                warmup_flow_seconds=warm_flow,
            ),
        )


# ------------------------------------------------------------------------------------- independent proposals
class IndependenceDA:
    def __init__(
        self, draws: np.ndarray, log_q_draws: np.ndarray, log_pi: LogFn, seed: int = 0
    ):
        self.draws = np.asarray(draws, dtype=np.float64)
        self.log_q = np.asarray(log_q_draws, dtype=np.float64)
        self.log_pi = log_pi
        self.rng = np.random.default_rng(seed)

    def run(
        self,
        n_samples: int,
        seconds_flow_per_draw: float,
        progress: Callable | None = None,
    ):
        if n_samples + 1 > len(self.draws):
            raise ValueError("not enough pre-drawn proposals")
        t_start = time.perf_counter()
        t_mach3 = 0.0
        t0 = time.perf_counter()
        theta, lq = self.draws[0], self.log_q[0]
        lp = self.log_pi(theta)
        t_mach3 += time.perf_counter() - t0
        out = np.empty((n_samples, self.draws.shape[1]))
        lps = np.empty(n_samples)
        accepted = np.zeros(n_samples, bool)
        for i in range(n_samples):
            prop, lq_p = self.draws[i + 1], self.log_q[i + 1]
            t0 = time.perf_counter()
            lp_p = self.log_pi(prop)
            t_mach3 += time.perf_counter() - t0
            if np.isfinite(lp_p) and np.log(self.rng.uniform()) < (lp_p - lq_p) - (
                lp - lq
            ):
                theta, lq, lp = prop, lq_p, lp_p
                accepted[i] = True
            out[i] = theta
            lps[i] = lp
            if progress:
                progress("sample", i + 1, n_samples)
        flow = seconds_flow_per_draw * (
            n_samples + 1
        )  # draws were made up front; charge their cost here
        return SamplerResult(
            samples=out,
            log_pi=lps,
            accepted=accepted,
            seconds_mach3=t_mach3,
            seconds_flow=flow,
            seconds_total=time.perf_counter() - t_start + flow,
            n_mach3=n_samples + 1,
        )
