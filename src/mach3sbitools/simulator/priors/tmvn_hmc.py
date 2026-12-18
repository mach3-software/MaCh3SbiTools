"""
Exact samples of a box-truncated multivariate normal by exact HMC.

``TruncatedGaussianDistribution.sample`` draws each coordinate from its
Gaussian conditional cut to its own bounds. That is not the truncated
multivariate normal N(mu, Sigma) 1[lo <= x <= hi] / Z which MaCh3's prior is:
the per-coordinate normalisers depend on the earlier coordinates and on the
parameter order. On the DUNE FD+ND covariance (294 parameters, correlation
eigenvalues down to 2e-6, six parameters with their mean on a bound, four
flux parameters with a bound 1.1-1.7 sd from the mean) its draws are 44 times
too wide, in sd, along the thinnest prior direction.

Exact HMC (Pakman & Paninski 2014, "Exact Hamiltonian Monte Carlo for
truncated multivariate Gaussians") targets the truncated MVN itself. In
whitened coordinates z, x = mu + L z, the target is N(0, I) restricted to
the polytope F z + g >= 0, the Hamiltonian flow is z(t) = v sin t + z0 cos t
in closed form, and a wall is hit when f.z(t) + g = 0, also in closed form;
there the velocity is reflected. No step size, no discretisation error:
the chain is exactly invariant for the target, however ill-conditioned the
covariance (whitening makes it the identity).

Many independent chains run as one vectorised array. With travel time pi/2
an unconstrained standard normal is sampled independently each iteration;
the walls add some correlation, which :func:`sample_tmvn` reports as the
lag-1 autocorrelation.
"""

from __future__ import annotations

import numpy as np

#: Constraints further than this many (marginal) standard deviations from the
#: mean are dropped. A chain at stationarity reaches a coordinate's wall only
#: if its trajectory radius along that coordinate, a chi(2) variable in the
#: unconstrained case, exceeds the distance: P(chi_2 > 12) = exp(-72).
_FAR = 12.0

#: A wall hit sooner than this after the previous one is the same wall
#: (round-off); skipping it avoids re-reflecting off it.
_EPS_T = 1e-10


def _walls(
    mu: np.ndarray, chol: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rows f and offsets g with F z + g >= 0 equivalent to lo <= mu + L z <= hi."""
    sd = np.sqrt((chol**2).sum(1))
    rows, offs = [], []
    for i in range(len(mu)):
        if np.isfinite(lower[i]) and (mu[i] - lower[i]) / sd[i] < _FAR:
            rows.append(chol[i])  # mu + L z - lo >= 0
            offs.append(mu[i] - lower[i])
        if np.isfinite(upper[i]) and (upper[i] - mu[i]) / sd[i] < _FAR:
            rows.append(-chol[i])  # hi - mu - L z >= 0
            offs.append(upper[i] - mu[i])
    d = len(mu)
    if not rows:
        return np.zeros((0, d)), np.zeros(0)
    return np.array(rows), np.array(offs)


def _first_hit(
    a: np.ndarray, b: np.ndarray, g: np.ndarray, t_max: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Earliest time in (eps, t_max] at which a sin t + b cos t + g = 0, per chain.

    a, b: (n, m) wall projections of velocity and position; g: (m,).
    Returns (time, wall index); time is inf where no wall is hit in time.
    """
    r = np.hypot(a, b)
    # Only walls the circle reaches: r >= g (g >= 0 inside the polytope)
    reach = r > g
    phi = np.arctan2(a, b)  # a sin t + b cos t = r cos(t - phi)
    with np.errstate(invalid="ignore", divide="ignore"):
        acos = np.arccos(np.clip(-g / np.where(reach, r, 1.0), -1.0, 1.0))
    two_pi = 2.0 * np.pi
    # From inside, the first crossing of -g is where r cos(t - phi) is
    # decreasing, t - phi in (0, pi): t = phi + acos. (Just after a
    # reflection the chain sits on the wall moving inwards, so that wall's
    # root at t = 0 is the increasing one and is not picked.)
    t1 = np.mod(phi + acos, two_pi)
    t = np.where(t1 > _EPS_T, t1, t1 + two_pi)
    t = np.where(reach, t, np.inf)
    idx = np.argmin(t, axis=1)
    tmin = t[np.arange(len(t)), idx]
    tmin = np.where(tmin <= t_max, tmin, np.inf)
    return tmin, idx


def exact_hmc(
    z0: np.ndarray,
    walls: tuple[np.ndarray, np.ndarray],
    n_iter: int,
    rng: np.random.Generator,
    travel: float = np.pi / 2,
    max_bounces: int = 10_000,
) -> np.ndarray:
    """
    Run *n_iter* exact-HMC iterations for every chain; return the final z.

    z0: (n, d) feasible whitened starting points (F z0 + g >= 0).
    """
    f, g = walls
    z = z0.copy()
    n, d = z.shape
    ff = (f**2).sum(1)  # |f|^2 per wall
    for _ in range(n_iter):
        v = rng.standard_normal((n, d))
        left = np.full(n, travel)
        active = np.arange(n)
        for _ in range(max_bounces):
            if len(active) == 0:
                break
            za, va, la = z[active], v[active], left[active]
            if len(g):
                t, w = _first_hit(va @ f.T, za @ f.T, g, la)
            else:
                t, w = np.full(len(active), np.inf), np.zeros(len(active), int)
            done = ~np.isfinite(t)
            # Chains that reach the end of their travel without a wall
            tt = np.where(done, la, t)[:, None]
            s, c = np.sin(tt), np.cos(tt)
            z_new = va * s + za * c
            v_new = va * c - za * s
            # Reflect the others off wall w
            hit = ~done
            if hit.any():
                fw = f[w[hit]]
                v_new[hit] -= (
                    2.0 * (v_new[hit] * fw).sum(1, keepdims=True) / ff[w[hit]][:, None]
                ) * fw
            z[active], v[active] = z_new, v_new
            left[active] = np.where(done, 0.0, la - np.where(done, 0.0, t))
            active = active[hit]
        else:
            raise RuntimeError(
                f"exact HMC: over {max_bounces} wall hits in one iteration"
            )
    return z


def sample_tmvn(
    mean: np.ndarray,
    cov: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    n_samples: int,
    *,
    n_chains: int = 4096,
    burn_in: int = 50,
    thin: int = 1,
    seed: int | None = None,
    start: np.ndarray | None = None,
    extra_walls: tuple[np.ndarray, np.ndarray] | None = None,
    return_diagnostics: bool = False,
):
    """
    Draw *n_samples* from N(mean, cov) truncated to [lower, upper].

    Runs *n_chains* exact-HMC chains for *burn_in* iterations, then keeps
    every *thin*-th state of each until *n_samples* are collected, and
    returns them in chain-interleaved order shuffled with *seed*.

    :param start: A point strictly inside the box to start every chain from;
        defaults to the mean pulled 1% of the way towards the box centre
        (in units of each bound's distance), clipped inside.
    :param extra_walls: ``(A, c)``: also restrict to the polytope ``A x <= c``
        (rows of A are directions in x). With it, *start* must satisfy it.
    :param return_diagnostics: Also return a dict with the lag-1
        autocorrelation of each whitened coordinate between kept states.
    """
    mean = np.asarray(mean, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    cov = 0.5 * (cov + cov.T)
    chol = np.linalg.cholesky(cov)
    walls = _walls(mean, chol, lower, upper)
    if extra_walls is not None:
        a_rows = np.atleast_2d(np.asarray(extra_walls[0], dtype=np.float64))
        c_off = np.asarray(extra_walls[1], dtype=np.float64).ravel()
        # A (mu + L z) <= c  <=>  (-A L) z + (c - A mu) >= 0; kept whatever the
        # distance, since a region is meant to cut
        walls = (
            np.vstack([walls[0], -a_rows @ chol]),
            np.concatenate([walls[1], c_off - a_rows @ mean]),
        )
    rng = np.random.default_rng(seed)

    if start is None:
        lo = np.where(np.isfinite(lower), lower, mean - 1.0)
        hi = np.where(np.isfinite(upper), upper, mean + 1.0)
        width = hi - lo
        start = np.clip(mean, lo + 1e-3 * width, hi - 1e-3 * width)
    start = np.asarray(start, dtype=np.float64)
    if not (np.all(start > lower) and np.all(start < upper)):
        raise ValueError("start must be strictly inside the box")
    if extra_walls is not None and not np.all(a_rows @ start < c_off):
        raise ValueError("start must be strictly inside the extra walls")
    z_start = np.linalg.solve(chol, start - mean)
    z = np.repeat(z_start[None], n_chains, axis=0)

    z = exact_hmc(z, walls, burn_in, rng)
    n_keep = -(-n_samples // n_chains)
    out = np.empty((n_keep, n_chains, len(mean)))
    prev = z
    ac_num = np.zeros(len(mean))
    ac_den = np.zeros(len(mean))
    for k in range(n_keep):
        z = exact_hmc(z, walls, thin, rng)
        out[k] = z
        ac_num += (z * prev).sum(0)
        ac_den += (z * z).sum(0)
        prev = z
    zs = out.reshape(-1, len(mean))[: n_keep * n_chains]
    x = mean + zs @ chol.T
    # Exact in exact arithmetic; clip round-off at the walls, and count
    # anything beyond round-off (a missed wall) as a failure
    sd = np.sqrt(np.diag(cov))
    beyond = np.maximum(lower - x, x - upper) / sd
    bad = (beyond > 1e-6).any(1)
    if extra_walls is not None:
        scale = np.sqrt(((a_rows @ chol) ** 2).sum(1))
        bad |= (((x @ a_rows.T) - c_off) / scale > 1e-6).any(1)
    n_bad = int(bad.sum())
    if n_bad:
        raise RuntimeError(f"exact HMC: {n_bad} draws outside the box")
    x = np.clip(x, lower, upper)
    x = x[rng.permutation(len(x))[:n_samples]]
    if return_diagnostics:
        # Lag-1 autocorrelation of whitened coordinates (means near zero)
        zbar = zs.mean(0)
        var = zs.var(0)
        lag1 = (ac_num / (n_keep * n_chains) - zbar**2) / np.where(var > 0, var, 1)
        return x, {"lag1_autocorr": lag1, "n_walls": len(walls[1])}
    return x
