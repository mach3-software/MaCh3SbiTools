"""
MaCh3 as the exact target, through the ``pyMaCh3_DUNE`` bindings (develop MaCh3_DUNE, core v2.6.0).

``log pi(theta) = -NLL_MaCh3(x | theta) + log p_SBI(theta)``. The prior is the SBI prior rather than MaCh3's
penalty term, so ``log pi - log q`` measures only how well the flow learned the likelihood (the two priors differ
for the oscillation parameters, which the SBI draws flat or cyclic).

Develop's ND sample always uses the Gaussian chi2 with the ND detector covariance (it refuses to build without
one), which is the likelihood the SBI's ND detector throws stand in for. The FD samples use whatever test
statistic their config sets unless ``fd_test_stat`` overrides it.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np


class MaCh3Target:
    def __init__(
        self,
        mach3_dir: Path,
        cov_files: Sequence[str],
        fd_config: str | None,
        nd_config: str | None,
        nd_cov_file: str | None,
        sbi_names: Sequence[str],
        fd_test_stat: str | None = None,
    ):
        from pyMaCh3_DUNE import parameters, samples

        mach3_dir = Path(mach3_dir)
        os.chdir(
            mach3_dir
        )  # sample configs use paths relative to the MaCh3_DUNE directory
        os.environ.setdefault("MACH3", str(mach3_dir))
        self.par = parameters.ParameterHandlerGeneric([str(c) for c in cov_files])
        n = self.par.get_n_pars()
        self.mach3_names = [self.par.get_fancy_par_name(i) for i in range(n)]
        self.nominal = np.array(
            [self.par.get_par_init(i) for i in range(n)], dtype=np.float64
        )
        missing = [s for s in sbi_names if s not in self.mach3_names]
        if missing:
            raise KeyError(f"SBI parameters not in MaCh3: {missing}")
        self.sbi_index = np.array([self.mach3_names.index(s) for s in sbi_names])
        self.fixed = sorted(set(range(n)) - set(self.sbi_index.tolist()))
        self.samples = []
        if fd_config:
            self.samples.append(samples.SampleHandlerBeamFD(str(fd_config), self.par))
        if nd_config:
            if not nd_cov_file:
                raise ValueError(
                    "develop's ND sample needs an ND detector covariance file"
                )
            cov = samples.BeamNDCov(str(nd_cov_file), False)
            self.samples.append(
                samples.SampleHandlerBeamND(str(nd_config), self.par, cov)
            )
        if fd_test_stat and fd_config:
            self.samples[0].set_test_stat(getattr(samples.TestStatistic, fd_test_stat))
        self.n_calls = 0
        self.seconds = 0.0

    # flattened prediction in the SBI's x layout: every sample handler, every sub-sample, in order
    def _blocks(self):
        return [(s, i) for s in self.samples for i in range(s.get_n_samples())]

    def predict(self, theta_sbi: np.ndarray) -> np.ndarray:
        self._set(theta_sbi)
        return np.concatenate(
            [np.asarray(s.get_mc_array(i)) for s, i in self._blocks()]
        )

    def set_data(self, x: np.ndarray) -> None:
        """Give MaCh3 the SBI observation, split into the same blocks the SBI concatenated."""
        x = np.asarray(x, dtype=np.float64)
        k = 0
        for s, i in self._blocks():
            nb = len(s.get_mc_array(i))
            s.add_data(i, x[k : k + nb].tolist())
            k += nb
        if k != len(x):
            raise ValueError(f"x has {len(x)} bins, MaCh3 has {k}")

    def _set(self, theta_sbi: np.ndarray) -> None:
        full = self.nominal.copy()
        full[self.sbi_index] = theta_sbi
        self.par.set_parameters(full)
        for s in self.samples:
            s.reweight()

    def nll(self, theta_sbi: np.ndarray) -> float:
        """MaCh3's negative log likelihood (samples only, no prior penalty)."""
        t0 = time.perf_counter()
        self._set(np.asarray(theta_sbi, dtype=np.float64))
        v = float(sum(s.get_likelihood() for s in self.samples))
        self.seconds += time.perf_counter() - t0
        self.n_calls += 1
        return v if np.isfinite(v) else np.inf

    def nll_by_sample(self, theta_sbi: np.ndarray) -> list[float]:
        self._set(np.asarray(theta_sbi, dtype=np.float64))
        return [float(s.get_likelihood()) for s in self.samples]
