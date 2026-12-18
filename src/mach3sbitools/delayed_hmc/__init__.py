"""
Delayed-acceptance sampling with a neural posterior as the cheap stage.

The trained flow ``q(theta | x)`` proposes and MaCh3's likelihood decides. Any kernel that is reversible with
respect to ``q`` (NUTS run on ``log q``, or independent draws from ``q``) samples the MaCh3 posterior ``pi``
exactly once each proposal also passes a second Metropolis test with ratio
``pi(theta') q(theta) / (pi(theta) q(theta'))`` (Christen & Fox 2005). That second stage costs one MaCh3
likelihood and no gradient.

* :mod:`.surrogate`: the flow, giving exact ``log q``, its gradient, and draws.
* :mod:`.target`: MaCh3 through ``pyMaCh3_DUNE``, ``log pi = -NLL_MaCh3 + log prior_SBI``.
* :mod:`.suitability`: how well ``q`` matches ``pi``, measured before sampling (importance weights, PSIS
  ``k-hat``, the independence sampler's acceptance rate).
* :mod:`.samplers`: the two delayed-acceptance samplers, NUTS on ``q`` and independent proposals from ``q``.
"""

from .samplers import DelayedNUTS, IndependenceDA, SamplerResult
from .suitability import SuitabilityReport, psis_khat, suitability
from .surrogate import FlowSurrogate

__all__ = [
    "DelayedNUTS",
    "FlowSurrogate",
    "IndependenceDA",
    "SamplerResult",
    "SuitabilityReport",
    "psis_khat",
    "suitability",
]
