Checking and Correcting with the Likelihood
############################################

``mach3sbitools.delayed_hmc`` compares a trained posterior q(θ | x) with the true posterior
π(θ) ∝ L(x | θ) p(θ), using the simulator's own likelihood, and can sample π with q as a cheap first stage.

.. _checking-against-the-likelihood:

Checking a model against the likelihood
=========================================
The calibration diagnostics (:doc:`diagnostics`) test the model on average over many simulated data sets. To trust it
at *your* observed data, compare it with the likelihood there:

1. draw θ from the model, q(θ | x_obs), with :class:`~mach3sbitools.delayed_hmc.FlowSurrogate`;
2. evaluate the true log posterior, log π(θ) = log L(x_obs | θ) + log p(θ), with your simulator;
3. pass both to :func:`~mach3sbitools.delayed_hmc.suitability`.

.. code:: python

    import numpy as np
    from mach3sbitools.delayed_hmc import FlowSurrogate, suitability
    from mach3sbitools.simulator import Simulator

    simulator = Simulator("my_simulator", "MySimulator", "config.yaml")
    x_obs = np.asarray(simulator.simulator_wrapper.get_data_bins())

    q = FlowSurrogate("prior.pkl", "model.ckpt", x_obs)
    draws = q.sample(2_000)
    log_like = np.array([simulator.simulator_wrapper.get_log_likelihood(t.tolist()) for t in draws])
    report = suitability(log_like + q.log_prior(draws), q.log_q(draws))
    print(report.as_dict())

The report is built from the importance weights w = π / q (the unknown normalisation of π does not matter):

``is_efficiency``
    The effective fraction of draws, (Σw)² / (n Σw²). 1 means q equals π.

``khat``
    The Pareto shape of the largest weights :cite:`Vehtari2024PSIS`. Below 0.5, importance sampling (for example
    ``mach3sbi importance-sample``) is reliable; between 0.5 and 0.7 it is usable with care; above 0.7, q misses part
    of π and reweighting cannot fix it.

``imh_acceptance``
    The acceptance rate an independence sampler proposing from q would have.

``sd_log_w`` and ``log_w_quantiles``
    The spread of the log weights. A long upper tail means regions where q underestimates π.

Because the log-likelihood comes from your simulator, this works for any simulator that implements
``get_log_likelihood``. For MaCh3 DUNE fits, :class:`~mach3sbitools.delayed_hmc.target.MaCh3Target` evaluates the
MaCh3 likelihood through ``pyMaCh3_DUNE`` directly.

Delayed-acceptance sampling
============================
Any Markov kernel that leaves q unchanged (NUTS run on log q, or independent draws from q) samples π exactly if each
accepted proposal must also pass a second Metropolis test with ratio π(θ′) q(θ) / (π(θ) q(θ′))
:cite:`ChristenFox2005`. The second test costs one likelihood evaluation and no gradient.
:class:`~mach3sbitools.delayed_hmc.DelayedNUTS` and :class:`~mach3sbitools.delayed_hmc.IndependenceDA` implement the
two.

.. warning::
    The samplers are experimental. On the DUNE fit they did not beat sampling π directly. Check
    :func:`~mach3sbitools.delayed_hmc.suitability` first: they only help where q is already close to π.

API
===

.. autoclass:: mach3sbitools.delayed_hmc.FlowSurrogate
   :members:

.. autofunction:: mach3sbitools.delayed_hmc.suitability

.. autoclass:: mach3sbitools.delayed_hmc.SuitabilityReport
   :members:

.. autofunction:: mach3sbitools.delayed_hmc.psis_khat

.. autoclass:: mach3sbitools.delayed_hmc.DelayedNUTS
   :members:

.. autoclass:: mach3sbitools.delayed_hmc.IndependenceDA
   :members:

.. autoclass:: mach3sbitools.delayed_hmc.SamplerResult
   :members:

.. autoclass:: mach3sbitools.delayed_hmc.target.MaCh3Target
   :members:
