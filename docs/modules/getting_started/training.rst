Training Options
================================
This page covers the options of ``mach3sbi train`` beyond the minimal command in :doc:`cli`. Every option is also
listed in :doc:`the CLI reference <../api_reference/cli>`. In Python the same settings are fields of
:class:`~mach3sbitools.utils.PosteriorConfig` (the model) and :class:`~mach3sbitools.utils.TrainingConfig` (the
training run).

The examples assume a saved prior ``prior.pkl`` and a merged dataset in ``sims/`` (see ``merge-shards``).

Choosing the flow
---------------------------
``--model`` picks the density estimator by its `sbi <https://sbi.readthedocs.io/en/stable/how_to_guide/03_density_estimators.html>`_
name. The default, ``zuko_maf``, is a masked autoregressive flow built with zuko. Other choices include ``zuko_nsf``
(spline flow) and the classic sbi flows ``maf`` and ``nsf``.

* ``--hidden`` sets the width of each conditioner network and ``--transforms`` the number of flow transforms.
* ``--hidden_layers`` sets the depth of each conditioner (zuko flows only). Left unset, the depth equals
  ``--transforms``, which is what every checkpoint made before this option has.
* ``--dropout`` and ``--num_blocks`` apply only to the classic sbi flows. Settings the chosen model does not use are
  reported with a warning, not silently dropped.

..  code:: bash

    mach3sbi train -r prior.pkl -d sims/ -s model.ckpt --model zuko_maf --hidden 1024 --transforms 8 --hidden_layers 3

Transforming the inputs (zuko flows)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Three options change what the flow sees. The model's density stays exact with any of them.

* ``--theta_transform logit`` maps each parameter from its prior bounds to an unbounded range before the flow, so the
  model puts no probability outside the prior. ``--logit_edge_mass`` (default 0.01) also applies the logit to bounded
  parameters whose prior puts at least that fraction of its mass within 5% of the range from a bound. Without it, a
  posterior that sits against a hard bound gets cut off there.
* ``--x_transform log1p`` feeds the flow ``log(1 + x)`` instead of ``x``, which suits event counts spanning several
  orders of magnitude.
* ``--linear_residual`` makes the flow's first layer a linear-Gaussian fit of θ on the (transformed) x. The flow then
  only has to learn what a linear model misses, and a posterior that is exactly linear-Gaussian needs no training of
  the flow at all. For a near-Gaussian posterior, try this first.

..  code:: bash

    mach3sbi train -r prior.pkl -d sims/ -s model.ckpt --model zuko_maf --hidden 1024 --transforms 8 --hidden_layers 3 \
      --theta_transform logit --x_transform log1p --linear_residual

Learning rate and stopping
---------------------------
Two learning-rate schedules are available with ``--lr_schedule``:

* ``plateau`` (the default) halves the learning rate when the smoothed validation loss has not improved for
  ``--scheduler_patience`` epochs.
* ``cosine`` warms up linearly over ``--warmup_epochs``, follows a cosine down to ``learning_rate x --min_lr_ratio`` at
  ``--cosine_epochs`` (warmup included), then stays flat. Use it when you know roughly how long a run needs.

..  code:: bash

    mach3sbi train -r prior.pkl -d sims/ -s model.ckpt --lr_schedule cosine --cosine_epochs 2000 --warmup_epochs 20 --min_lr_ratio 0.01

The plateau schedule watches an exponential moving average (EMA) of the validation loss, smoothed by ``--ema_alpha``.
Early in training a single epoch's validation loss can spike by many orders of magnitude. Each epoch's contribution to
the EMA is therefore capped at 10 nats (or 1% of the EMA) above it, so one spike cannot hold the EMA high for
thousands of steps and halve the learning rate while the model is still improving. A lasting rise still raises the
EMA, just more slowly. Clipped epochs are logged as warnings and counted in ``diagnostics/ema_clipped``.

Early stopping and the saved best models use the raw validation loss, not the EMA, so one bad epoch does not hold
them back. Training stops when the validation loss has not improved for ``--stop_after_epochs`` epochs, or at
``--max_epochs``.

Checkpoints, resuming and warm starts
---------------------------------------
``-s model.ckpt`` is rewritten at the end of every epoch with the latest state. Up to three of the best models by validation
loss are kept beside it as ``model_epoch=N.ckpt``; use one of those for inference.

* ``--resume_checkpoint model.ckpt`` continues a run where it stopped: same optimizer, schedule, epoch count and early
  stopping.
* ``--init_from model.ckpt`` starts a **new** run from a trained model's architecture and weights, with a fresh
  optimizer, schedule and early stopping. Use it to fine-tune, for example with a cosine schedule after a plateau run.
  Architecture flags are ignored, and it cannot be combined with ``--resume_checkpoint``.

..  code:: bash

    mach3sbi train -r prior.pkl -d sims/ -s model_cosine.ckpt --init_from model.ckpt --lr_schedule cosine --cosine_epochs 2000

* ``--seed N`` seeds the network initialisation, the noise draws and the data order, so two runs differ only by the
  seed you choose.

.. note::
    Some options are not stored in the checkpoint and must be passed again when resuming: ``--select_x_bins`` and
    ``--x_frac_cov``. A ``--select_x_bins`` forgotten on resume is reported by name rather than as a shape error.

Training on part of the data
---------------------------------------
``--select_x_bins START END`` keeps only the x bins in the half-open range ``[START, END)``. Repeat it to keep several
ranges, for example to train on one detector's samples:

..  code:: bash

    mach3sbi train -r prior.pkl -d sims/ -s model.ckpt --select_x_bins 0 40 --select_x_bins 60 120

The selection is not stored in the checkpoint, so apply it to the observed data yourself before sampling, for example
``np.concatenate([x_obs[0:40], x_obs[60:120]])``.

.. _detector-systematics:

Detector systematics
---------------------------
Detector uncertainties are often given as a fractional covariance matrix V over the analysis bins. Each simulation can
be thrown with correlated, multiplicative bin shifts δ ~ N(0, V), giving x(1 + δ) (clamped at zero). The network then
learns a posterior with the detector systematics already marginalised over. The matrix is a square ``.npy`` or ``.pt``
file with one row per x bin.

There are two ways to apply it:

* **When simulating:** ``mach3sbi simulate ... --detector_frac_cov V.npy`` throws before the Poisson draw,
  x ~ Poisson(μ(1 + δ)). The throws are fixed in the saved simulations.
* **When training:** ``mach3sbi train ... --x_frac_cov V.npy`` throws the stored simulations again with a fresh δ
  for every batch. This adds detector systematics to existing simulations without re-simulating, and the network
  never sees the same throw twice. V covers all the x bins; with ``--select_x_bins`` it is cut to the selected ones.

Throws act on the binned x, so they cannot be combined with ``--compress_x``.

Noise-free datasets
---------------------------
A dataset folder can hold ``mu.npy``, the simulator's noise-free predictions, instead of ``x.npy``. Training then draws
x ~ Poisson(μ) fresh for every training batch, so the network never sees the same noise twice. Validation batches
draw the same noise every epoch, so validation losses can be compared between epochs. This needs no option: a folder
with ``mu.npy`` and no ``x.npy`` is detected automatically.

To make one, save your simulator's predictions before Poisson noise (``simulator.simulator_wrapper.simulate`` rather
than ``Simulator.simulate``), merge them as usual, and rename ``x.npy`` to ``mu.npy``.

Reading data quickly
---------------------------
Merged datasets are read in contiguous blocks of ``--shuffle_block_size`` rows. Blocks are shuffled, rows within a
block are not. The default of 128 rows suits most file systems; raise it on high-latency storage. ``--num_workers``
and ``--prefetch_factor`` set how many batches are read ahead. Host memory used is roughly
``num_workers x prefetch_factor x batch_size x row size``.
