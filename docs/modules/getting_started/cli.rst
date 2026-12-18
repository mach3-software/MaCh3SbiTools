Running an Analysis
================================
Overview
---------------------------
An SBI analysis has four steps:

    1. **Simulate.** Run your simulator many times to build a training set.

    2. **Merge.** Combine the simulation files into the flat arrays used for training.

    3. **Train** a neural posterior estimator on the merged simulations.

    4. **Infer and check.** Sample the posterior for your observed data, and compare the model with the "real"
       simulator to make sure it can be trusted.

MaCh3 SBI Tools provides a command line interface (CLI) for each step. It can also

* save your prior (taken from the simulator), so training never needs to load the full simulator;

* save the observed data exactly as the simulator bins it, so the binning used for inference always matches the
  training data.

Using the CLI requires a :doc:`simulator to be set up <building_simulator>`. Once you have a working model,
:doc:`training` covers the training options in detail.

The CLI
---------------------------
The main interface to MaCh3 SBI Tools is the command line. Every option of every command is listed in
:doc:`the CLI reference <../api_reference/cli>`.

The ``mach3sbi`` command
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The entry point is ``mach3sbi``. ``mach3sbi --help`` lists the subcommands, and ``mach3sbi COMMAND --help`` shows the
options of one of them.

..  code:: bash

        $ mach3sbi --help

        Options:
          --log-level TEXT  Console logging level. One of DEBUG, INFO, WARNING, ERROR.
          --log_file TEXT   Optional path to write a plain-text log file.
          --help            Show this message and exit.

        Commands:
          create_prior       Generate and save a prior from a simulator instance.
          diagnostics        Run model diagnostics
          importance-sample  Importance sample the posterior given observed data.
          inference          Sample the posterior given observed data.
          merge-shards       Merge feather files
          save_data          Save observed data bins from the simulator to parquet.
          simulate           Run simulations and save to feather files.
          strip-theta        Drop nuisance theta columns from merged .npy data
          train              Train the NPE density estimator.

The commands are described below in the order of a typical analysis.

Command: ``mach3sbi simulate``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Runs your simulator many times (see :doc:`here <building_simulator>` for setting up a simulator) and writes the
parameters and outputs to a feather file.

..  code:: bash

    mach3sbi simulate -n [number of simulations] -m [module path, i.e. my_package.my_simulator] -s [simulator class, i.e. MySimulator] -c [simulator config, i.e. FitterConf.yaml] -o [output file, ending in .feather]

Each simulation draws a parameter vector from the prior, runs the simulator, and applies Poisson noise to the output.
It is best to run many short jobs of this command on a batch system and write each to its own file in one folder.

Useful options:

* ``-r [path to prior]`` also saves the prior used for the simulations.
* ``-p``, ``--cyclical_pars`` and ``--flipped_pars`` take parameter-name patterns (``fnmatch`` style, e.g.
  ``'syst_*'``) for nuisance, cyclical and sign-flipped parameters. Use the same patterns for every command.
* ``--detector_frac_cov [file.npy]`` folds detector systematics into the simulations. See
  :ref:`detector-systematics`.

Command: ``mach3sbi create_prior``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Saves the prior from your simulator to a file, so training does not need to load the simulator.

..  code:: bash

    mach3sbi create_prior -m [module, i.e. mypackage.simulator] -s [simulator class, i.e. MySimulator] -c [config, i.e. config.yaml] -o [output file, i.e. prior.pkl]

Command: ``mach3sbi save_data``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Simulators often reorder or rebin data internally. To keep the observed data consistent with the simulations, it is
read back from the simulator rather than supplied separately, and saved to a parquet file.

..  code:: bash

    mach3sbi save_data -m [module, i.e. mypackage.simulator] -s [simulator class, i.e. MySimulator] -c [config, i.e. config.yaml] -o [output file, i.e. data.parquet]

.. note::
    "Data" here means the observed data point, NOT your training data.

Command: ``mach3sbi merge-shards``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Training does not read the feather files directly. All the files in a folder are first merged into two arrays,
``theta.npy`` and ``x.npy``, which are streamed from disk during training however large the dataset is.

..  code:: bash

    mach3sbi merge-shards -s [folder of .feather files] -o [output folder] --shuffle

* ``--shuffle`` mixes rows from all the files. Use it: the validation set is the end of the merged data, so without
  shuffling it would only see the last few files. Rows are mixed within a window of ``--shuffle_buffer_rows`` rows
  (more mixes better and uses more memory), and ``--seed`` makes the order reproducible.
* ``-r [prior.pkl]`` drops the prior's nuisance parameters from ``theta.npy`` while merging, so they are never read
  during training. The merged data is then tied to that choice of nuisance parameters.

Command: ``mach3sbi strip-theta``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Drops nuisance parameters from data that was merged without ``-r``, without merging again.

..  code:: bash

    mach3sbi strip-theta -d [merged folder] -r [prior.pkl] -o [new folder]

The narrowed ``theta.npy`` is written to the new folder and ``x.npy`` is linked, not copied. ``--in_place`` replaces
``theta.npy`` in the original folder instead; the full ``theta.npy`` is then gone, and getting it back means merging
again.

Command: ``mach3sbi train``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Trains the neural posterior estimator. The minimal command is

..  code:: bash

    mach3sbi train -s [file to save the model to, i.e. model.ckpt] -d [merged data folder] -r [prior.pkl]

The model architecture is stored in every checkpoint, so later commands need no architecture flags.

* ``--resume_checkpoint [model.ckpt]`` continues a stopped run.
* ``--init_from [model.ckpt]`` starts a new run from a trained model's weights.
* ``--seed`` makes a run reproducible.

These, the learning-rate schedules, the flow architecture, detector systematics and the other options are covered in
:doc:`training`. The density estimator types are those of
`sbi <https://sbi.readthedocs.io/en/stable/how_to_guide/03_density_estimators.html>`_ and are chosen by name with
``--model``.

Command: ``mach3sbi inference``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Samples the posterior for your observed data and saves the samples to a file for plotting. Plotting is not provided,
but `ArviZ <https://python.arviz.org/en/stable/>`_ works well.

..  code:: bash

    mach3sbi inference -i [trained model] -r [prior.pkl] -s [file to save the samples to] -n [number of samples] -o [observed data file, from save_data]

Command: ``mach3sbi importance-sample``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Corrects the trained posterior with the simulator's own likelihood (sampling-importance-resampling). The model
proposes ``n_samples x oversampling_factor`` points, the simulator's likelihood weights them, and ``n_samples`` are
drawn by weight. The result follows the simulator's posterior as long as the model covers it, at the cost of one
likelihood call per proposed point.

..  code:: bash

    mach3sbi importance-sample -m [module] -s [simulator class] -c [config] -i [trained model] -o [output.parquet] -n [number of samples] --oversampling_factor 10

To measure first whether the model is close enough to the true posterior for this to work, see
:ref:`checking-against-the-likelihood`.

Command: ``mach3sbi diagnostics``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Makes the diagnostic plots for a trained model: the comparison of the model's log-likelihood with the simulator's,
and the simulation-based calibration plots (SBC ranks, expected coverage, TARP). See
:doc:`../api_reference/diagnostics`.

..  code:: bash

    mach3sbi diagnostics -m [module] -s [simulator class] -c [config] -i [trained model] -o [plot folder] --make_logl_comp --make_sbc_rank --make_expected_coverage --make_tarp

``-n`` sets how many prior draws the calibration plots use, and ``--n_posterior_samples`` how many posterior samples
are drawn for each.
