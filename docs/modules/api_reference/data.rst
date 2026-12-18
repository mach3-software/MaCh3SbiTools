Data Loading
============

Merged datasets (``theta.npy`` and ``x.npy``, or ``mu.npy``; see ``merge-shards``) are read by
:class:`~mach3sbitools.data_loaders.TrainingDataset`, in shuffled contiguous blocks chosen by
:class:`~mach3sbitools.data_loaders.BlockShuffleSampler`.

.. autoclass:: mach3sbitools.data_loaders.TrainingDataset
   :members:

.. autoclass:: mach3sbitools.data_loaders.BlockShuffleSampler
   :members:

Utilities
---------
.. autofunction:: mach3sbitools.utils.from_feather
.. autofunction:: mach3sbitools.utils.to_feather

Lightning Module
-----------------

.. autoclass:: mach3sbitools.data_loaders.SBIDataModule
   :members:

Detector Systematics
---------------------
Correlated, multiplicative bin shifts δ ~ N(0, V) from a fractional covariance V, applied as x(1 + δ). Used by
``simulate --detector_frac_cov`` and ``train --x_frac_cov``; see :ref:`detector-systematics`.

.. autoclass:: mach3sbitools.data_processors.DetectorThrows
   :members:

.. autofunction:: mach3sbitools.data_processors.load_frac_cov

Compression
-----------
.. autofunction:: mach3sbitools.data_processors.compressor_factory
.. autofunction:: mach3sbitools.data_processors.restore_compressor
