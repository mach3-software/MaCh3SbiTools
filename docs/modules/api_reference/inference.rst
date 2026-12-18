Inference
=========

.. autoclass:: mach3sbitools.inference.InferenceHandler
   :members:

Trainer
-------
.. autoclass:: mach3sbitools.inference.SBILightningModule
   :members: forward, training_step, validation_step, on_validation_epoch_end, configure_optimizers

Residual Flows
--------------
The flow built when ``theta_transform``, ``x_transform`` or ``linear_residual`` is set (zuko flows only); see
:doc:`../getting_started/training`.

.. automodule:: mach3sbitools.inference.residual_flow
   :members: build_residual_flow_builder, LinearResidual, XEmbedding
