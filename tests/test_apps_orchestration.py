"""
Tests for the apps that wire a simulator, a trained posterior and a
diagnostic together. The heavy pieces are mocked: these tests check that the
right steps run for each option and that the output is written.
"""

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from mach3sbitools.apps import diagnostics as diag_app
from mach3sbitools.apps import importance_sample as is_app

COMMON = dict(
    simulator_module="dummy_simulator",
    simulator_class="DummySimulator",
    nuisance_pars=[],
    cyclical_pars=[],
    flipped_pars=[],
)


@pytest.fixture
def mocked_diag():
    with (
        patch.object(diag_app, "InferenceHandler") as handler,
        patch.object(diag_app, "compare_logl") as compare,
        patch.object(diag_app, "SBCDiagnostic") as sbc,
    ):
        yield handler, compare, sbc


def _run_diag(tmp_path, dummy_config, **flags):
    opts = dict(
        make_sbc_rank=False,
        make_expected_coverage=False,
        make_tarp=False,
        make_logl_comp=False,
    )
    opts.update(flags)
    diag_app.diagnostics_module(
        config=dummy_config,
        posterior=tmp_path / "posterior.ckpt",
        output_file=tmp_path / "plots",
        n_prior_samples=11,
        n_posterior_samples=22,
        **COMMON,
        **opts,
    )


def test_diagnostics_with_nothing_requested(tmp_path, dummy_config, mocked_diag):
    handler, compare, sbc = mocked_diag
    _run_diag(tmp_path, dummy_config)
    handler.return_value.load_posterior.assert_called_once_with(
        tmp_path / "posterior.ckpt"
    )
    assert (tmp_path / "plots").is_dir()
    # The prior goes through a private temporary file that is cleaned up, not a
    # fixed /tmp path (which does not exist on Windows).
    prior_path = Path(handler.call_args.args[0])
    assert prior_path.parent.parent == Path(tempfile.gettempdir())
    assert not prior_path.exists()
    compare.assert_not_called()
    sbc.assert_not_called()


def test_diagnostics_logl_comparison_only(tmp_path, dummy_config, mocked_diag):
    _, compare, sbc = mocked_diag
    _run_diag(tmp_path, dummy_config, make_logl_comp=True)
    compare.assert_called_once()
    assert compare.call_args.args[2] == 22
    assert compare.call_args.kwargs["save_path"] == tmp_path / "plots" / "logl_comp.pdf"
    sbc.assert_not_called()


@pytest.mark.parametrize(
    "flag,method",
    [
        ("make_sbc_rank", "rank_plot"),
        ("make_expected_coverage", "expected_coverage"),
        ("make_tarp", "tarp"),
    ],
)
def test_diagnostics_runs_each_sbc_plot(
    tmp_path, dummy_config, mocked_diag, flag, method
):
    _, _, sbc = mocked_diag
    _run_diag(tmp_path, dummy_config, **{flag: True})
    diag = sbc.return_value
    diag.create_prior_samples.assert_called_once_with(11)
    for m in ("rank_plot", "expected_coverage", "tarp"):
        called = getattr(diag, m).called
        assert called == (m == method), m
    getattr(diag, method).assert_called_once_with(22)


def test_importance_sample_writes_named_columns(tmp_path, dummy_config):
    n_samples, theta_dim = 6, 30
    draws = torch.arange(n_samples * theta_dim, dtype=torch.float32).reshape(
        n_samples, theta_dim
    )
    out = tmp_path / "is.parquet"

    with (
        patch.object(is_app, "InferenceHandler") as handler_cls,
        patch.object(is_app, "ImportanceSamplingPosterior") as sir_cls,
        patch(
            "dummy_simulator.DummySimulator.get_log_likelihood",
            lambda _self, theta: float(np.sum(theta)),
        ),
    ):
        handler = handler_cls.return_value
        handler.prior.prior_data.parameter_names = [f"t{i}" for i in range(theta_dim)]
        sir_cls.return_value.sample.return_value = draws

        is_app.importance_sample_module(
            config=dummy_config,
            output_file=out,
            n_samples=n_samples,
            oversampling_factor=4,
            max_sampling_batch=3,
            posterior=tmp_path / "posterior.ckpt",
            **COMMON,
        )

        handler.load_posterior.assert_called_once()
        handler.build_posterior.assert_called_once()
        kwargs = sir_cls.call_args.kwargs
        assert kwargs["method"] == "sir"
        assert kwargs["proposal"] is handler.posterior
        sample_kwargs = sir_cls.return_value.sample.call_args.kwargs
        assert sample_kwargs["oversampling_factor"] == 4
        assert sample_kwargs["max_sampling_batch_size"] == 3

        # The potential is the simulator log-likelihood, row by row.
        log_prob_fn = kwargs["potential_fn"]
        theta = torch.stack([torch.full((theta_dim,), 1.0), torch.arange(30.0)])
        torch.testing.assert_close(
            log_prob_fn(theta, None).double().cpu(),
            torch.tensor([30.0, 435.0], dtype=torch.double),
        )

    table = pq.read_table(out)
    assert table.column_names == [f"t{i}" for i in range(theta_dim)]
    np.testing.assert_array_equal(table.column("t1").to_numpy(), draws[:, 1].numpy())


def test_importance_sample_needs_a_posterior(tmp_path, dummy_config):
    with patch.object(is_app, "InferenceHandler") as handler_cls:
        handler_cls.return_value.posterior = None
        with pytest.raises(RuntimeError, match="No posterior"):
            is_app.importance_sample_module(
                config=dummy_config,
                output_file=tmp_path / "is.parquet",
                n_samples=1,
                oversampling_factor=1,
                max_sampling_batch=1,
                posterior=tmp_path / "posterior.ckpt",
                **COMMON,
            )
