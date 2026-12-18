"""
The x transform, the logit to the prior box and the linear-Gaussian first layer.
"""

import math

import pytest
import torch
from sbi.utils import BoxUniform

from mach3sbitools.inference.residual_flow import (
    LinearResidual,
    build_residual_flow_builder,
)

torch.manual_seed(0)
N_THETA, N_X = 2, 3


def _linear_gaussian_data(n: int, generator: torch.Generator):
    """theta = A x + b + noise with a known correlated noise covariance."""
    x = torch.rand(n, N_X, generator=generator) * 4
    a = torch.tensor([[0.3, -0.2], [0.1, 0.25], [-0.15, 0.05]])
    b = torch.tensor([0.1, -0.2])
    tril = torch.tensor([[0.10, 0.0], [0.05, 0.08]])
    noise = torch.randn(n, N_THETA, generator=generator) @ tril.T
    return x @ a + b + noise, x, a, b, tril


def _box():
    return BoxUniform(low=-3 * torch.ones(N_THETA), high=3 * torch.ones(N_THETA))


def _build(theta, x, **options):
    defaults = dict(
        theta_transform="logit",
        x_transform="none",
        linear_residual=True,
        logit_min_ratio=0.0,
    )
    defaults.update(options)
    builder = build_residual_flow_builder(
        "zuko_maf", _box(), hidden_features=16, num_transforms=2, **defaults
    )
    return builder(theta, x)


def test_linear_residual_recovers_known_model():
    g = torch.Generator().manual_seed(1)
    theta, x, a, b, tril = _linear_gaussian_data(200_000, g)
    layer = LinearResidual(theta, x)
    torch.testing.assert_close(layer.weight, a, atol=3e-3, rtol=0)
    torch.testing.assert_close(layer.bias, b, atol=5e-3, rtol=0)
    torch.testing.assert_close(layer.tril, tril, atol=2e-3, rtol=0)


def test_linear_residual_is_identity_on_degenerate_batch():
    """The all-zero batch a checkpoint is rebuilt from."""
    layer = LinearResidual(torch.zeros(2, N_THETA), torch.zeros(2, N_X))
    torch.testing.assert_close(layer.tril, torch.eye(N_THETA))
    assert torch.count_nonzero(layer.weight) == 0


def test_transform_round_trip():
    g = torch.Generator().manual_seed(2)
    theta, x, *_ = _linear_gaussian_data(5000, g)
    est = _build(theta, x)
    with torch.no_grad():
        c = est.embedding_net(x[:100])
        t = est.net(c).transform
        back = t.inv(t(theta[:100]))
    torch.testing.assert_close(back, theta[:100], atol=1e-4, rtol=0)


@pytest.mark.parametrize("linear_residual", [True, False])
def test_density_integrates_to_one_in_box(linear_residual):
    """Checks every log-det term: the logit, the whitening and the flow layers."""
    g = torch.Generator().manual_seed(3)
    theta, x, *_ = _linear_gaussian_data(5000, g)
    est = _build(theta, x, linear_residual=linear_residual)
    # A fixed observation and a fine grid over the posterior's region of the box
    grid = torch.linspace(-2.999, 2.999, 1201)
    t0, t1 = torch.meshgrid(grid, grid, indexing="ij")
    pts = torch.stack([t0.reshape(-1), t1.reshape(-1)], -1)
    with torch.no_grad():
        lp = est.log_prob(pts.unsqueeze(1), x[:1]).squeeze(1)
    cell = (grid[1] - grid[0]) ** 2
    total = float(torch.exp(lp).sum() * cell)
    assert total == pytest.approx(1.0, abs=0.02)


def test_samples_stay_in_prior_box():
    g = torch.Generator().manual_seed(4)
    theta, x, *_ = _linear_gaussian_data(5000, g)
    est = _build(theta, x)
    with torch.no_grad():
        s = est.sample((2000,), condition=x[:5])
    assert s.shape == (2000, 5, N_THETA)
    assert bool(((s > -3) & (s < 3)).all())


def test_checkpoint_round_trip():
    """Loading rebuilds from an all-zero batch, then restores the buffers."""
    g = torch.Generator().manual_seed(5)
    theta, x, *_ = _linear_gaussian_data(5000, g)
    est = _build(theta, x, x_transform="log1p")
    reloaded = _build(torch.zeros(2, N_THETA), torch.zeros(2, N_X), x_transform="log1p")
    reloaded.load_state_dict(est.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(
            reloaded.log_prob(theta[:50].unsqueeze(0), x[:50]),
            est.log_prob(theta[:50].unsqueeze(0), x[:50]),
        )


def test_short_training_reaches_true_nll():
    """On linear-Gaussian data the flow only has to learn the identity."""
    g = torch.Generator().manual_seed(6)
    theta, x, _, _, tril = _linear_gaussian_data(40_000, g)
    est = _build(theta, x)
    opt = torch.optim.Adam(est.parameters(), lr=1e-3)
    for _ in range(300):
        idx = torch.randint(0, len(theta), (1024,), generator=g)
        loss = est.loss(theta[idx], x[idx]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    # True NLL of the conditional Gaussian (the box is many sigma away)
    true_nll = float(torch.log(torch.diagonal(tril)).sum()) + 0.5 * N_THETA * (
        1 + math.log(2 * math.pi)
    )
    with torch.no_grad():
        held_out = float(est.loss(theta[-5000:], x[-5000:]).mean())
    assert held_out == pytest.approx(true_nll, abs=0.05)


def test_rejects_classic_flows():
    with pytest.raises(ValueError, match="zuko"):
        build_residual_flow_builder(
            "maf",
            _box(),
            theta_transform="logit",
            x_transform="none",
            linear_residual=True,
        )


def test_handler_trains_saves_and_reloads(
    prior_save, merged_data_dir, posterior_config, training_config, tmp_path
):
    """Through InferenceHandler: train, then load the checkpoint for inference."""
    from dataclasses import replace

    from mach3sbitools.inference import InferenceHandler

    cfg = replace(
        posterior_config,
        model="zuko_maf",
        theta_transform="logit",
        x_transform="log1p",
        linear_residual=True,
    )
    train_cfg = replace(
        training_config, save_path=tmp_path / "residual.ckpt", max_epochs=2
    )
    handler = InferenceHandler(prior_save)
    handler.set_dataset(merged_data_dir)
    handler.create_posterior(cfg)
    handler.train_posterior(train_cfg, model_config=cfg)
    theta, x = handler.dataset[:20]

    loaded = InferenceHandler(prior_save)
    loaded.load_posterior(train_cfg.save_path)
    with torch.no_grad():
        torch.testing.assert_close(
            loaded._density_estimator.cpu().log_prob(theta.unsqueeze(0), x),
            handler._density_estimator.cpu().log_prob(theta.unsqueeze(0), x),
        )
    samples = loaded.sample_posterior(200, x[0].numpy(), show_progress_bars=False)
    assert bool(loaded.prior.check_bounds(samples).all())


@pytest.mark.parametrize("model", ["zuko_maf", "zuko_nsf"])
def test_untrained_model_is_the_linear_gaussian_fit(model):
    """With the flow layers starting as the identity, nothing scrambles the fit."""
    g = torch.Generator().manual_seed(7)
    theta, x, *_ = _linear_gaussian_data(50_000, g)
    builder = build_residual_flow_builder(
        model,
        _box(),
        theta_transform="none",
        x_transform="none",
        linear_residual=True,
        hidden_features=16,
        num_transforms=2,
    )
    est = builder(theta, x)
    layer = LinearResidual(theta, x)
    with torch.no_grad():
        lp = est.log_prob(theta[:200].unsqueeze(0), x[:200])[0]
        cov = layer.tril @ layer.tril.T
        expected = torch.distributions.MultivariateNormal(
            x[:200] @ layer.weight + layer.bias, covariance_matrix=cov
        ).log_prob(theta[:200])
    # The z-scoring of theta before the fit changes nothing but parametrisation
    torch.testing.assert_close(lp, expected, atol=2e-3, rtol=0)


def test_logit_only_for_barely_constrained_parameters():
    """theta_0 is set by x, theta_1 is noise: only theta_1 gets the logit."""
    g = torch.Generator().manual_seed(8)
    x = torch.rand(20_000, N_X, generator=g) * 4
    theta = torch.stack(
        [
            x[:, 0] * 0.5 - 1 + 0.01 * torch.randn(20_000, generator=g),
            torch.rand(20_000, generator=g) * 6 - 3,
        ],
        dim=-1,
    )
    builder = build_residual_flow_builder(
        "zuko_maf",
        _box(),
        theta_transform="logit",
        x_transform="none",
        linear_residual=True,
        hidden_features=16,
        num_transforms=2,
    )
    est = builder(theta, x)
    first = est.net.transform.transforms[0]()
    assert first.bounded.tolist() == [False, True]


def test_linear_fit_survives_constant_columns():
    """Constant x bins make the design rank deficient; the fit must not care."""
    g = torch.Generator().manual_seed(9)
    theta, x, a, _, _ = _linear_gaussian_data(50_000, g)
    c = torch.cat([x, torch.zeros(len(x), 4), x[:, :1] * 0], dim=1)
    layer = LinearResidual(theta, c)
    torch.testing.assert_close(layer.weight[:N_X], a, atol=5e-3, rtol=0)
    assert torch.count_nonzero(layer.weight[N_X:]) == 0


@pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.backends.mps.is_available()),
    reason="needs a GPU",
)
def test_builds_with_prior_on_gpu():
    """InferenceHandler puts the prior on the GPU; building must not mix devices."""
    device = "cuda" if torch.cuda.is_available() else "mps"
    g = torch.Generator().manual_seed(10)
    theta, x, *_ = _linear_gaussian_data(5000, g)
    prior = BoxUniform(
        low=-3 * torch.ones(N_THETA, device=device),
        high=3 * torch.ones(N_THETA, device=device),
        device=device,
    )
    builder = build_residual_flow_builder(
        "zuko_maf",
        prior,
        theta_transform="logit",
        x_transform="log1p",
        linear_residual=True,
        logit_min_ratio=0.0,
        hidden_features=16,
        num_transforms=2,
    )
    est = builder(theta.to(device), x.to(device)).to(device)
    with torch.no_grad():
        lp = est.log_prob(theta[:10].to(device).unsqueeze(0), x[:10].to(device))
        s = est.sample((50,), condition=x[:3].to(device))
    assert bool(torch.isfinite(lp).all())
    assert s.device.type == device


def test_logit_for_parameters_whose_prior_reaches_a_bound():
    """
    theta_0 is set by x but its prior piles up at the lower bound; theta_1 is
    set by x and its prior is a Gaussian far inside the box. With the edge
    rule theta_0 gets the logit, theta_1 does not; without it, neither.
    """
    g = torch.Generator().manual_seed(9)
    n = 20_000
    x = torch.rand(n, N_X, generator=g) * 4
    theta = torch.stack(
        [
            -3 + x[:, 0] * 0.5 + 0.01 * torch.rand(n, generator=g),  # in [-3, -1]
            0.3 * torch.randn(n, generator=g) + 0.4 * x[:, 1],
        ],
        dim=-1,
    )

    def mask(edge):
        builder = build_residual_flow_builder(
            "zuko_maf",
            _box(),
            theta_transform="logit",
            x_transform="none",
            linear_residual=True,
            logit_edge_mass=edge,
            hidden_features=16,
            num_transforms=2,
        )
        return builder(theta, x).net.transform.transforms[0]().bounded.tolist()

    assert mask(0.01) == [True, False]
    assert mask(0.0) == [False, False]
