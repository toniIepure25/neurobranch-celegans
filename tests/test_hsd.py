"""Small scientific/engineering checks for the NeuroBranch-HSD MVP."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from neurobranch.hsd import (
    HSDModel,
    PCAVARBaseline,
    VARBaseline,
    branch,
    crps_gaussian,
    evaluate_model,
    generate_linear_var,
    load_array,
    train_model,
)


def _linear_data(n_steps: int = 900, n_neurons: int = 8, seed: int = 5) -> dict:
    return generate_linear_var(
        n_steps=n_steps,
        n_neurons=n_neurons,
        noise=0.1,
        spectral_radius=0.9,
        tau=3.0,
        obs_noise=0.03,
        seed=seed,
    )


def test_forward_shapes_and_parameter_budget() -> None:
    torch.manual_seed(0)
    model = HSDModel(64, dz=8, n_bases=3, hidden=64, kernel_length=12)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 200_000
    assert n_params == 50_621

    y = torch.randn(2, 24, 64)
    out = model.eval()(y)
    assert out["y_hat"].shape == (2, 24, 64)
    assert out["x_hat"].shape == (2, 24, 64)
    assert out["z"].shape == (2, 24, 8)
    assert out["z_mean"].shape == (2, 24, 8)
    assert out["z_logvar"].shape == (2, 24, 8)
    assert out["r"].shape == (2, 24, 64)
    assert out["kl"].shape == (2, 24)
    assert out["one_step_r"].shape == (2, 23, 64)
    assert out["one_step_z"].shape == (2, 23, 8)
    assert out["one_step_x"].shape == (2, 23, 64)
    assert out["one_step_y"].shape == (2, 23, 64)
    assert torch.isfinite(out["y_hat"]).all()


def test_encoder_is_causal() -> None:
    torch.manual_seed(1)
    model = HSDModel(8, dz=3, n_bases=2, hidden=16, kernel_length=5).eval()
    y = torch.randn(1, 20, 8)
    perturbed = y.clone()
    perturbed[:, 12:] += 25.0

    before = model(y)
    after = model(perturbed)
    # Everything at or before t=11 must be identical; x_{t+1..T} is invisible.
    for key in ("z", "z_mean", "r", "x_hat", "y_hat"):
        assert torch.allclose(before[key][:, :12], after[key][:, :12], atol=1e-7), key
    assert torch.allclose(before["one_step_r"][:, :11], after["one_step_r"][:, :11], atol=1e-7)
    # Sanity check that the perturbation really changed the future.
    assert not torch.allclose(before["z"][:, 12:], after["z"][:, 12:])


def test_training_is_deterministic_under_seed() -> None:
    data = _linear_data(n_steps=300, seed=3)

    def run() -> tuple[HSDModel, dict]:
        torch.manual_seed(0)
        model = HSDModel(8, dz=4, n_bases=2, hidden=16, kernel_length=6)
        history = train_model(
            model,
            data,
            epochs=4,
            batch_size=8,
            window=40,
            seed=7,
            rollout_steps=2,
        )
        return model, history

    model_a, hist_a = run()
    model_b, hist_b = run()
    assert hist_a["train_loss"] == hist_b["train_loss"]
    assert hist_a["val_loss"] == hist_b["val_loss"]
    y = torch.randn(1, 20, 8)
    with torch.no_grad():
        assert torch.allclose(model_a(y)["y_hat"], model_b(y)["y_hat"])


def test_spectral_radius_control_keeps_rollouts_bounded() -> None:
    torch.manual_seed(2)
    rho = 0.9
    model = HSDModel(8, dz=3, n_bases=2, hidden=16, spectral_radius=rho).eval()
    # Deliberately adversarial transition parameters.
    with torch.no_grad():
        model.A0.copy_(10.0 * torch.randn(8, 8))
    z = torch.randn(32, 3)
    a = model.transition_matrix(z)
    max_row_abs_sum = a.abs().sum(dim=-1).max().item()
    assert max_row_abs_sum <= rho + 1e-6
    assert np.isfinite(max_row_abs_sum)

    rollout = model.rollout_from_state(torch.randn(2, 3), torch.randn(2, 8), 80)
    assert torch.isfinite(rollout["r"]).all()
    assert torch.isfinite(rollout["x"]).all()
    assert rollout["r"].abs().max().item() < 1e3


def test_var_beats_hsd_on_linear_var() -> None:
    data = _linear_data(n_steps=900, seed=5)
    train = data["y"][:700]
    test = data["y"][700:]

    var = VARBaseline(lags=1, ridge=1e-4).fit(train)
    var_pred = var.one_step_predictions(test)
    var_mse = float(np.mean((var_pred - test[1:]) ** 2))

    torch.manual_seed(0)
    model = HSDModel(8, dz=4, n_bases=2, hidden=32, kernel_length=12)
    train_model(
        model,
        train,
        epochs=40,
        batch_size=16,
        window=48,
        seed=0,
        rollout_steps=2,
    )
    with torch.no_grad():
        hsd_pred = model(torch.as_tensor(test))["y_hat"].numpy()
    hsd_mse = float(np.mean((hsd_pred - test) ** 2))
    assert var_mse < hsd_mse, (var_mse, hsd_mse)
    # The PCA baseline must at least fit the same interface, not necessarily win.
    pca = PCAVARBaseline(n_components=4, lags=1, ridge=1e-4).fit(train)
    assert pca.predict(test[:40], horizon=3).shape == (3, 8)


def test_crps_gaussian_matches_closed_form() -> None:
    value = float(crps_gaussian(np.array([0.0]), np.array([1.0]), np.array([0.0]))[0])
    # CRPS of N(0,1) at its median: 2/sqrt(2*pi) - 1/sqrt(pi).
    expected = 2.0 / math.sqrt(2.0 * math.pi) - 1.0 / math.sqrt(math.pi)
    assert value == pytest.approx(expected, abs=1e-10)
    # Vectorised call and a non-zero observation stay finite.
    values = crps_gaussian(np.zeros(4), np.ones(4), np.array([0.0, 0.5, -1.0, 2.0]))
    assert values.shape == (4,)
    assert np.isfinite(values).all()


def test_gradients_flow_to_every_active_component() -> None:
    torch.manual_seed(3)
    model = HSDModel(8, dz=3, n_bases=2, hidden=16, kernel_length=6)
    model.train()
    y = torch.randn(2, 18, 8)
    out = model(y)
    loss = out["y_hat"].pow(2).mean() + out["kl"].mean() + out["one_step_r"].pow(2).mean()
    loss.backward()

    named = dict(model.named_parameters())
    required = [
        "encoder.weight_ih_l0",
        "to_z.weight",
        "to_r.weight",
        "decoder_z.0.weight",
        "A0",
        "context_map.weight",
        "residual_mlp.2.weight",
        "observation.log_tau",
    ]
    for name in required:
        grad = named[name].grad
        assert grad is not None, name
        assert torch.isfinite(grad).all(), name
    assert named["encoder.weight_ih_l0"].grad.abs().sum() > 0
    assert named["residual_mlp.2.weight"].grad.abs().sum() > 0


def test_exact_ablation_switches() -> None:
    torch.manual_seed(4)
    ablated = HSDModel(
        8,
        dz=3,
        n_bases=2,
        hidden=16,
        context_dependent=False,
        nonlinear_residual=False,
    )
    assert ablated.context_map is None
    assert ablated.basis_u is None
    assert ablated.residual_mlp is None
    z1 = torch.randn(4, 3)
    z2 = 10.0 * torch.randn(4, 3)
    a1 = ablated.transition_matrix(z1)
    a2 = ablated.transition_matrix(z2)
    assert torch.allclose(a1, a2)
    r = torch.randn(4, 8)
    assert torch.equal(ablated.residual_correction(r, z1), torch.zeros_like(r))
    assert not any(key.startswith("context_map") for key in ablated.state_dict())
    assert not any(key.startswith("residual_mlp") for key in ablated.state_dict())

    full = HSDModel(8, dz=3, n_bases=2, hidden=16)
    with torch.no_grad():
        full.A0.copy_(ablated.A0)
    # The context map is zero-initialised, so the model starts exactly at the
    # "no context dependence" limit and can only move away when trained.
    assert torch.allclose(full.transition_matrix(z1), full.transition_matrix(z2))
    assert torch.equal(full.residual_correction(r, z1), torch.zeros_like(r))


def test_branch_shapes_and_seed_reproducibility() -> None:
    torch.manual_seed(5)
    model = HSDModel(8, dz=3, n_bases=2, hidden=16, kernel_length=6).eval()
    data = _linear_data(n_steps=300, seed=8)
    first = branch(model, data["y"], 150, 8, n_branches=6, seed=11)
    second = branch(model, data["y"], 150, 8, n_branches=6, seed=11)
    assert first["y"].shape == (6, 8, 8)
    assert first["x"].shape == (6, 8, 8)
    assert first["z"].shape == (6, 8, 3)
    assert np.isfinite(first["y"]).all()
    assert np.allclose(first["y"], second["y"])


def test_real_array_loader_and_validation(tmp_path) -> None:
    arr = np.arange(120, dtype=np.float32).reshape(30, 4)
    path = tmp_path / "traces.npy"
    np.save(path, arr)
    loaded = load_array(path)
    assert loaded["y"].shape == (30, 4)
    assert np.allclose(loaded["y"], arr)
    standardized = load_array(arr, standardize=True)
    assert np.allclose(standardized["y"].mean(axis=0), 0.0, atol=1e-5)

    bad = arr.copy()
    bad[3, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        load_array(bad)
    with pytest.raises(ValueError, match=r"\[T, N\]"):
        load_array(np.zeros((2, 3, 4), dtype=np.float32))


def test_evaluation_report_and_coverage_bounds() -> None:
    torch.manual_seed(6)
    model = HSDModel(8, dz=3, n_bases=2, hidden=16, kernel_length=6).eval()
    data = _linear_data(n_steps=400, seed=9)
    report = evaluate_model(model, data, [100, 200, 300], horizons=(1, 5, 10), n_samples=6, seed=2)
    for key in ("r2", "mse", "crps", "energy_score"):
        assert set(report[key]) == {"1", "5", "10"}
        assert all(np.isfinite(list(report[key].values())))
    for level in ("50", "90"):
        assert set(report["coverage"][level]) == {"1", "5", "10"}
        assert all(0.0 <= value <= 1.0 for value in report["coverage"][level].values())
