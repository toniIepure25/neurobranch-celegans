"""Free-running simulation and stochastic branching for a fitted HSD model."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .model import HSDModel

__all__ = ["branch", "simulate"]


def _to_tensor(y: np.ndarray | torch.Tensor, model: HSDModel) -> tuple[torch.Tensor, bool]:
    if isinstance(y, torch.Tensor):
        tensor = y.to(dtype=model.A0.dtype)
    else:
        tensor = torch.as_tensor(np.asarray(y), dtype=model.A0.dtype)
    if tensor.ndim == 2:
        return tensor.unsqueeze(0), True
    if tensor.ndim != 3:
        raise ValueError("y must have shape [T, N] or [B, T, N]")
    return tensor, False


def _collect(
    z: torch.Tensor,
    r: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    squeezed: bool,
    start: int,
    horizon: int,
) -> dict[str, np.ndarray]:
    if squeezed:
        z, r, x, y = z[0], r[0], x[0], y[0]
    return {
        "y": y.detach().cpu().numpy(),
        "x": x.detach().cpu().numpy(),
        "z": z.detach().cpu().numpy(),
        "r": r.detach().cpu().numpy(),
        "start": np.int64(start),
        "horizon": np.int64(horizon),
    }


def simulate(
    model: HSDModel,
    y: np.ndarray | torch.Tensor,
    start: int,
    horizon: int,
    *,
    sample: bool = False,
    seed: int | None = None,
) -> dict[str, Any]:
    """Roll the model forward from the observation at index ``start``.

    Only ``y[: start + 1]`` is consumed.  The latent state at ``start`` is
    inferred causally; future observations are never read.  If ``sample`` is
    true, process and prior noise are drawn, otherwise the predictive mean is
    returned.
    """
    if horizon < 0:
        raise ValueError("horizon must be non-negative")
    y3, squeezed = _to_tensor(y, model)
    if start < 0 or start >= y3.shape[1]:
        raise ValueError("start is outside the sequence")
    if y3.shape[1] - start - 1 < horizon:
        raise ValueError("sequence does not contain the requested horizon from start")

    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

    with torch.no_grad():
        encoded = model.encode(y3[:, : start + 1], sample=False)
        z0 = encoded["z"][:, -1]
        r0 = encoded["r"][:, -1]
        x_hist = encoded["x_hat"]
        rollout = model.rollout_from_state(z0, r0, horizon, sample=sample, generator=generator)
        if horizon == 0:
            x_future = x_hist[:, :0]
            z_future = rollout["z"]
            r_future = rollout["r"]
            y_future = model.observation(x_hist)[:, :0]
        else:
            x_future = rollout["x"]
            z_future = rollout["z"]
            r_future = rollout["r"]
            x_all = torch.cat((x_hist, x_future), dim=1)
            y_future = model.observation(x_all)[:, -horizon:]
    return _collect(z_future, r_future, x_future, y_future, squeezed=squeezed, start=start, horizon=horizon)


def branch(
    model: HSDModel,
    y: np.ndarray | torch.Tensor,
    start: int,
    horizon: int,
    *,
    n_branches: int = 16,
    seed: int | None = None,
) -> dict[str, Any]:
    """Draw ``n_branches`` stochastic future trajectories from one prefix.

    Branches share the same causal posterior state and differ only through the
    learned process/prior noise.  This is not a causal intervention and the
    spread is not evidence of biological stochasticity.
    """
    if n_branches < 1:
        raise ValueError("n_branches must be >= 1")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    y3, squeezed = _to_tensor(y, model)
    if start < 0 or start >= y3.shape[1]:
        raise ValueError("start is outside the sequence")
    if y3.shape[1] - start - 1 < horizon:
        raise ValueError("sequence does not contain the requested horizon from start")

    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

    with torch.no_grad():
        encoded = model.encode(y3[:, : start + 1], sample=False)
        batch = y3.shape[0]
        z0 = encoded["z"][:, -1].repeat_interleave(n_branches, dim=0)
        r0 = encoded["r"][:, -1].repeat_interleave(n_branches, dim=0)
        x_hist = encoded["x_hat"].repeat_interleave(n_branches, dim=0)
        rollout = model.rollout_from_state(z0, r0, horizon, sample=True, generator=generator)
        x_all = torch.cat((x_hist, rollout["x"]), dim=1)
        y_future = model.observation(x_all)[:, -horizon:]
        if squeezed:
            z_future = rollout["z"].view(n_branches, horizon, model.dz)
            r_future = rollout["r"].view(n_branches, horizon, model.n_neurons)
            x_future = rollout["x"].view(n_branches, horizon, model.n_neurons)
            y_np = y_future.view(n_branches, horizon, model.n_neurons)
        else:
            z_future = rollout["z"].view(batch, n_branches, horizon, model.dz)
            r_future = rollout["r"].view(batch, n_branches, horizon, model.n_neurons)
            x_future = rollout["x"].view(batch, n_branches, horizon, model.n_neurons)
            y_np = y_future.view(batch, n_branches, horizon, model.n_neurons)
    return {
        "y": y_np.detach().cpu().numpy(),
        "x": x_future.detach().cpu().numpy(),
        "z": z_future.detach().cpu().numpy(),
        "r": r_future.detach().cpu().numpy(),
        "start": np.int64(start),
        "horizon": np.int64(horizon),
        "n_branches": np.int64(n_branches),
    }
