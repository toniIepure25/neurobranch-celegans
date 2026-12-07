"""Deterministic CPU training loop for :class:`neurobranch.hsd.model.HSDModel`."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .model import HSDModel

__all__ = ["train_model"]


def _extract_sequence(data: Any) -> np.ndarray:
    if isinstance(data, dict):
        y = data.get("y")
        if y is None:
            raise KeyError("data mapping must contain 'y'")
    else:
        y = data
    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected [T, N] sequence, got {arr.shape}")
    if arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError("sequence must have T >= 2 and N >= 1")
    if not np.isfinite(arr).all():
        raise ValueError("sequence contains non-finite values")
    return arr


def _rollout_loss(
    model: HSDModel,
    y_batch: torch.Tensor,
    forward_out: dict[str, torch.Tensor],
    steps: int,
    start: int,
) -> torch.Tensor:
    """Free-running observation loss from one shared origin per batch."""
    z0 = forward_out["z"][:, start]
    r0 = forward_out["r"][:, start]
    x_hist = forward_out["x_hat"][:, : start + 1]
    rollout = model.rollout_from_state(z0, r0, steps, sample=False)
    x_all = torch.cat((x_hist, rollout["x"]), dim=1)
    y_pred = model.observation(x_all)[:, -steps:]
    target = y_batch[:, start + 1 : start + 1 + steps]
    return F.mse_loss(y_pred, target)


def _batch_loss(
    model: HSDModel,
    y_batch: torch.Tensor,
    *,
    kl_weight: float,
    rollout_steps: int,
    rollout_weight: float,
    dyn_weight: float,
    one_step_weight: float,
    rollout_start: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    out = model(y_batch, sample=model.training)
    recon = F.mse_loss(out["y_hat"], y_batch)
    kl = out["kl"].mean()
    total = recon + float(kl_weight) * kl
    metrics = {
        "recon": float(recon.detach()),
        "kl": float(kl.detach()),
    }
    if y_batch.shape[1] > 1 and one_step_weight != 0.0:
        one_step = F.mse_loss(out["one_step_y"], y_batch[:, 1:])
        total = total + float(one_step_weight) * one_step
        metrics["one_step"] = float(one_step.detach())
    if y_batch.shape[1] > 1 and dyn_weight != 0.0:
        # Detach the latent target: the encoder should not be rewarded for
        # making its own residual trivially smooth.
        dyn = F.mse_loss(out["one_step_r"], out["r"][:, 1:].detach())
        total = total + float(dyn_weight) * dyn
        metrics["dyn"] = float(dyn.detach())
    if rollout_steps > 0:
        if rollout_start < 0 or rollout_start + rollout_steps >= y_batch.shape[1]:
            raise ValueError("rollout window is outside the training batch")
        roll = _rollout_loss(model, y_batch, out, rollout_steps, rollout_start)
        total = total + float(rollout_weight) * roll
        metrics["rollout"] = float(roll.detach())
    metrics["total"] = float(total.detach())
    return total, metrics


def _validation_loss(
    model: HSDModel,
    y: torch.Tensor,
    windows: list[int],
    window: int,
    *,
    kl_weight: float,
    rollout_steps: int,
    rollout_weight: float,
    dyn_weight: float,
    one_step_weight: float,
    batch_size: int,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for offset in range(0, len(windows), batch_size):
            idx = windows[offset : offset + batch_size]
            yb = torch.stack([y[i : i + window] for i in idx], dim=0)
            start = max(0, (window - rollout_steps - 1) // 2)
            _, metrics = _batch_loss(
                model,
                yb,
                kl_weight=kl_weight,
                rollout_steps=rollout_steps,
                rollout_weight=rollout_weight,
                dyn_weight=dyn_weight,
                one_step_weight=one_step_weight,
                rollout_start=start,
            )
            losses.append(metrics["total"])
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def train_model(
    model: HSDModel,
    data: Any,
    *,
    epochs: int = 50,
    batch_size: int = 16,
    window: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
    rollout_steps: int = 3,
    kl_weight: float = 1e-3,
    rollout_weight: float = 1.0,
    dyn_weight: float = 0.1,
    one_step_weight: float = 0.5,
    grad_clip: float = 1.0,
    val_fraction: float = 0.2,
    val_data: Any | None = None,
    standardize: bool = False,
    stride: int | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Train ``model`` in place and return a serialisable history.

    The objective is

    ``MSE(y_hat, y) + kl_weight * KL(q(z_t) || p(z_t | z_{t-1}))
      + dyn_weight * MSE(r_{t+1}, A(z_t)r_t + g)
      + rollout_weight * MSE(y_{t+1:t+K}, free-running rollout)``.

    Training is deterministic for a fixed seed and CPU environment.  The
    validation split is the contiguous tail unless ``val_data`` is supplied.
    """
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if batch_size < 1 or window < 2:
        raise ValueError("batch_size must be >= 1 and window >= 2")
    if rollout_steps < 0:
        raise ValueError("rollout_steps must be non-negative")
    if rollout_steps + 1 >= window:
        raise ValueError("window must be longer than rollout_steps + 1")
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must lie in [0, 1)")

    y_all = _extract_sequence(data)
    if y_all.shape[1] != model.n_neurons:
        raise ValueError(f"data has {y_all.shape[1]} neurons, model expects {model.n_neurons}")

    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    if standardize:
        mean = y_all.mean(axis=0)
        std = np.maximum(y_all.std(axis=0), 1e-6)
        y_all = ((y_all - mean) / std).astype(np.float32)

    if val_data is not None:
        y_val_np = _extract_sequence(val_data)
        if y_val_np.shape[1] != model.n_neurons:
            raise ValueError("validation data neuron count does not match the model")
        if standardize:
            assert mean is not None and std is not None
            y_val_np = ((y_val_np - mean) / std).astype(np.float32)
        y_train_np = y_all
        y_val_np = y_val_np
    else:
        n_train = int(round(y_all.shape[0] * (1.0 - val_fraction)))
        n_train = max(window + 2, min(n_train, y_all.shape[0] - window - 2))
        if n_train >= y_all.shape[0]:
            raise ValueError("sequence is too short for the requested window and split")
        y_train_np = y_all[:n_train]
        y_val_np = y_all[n_train:]

    if y_train_np.shape[0] < window:
        raise ValueError("training segment is shorter than one window")
    if y_val_np.shape[0] < window:
        # Fall back to a deterministic training window for validation rather
        # than silently reporting a training loss as validation.
        y_val_np = y_train_np[-window:]

    y_train = torch.as_tensor(y_train_np)
    y_val = torch.as_tensor(y_val_np)
    n_train = y_train.shape[0]
    n_val = y_val.shape[0]
    if stride is None:
        stride = max(1, window // 2)
    train_starts = np.arange(0, n_train - window + 1, stride, dtype=np.int64)
    if train_starts.size == 0:
        train_starts = np.array([0], dtype=np.int64)
    n_val_windows = min(8, max(1, (n_val - window) // stride + 1))
    val_starts = np.unique(
        np.linspace(0, max(0, n_val - window), n_val_windows).astype(np.int64)
    ).tolist()

    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))

    history: dict[str, Any] = {
        "train_loss": [],
        "val_loss": [],
        "recon": [],
        "kl": [],
        "dyn": [],
        "one_step": [],
        "rollout": [],
        "config": {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "window": int(window),
            "lr": float(lr),
            "seed": int(seed),
            "rollout_steps": int(rollout_steps),
            "kl_weight": float(kl_weight),
            "rollout_weight": float(rollout_weight),
            "dyn_weight": float(dyn_weight),
            "one_step_weight": float(one_step_weight),
            "grad_clip": float(grad_clip),
            "standardize": bool(standardize),
            "stride": int(stride),
        },
        "normalization": {
            "mean": mean.tolist() if mean is not None else None,
            "std": std.tolist() if std is not None else None,
        },
        "n_train_steps": int(n_train),
        "n_val_steps": int(n_val),
    }

    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    model.train()
    for epoch in range(epochs):
        perm = rng.permutation(train_starts)
        epoch_totals: list[float] = []
        epoch_parts: dict[str, list[float]] = {
            "recon": [],
            "kl": [],
            "dyn": [],
            "one_step": [],
            "rollout": [],
        }
        for offset in range(0, len(perm), batch_size):
            idx = perm[offset : offset + batch_size]
            yb = torch.stack([y_train[int(i) : int(i) + window] for i in idx], dim=0)
            rollout_start = int(rng.integers(0, window - rollout_steps - 1))
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = _batch_loss(
                model,
                yb,
                kl_weight=kl_weight,
                rollout_steps=rollout_steps,
                rollout_weight=rollout_weight,
                dyn_weight=dyn_weight,
                one_step_weight=one_step_weight,
                rollout_start=rollout_start,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch + 1}")
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            epoch_totals.append(metrics["total"])
            for key in epoch_parts:
                if key in metrics:
                    epoch_parts[key].append(metrics[key])

        train_loss = float(np.mean(epoch_totals))
        val_loss = _validation_loss(
            model,
            y_val,
            val_starts,
            window,
            kl_weight=kl_weight,
            rollout_steps=rollout_steps,
            rollout_weight=rollout_weight,
            dyn_weight=dyn_weight,
            one_step_weight=one_step_weight,
            batch_size=batch_size,
        )
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        for key, values in epoch_parts.items():
            history[key].append(float(np.mean(values)) if values else float("nan"))
        if np.isfinite(val_loss) and val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
        if verbose and ((epoch + 1) % max(1, epochs // 10) == 0 or epoch == 0):
            print(f"epoch {epoch + 1:4d}/{epochs}  train={train_loss:.5f}  val={val_loss:.5f}")

    # Restore the best validation checkpoint; this is still deterministic.
    if np.isfinite(best_val):
        model.load_state_dict(best_state)
    history["best_val_loss"] = float(best_val) if np.isfinite(best_val) else None
    history["best_epoch"] = int(np.argmin(history["val_loss"])) + 1
    model.eval()
    return history
