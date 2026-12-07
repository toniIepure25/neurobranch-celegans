"""Hierarchical stochastic dynamics for population neural activity.

The model in this module is intentionally small.  It separates three pieces
that are often conflated in latent neural models:

* a *causal* encoder for a slow global state ``z_t``,
* a residual state ``r_t`` with a context-dependent linear transition and an
  optional nonlinear correction,
* an explicit calcium observation operator.

The encoder never sees ``x_{t+1:T}`` when producing ``z_t`` or ``r_t``.  The
multi-step loss in :mod:`neurobranch.hsd.train` therefore has to roll the
dynamics forward rather than peeking at future encoded states.

Notation
--------
``N``      number of observed neurons
``dz``     dimension of the slow global state
``A(z)``   ``A0 + sum_k alpha_k(z) A_k``, each ``A_k = U_k V_k^T``
``g``      bounded MLP correction
``D(z)``   decoder mean for the fast residual observation
``h``      causal exponential calcium kernel

Ablation flags
--------------
``context_dependent=False`` omits ``alpha`` and every ``A_k`` from the graph;
``nonlinear_residual=False`` omits ``g``.  These are exact architectural
ablations, not soft penalties.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["CalciumObservation", "HSDModel"]


def _as_batch(y: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if y.ndim == 2:
        return y.unsqueeze(0), True
    if y.ndim != 3:
        raise ValueError(f"expected y with shape [T, N] or [B, T, N], got {tuple(y.shape)}")
    return y, False


class CalciumObservation(nn.Module):
    """Causal exponential-kernel calcium observation model.

    ``y_t = sum_{l=0}^{L-1} h_l x_{t-l} + eps_t`` with
    ``h_l ∝ exp(-l / tau)``.  The kernel is shared across neurons and
    normalised to sum to one.  A learned log standard deviation is exposed for
    predictive sampling; reconstruction returns the kernel mean only.
    """

    def __init__(
        self,
        n_neurons: int,
        *,
        kernel_length: int = 12,
        init_tau: float = 2.0,
        init_noise: float = 0.1,
    ) -> None:
        super().__init__()
        if kernel_length < 1:
            raise ValueError("kernel_length must be >= 1")
        if init_tau <= 0:
            raise ValueError("init_tau must be positive")
        self.n_neurons = int(n_neurons)
        self.kernel_length = int(kernel_length)
        self.log_tau = nn.Parameter(torch.tensor(math.log(float(init_tau))))
        self.log_noise = nn.Parameter(torch.tensor(math.log(float(init_noise))))

    @property
    def tau(self) -> torch.Tensor:
        return F.softplus(self.log_tau) + 0.05

    @property
    def noise_std(self) -> torch.Tensor:
        return F.softplus(self.log_noise) + 1e-4

    def kernel(self) -> torch.Tensor:
        lags = torch.arange(self.kernel_length, dtype=self.log_tau.dtype, device=self.log_tau.device)
        weights = torch.exp(-lags / self.tau)
        return weights / weights.sum().clamp_min(1e-12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the causal kernel to ``x`` shaped ``[B, T, N]``."""
        if x.ndim != 3:
            raise ValueError("CalciumObservation expects [B, T, N]")
        if x.shape[-1] != self.n_neurons:
            raise ValueError(f"expected {self.n_neurons} neurons, got {x.shape[-1]}")
        if self.kernel_length == 1:
            return x * self.kernel().view(1, 1, 1)
        weight = self.kernel().view(1, 1, -1).expand(self.n_neurons, 1, -1)
        padded = F.pad(x.transpose(1, 2), (self.kernel_length - 1, 0))
        filtered = F.conv1d(padded, weight, groups=self.n_neurons)
        return filtered.transpose(1, 2)


class HSDModel(nn.Module):
    """Small hierarchical stochastic latent state-space model.

    Parameters
    ----------
    n_neurons:
        Number of observed neurons ``N``.
    dz:
        Dimension of the slow global latent state.
    n_bases:
        Number ``K`` of low-rank context-dependent transition bases.
    hidden:
        Hidden width of the GRU encoder, decoder and residual MLP.
    context_dependent / nonlinear_residual:
        Exact architectural ablation switches.  See module docstring.
    basis_rank:
        Rank of each ``A_k``.  The default is deliberately low.
    spectral_radius:
        Row-sum bound used to keep ``A(z)`` stable.  Because the spectral
        radius is bounded by the infinity norm, rescaling so that every
        absolute row sum is at most this value guarantees stable linear
        dynamics.
    """

    def __init__(
        self,
        n_neurons: int,
        *,
        dz: int = 8,
        n_bases: int = 3,
        hidden: int = 64,
        context_dependent: bool = True,
        nonlinear_residual: bool = True,
        basis_rank: int = 4,
        spectral_radius: float = 0.95,
        kernel_length: int = 12,
        init_tau: float = 2.0,
        init_obs_noise: float = 0.1,
        init_process_noise: float = 0.02,
        residual_scale: float = 0.5,
    ) -> None:
        super().__init__()
        if n_neurons < 1 or dz < 1 or hidden < 1:
            raise ValueError("n_neurons, dz and hidden must be positive")
        if n_bases < 0:
            raise ValueError("n_bases must be non-negative")
        if not 0.0 < spectral_radius < 1.0:
            raise ValueError("spectral_radius must lie strictly between 0 and 1")
        if basis_rank < 1:
            raise ValueError("basis_rank must be >= 1")

        self.n_neurons = int(n_neurons)
        self.dz = int(dz)
        self.n_bases = int(n_bases)
        self.hidden = int(hidden)
        self.context_dependent = bool(context_dependent)
        self.nonlinear_residual = bool(nonlinear_residual)
        self.basis_rank = int(basis_rank)
        self.spectral_radius = float(spectral_radius)
        self.residual_scale = float(residual_scale)

        # --- causal inference -------------------------------------------------
        self.encoder = nn.GRU(self.n_neurons, self.hidden, batch_first=True)
        self.to_z = nn.Linear(self.hidden, 2 * self.dz)
        self.to_r = nn.Linear(self.hidden, self.n_neurons)

        # --- slow learned prior p(z_t | z_{t-1}) ------------------------------
        self.prior_shift = nn.Sequential(
            nn.Linear(self.dz, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.dz),
        )
        self.prior_logvar = nn.Linear(self.dz, self.dz)
        nn.init.zeros_(self.prior_shift[-1].weight)
        nn.init.zeros_(self.prior_shift[-1].bias)
        nn.init.zeros_(self.prior_logvar.weight)
        nn.init.constant_(self.prior_logvar.bias, -1.0)

        # --- decoder x_t = D(z_t) + r_t --------------------------------------
        self.decoder_z = nn.Sequential(
            nn.Linear(self.dz, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.n_neurons),
        )

        # --- context-dependent residual transition ---------------------------
        # A0 starts close to a stable persistence matrix.  Off-diagonal context
        # bases start active only after the zero-initialised alpha map moves.
        a0 = 0.8 * torch.eye(self.n_neurons) + 0.02 * torch.randn(self.n_neurons, self.n_neurons) / math.sqrt(
            self.n_neurons
        )
        self.A0 = nn.Parameter(a0)
        if self.context_dependent and self.n_bases > 0:
            self.context_map = nn.Linear(self.dz, self.n_bases)
            nn.init.zeros_(self.context_map.weight)
            nn.init.zeros_(self.context_map.bias)
            self.basis_u = nn.Parameter(0.02 * torch.randn(self.n_bases, self.n_neurons, self.basis_rank))
            self.basis_v = nn.Parameter(0.02 * torch.randn(self.n_bases, self.n_neurons, self.basis_rank))
        else:
            self.context_map = None
            self.basis_u = None
            self.basis_v = None

        # --- optional nonlinear residual correction ---------------------------
        if self.nonlinear_residual:
            self.residual_mlp = nn.Sequential(
                nn.Linear(self.n_neurons + self.dz, self.hidden),
                nn.SiLU(),
                nn.Linear(self.hidden, self.n_neurons),
            )
            nn.init.zeros_(self.residual_mlp[-1].weight)
            nn.init.zeros_(self.residual_mlp[-1].bias)
        else:
            self.residual_mlp = None

        self.observation = CalciumObservation(
            self.n_neurons,
            kernel_length=kernel_length,
            init_tau=init_tau,
            init_noise=init_obs_noise,
        )
        self.process_log_std = nn.Parameter(
            torch.full((self.n_neurons,), math.log(float(init_process_noise)))
        )

    # ------------------------------------------------------------------ utils
    def _check_neurons(self, tensor: torch.Tensor) -> None:
        if tensor.shape[-1] != self.n_neurons:
            raise ValueError(f"expected last dimension {self.n_neurons}, got {tensor.shape[-1]}")

    def transition_matrix(self, z: torch.Tensor) -> torch.Tensor:
        """Return the stable transition matrix ``A(z)``.

        ``z`` may be ``[..., dz]``; the result is ``[..., N, N]``.  Each matrix
        is rescaled so that its maximum absolute row sum is at most
        ``spectral_radius``, which bounds its spectral radius.
        """
        if z.shape[-1] != self.dz:
            raise ValueError(f"expected z last dimension {self.dz}")
        a = self.A0
        if self.context_dependent and self.context_map is not None:
            alpha = self.context_map(z)
            basis = torch.einsum("knr,kpr->knp", self.basis_u, self.basis_v)
            delta = torch.einsum("...k,knp->...np", alpha, basis)
            a = a + delta
        row_abs_sum = a.abs().sum(dim=-1, keepdim=True)
        scale = torch.clamp(self.spectral_radius / row_abs_sum.clamp_min(1e-8), max=1.0)
        return a * scale

    def residual_correction(self, r: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Bounded nonlinear correction ``g(r, z)``."""
        if self.residual_mlp is None:
            return torch.zeros_like(r)
        raw = self.residual_mlp(torch.cat((r, z), dim=-1))
        return self.residual_scale * torch.tanh(raw)

    def transition(self, r: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Mean one-step residual transition ``A(z) r + g(r, z)``."""
        a = self.transition_matrix(z)
        linear = torch.matmul(a, r.unsqueeze(-1)).squeeze(-1)
        return linear + self.residual_correction(r, z)

    def prior_params(self, z_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Learned slow prior for the next global state."""
        shift = 0.1 * torch.tanh(self.prior_shift(z_prev))
        mean = z_prev + shift
        logvar = torch.clamp(self.prior_logvar(z_prev), min=-8.0, max=2.0)
        return mean, logvar

    def initial_prior(self, batch_size: int, *, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        mean = torch.zeros(batch_size, self.dz, dtype=dtype, device=device)
        logvar = torch.zeros(batch_size, self.dz, dtype=dtype, device=device)
        return mean, logvar

    def decode(self, z: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """Decoder ``x = D(z) + r``."""
        return self.decoder_z(z) + r

    def one_step_observation(self, x_hist: torch.Tensor, x_next: torch.Tensor) -> torch.Tensor:
        """Causal one-step calcium prediction.

        ``x_hist`` is ``[B, T, N]`` reconstructed history and ``x_next`` is
        ``[B, T-1, N]`` with the predicted activity at ``t+1``.  Returns the
        prediction of ``y_{t+1}`` for every valid ``t`` using only past
        reconstructed activity plus the one-step prediction.
        """
        kernel = self.observation.kernel()
        out = kernel[0] * x_next
        horizon = x_next.shape[1]
        for lag in range(1, self.observation.kernel_length):
            if lag > horizon:
                break
            out = out.clone()
            out[:, lag - 1 :] = out[:, lag - 1 :] + kernel[lag] * x_hist[:, : horizon - lag + 1]
        return out

    def encode(
        self,
        y: torch.Tensor,
        *,
        sample: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Causally encode ``y`` into ``q(z_t | y_{<=t})`` and residual states."""
        y3, squeezed = _as_batch(y)
        self._check_neurons(y3)
        hidden, _ = self.encoder(y3)
        z_mean, z_logvar = self.to_z(hidden).chunk(2, dim=-1)
        z_logvar = torch.clamp(z_logvar, min=-8.0, max=4.0)
        if sample is None:
            sample = self.training
        if sample:
            std = torch.exp(0.5 * z_logvar)
            eps = torch.randn(z_mean.shape, dtype=z_mean.dtype, device=z_mean.device, generator=generator)
            z = z_mean + std * eps
        else:
            z = z_mean
        r = self.to_r(hidden)
        x_hat = self.decode(z, r)
        out = {
            "z": z,
            "z_mean": z_mean,
            "z_logvar": z_logvar,
            "r": r,
            "x_hat": x_hat,
            "hidden": hidden,
        }
        if squeezed:
            out = {k: v.squeeze(0) for k, v in out.items()}
        return out

    def rollout_from_state(
        self,
        z0: torch.Tensor,
        r0: torch.Tensor,
        steps: int,
        *,
        sample: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Free-run the latent dynamics for ``steps`` future steps.

        No future observation is consumed.  When ``sample`` is true, process
        noise is drawn from the learned residual scale and the learned prior.
        """
        if steps < 0:
            raise ValueError("steps must be non-negative")
        if z0.ndim == 1:
            z0 = z0.unsqueeze(0)
        if r0.ndim == 1:
            r0 = r0.unsqueeze(0)
        self._check_neurons(r0)
        z = z0
        r = r0
        zs: list[torch.Tensor] = []
        rs: list[torch.Tensor] = []
        xs: list[torch.Tensor] = []
        for _ in range(steps):
            z_mean, z_logvar = self.prior_params(z)
            r_mean = self.transition(r, z)
            if sample:
                z_eps = torch.randn(z_mean.shape, dtype=z_mean.dtype, device=z_mean.device, generator=generator)
                r_eps = torch.randn(r_mean.shape, dtype=r_mean.dtype, device=r_mean.device, generator=generator)
                z = z_mean + torch.exp(0.5 * z_logvar) * z_eps
                r = r_mean + self.process_log_std.exp() * r_eps
            else:
                z = z_mean
                r = r_mean
            zs.append(z)
            rs.append(r)
            xs.append(self.decode(z, r))
        if steps == 0:
            shape = (z0.shape[0], 0, self.dz)
            empty_x = torch.empty(z0.shape[0], 0, self.n_neurons, dtype=z0.dtype, device=z0.device)
            return {
                "z": torch.empty(shape, dtype=z0.dtype, device=z0.device),
                "r": torch.empty(z0.shape[0], 0, self.n_neurons, dtype=z0.dtype, device=z0.device),
                "x": empty_x,
            }
        return {"z": torch.stack(zs, dim=1), "r": torch.stack(rs, dim=1), "x": torch.stack(xs, dim=1)}

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        batch: torch.Tensor | dict[str, Any],
        *,
        sample: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run causal inference, reconstruction and one-step latent prediction.

        ``batch`` may be a tensor ``[B, T, N]`` or a mapping with key ``"y"``
        (and optionally ``"x"``).  Only ``"y"`` is used by the model.

        Returns
        -------
        dict with
            ``y_hat``        ``[B, T, N]`` calcium reconstruction
            ``x_hat``        ``[B, T, N]`` underlying-activity reconstruction
            ``z``            ``[B, T, dz]`` posterior sample/mean
            ``z_mean``       ``[B, T, dz]``
            ``z_logvar``     ``[B, T, dz]``
            ``r``            ``[B, T, N]`` encoded residual state
            ``prior_mean``   ``[B, T, dz]`` learned-prior means
            ``prior_logvar`` ``[B, T, dz]``
            ``kl``           ``[B, T]`` per-step Gaussian KL
            ``one_step_r``   ``[B, T-1, N]`` dynamic one-step residual means
            ``one_step_z``   ``[B, T-1, dz]`` prior means used for those steps
            ``one_step_x``   ``[B, T-1, N]`` decoded one-step predictions
            ``obs_std``      scalar observation-noise standard deviation
        """
        if isinstance(batch, dict):
            y = batch.get("y")
            if y is None:
                raise KeyError("batch mapping must contain 'y'")
        else:
            y = batch
        if not isinstance(y, torch.Tensor):
            y = torch.as_tensor(y, dtype=self.A0.dtype)
        y3, squeezed = _as_batch(y)
        self._check_neurons(y3)
        if y3.shape[1] < 1:
            raise ValueError("sequence must contain at least one time step")

        encoded = self.encode(y3, sample=sample, generator=generator)
        z = encoded["z"]
        r = encoded["r"]
        z_mean = encoded["z_mean"]
        z_logvar = encoded["z_logvar"]

        prior_means: list[torch.Tensor] = []
        prior_logvars: list[torch.Tensor] = []
        first_mean, first_logvar = self.initial_prior(y3.shape[0], dtype=y3.dtype, device=y3.device)
        prior_means.append(first_mean)
        prior_logvars.append(first_logvar)
        for t in range(1, y3.shape[1]):
            m, lv = self.prior_params(z[:, t - 1])
            prior_means.append(m)
            prior_logvars.append(lv)
        prior_mean = torch.stack(prior_means, dim=1)
        prior_logvar = torch.stack(prior_logvars, dim=1)

        kl = 0.5 * (
            prior_logvar
            - z_logvar
            + (torch.exp(z_logvar) + (z_mean - prior_mean).pow(2)) / torch.exp(prior_logvar)
            - 1.0
        ).sum(dim=-1)
        x_hat = self.decode(z, r)
        y_hat = self.observation(x_hat)

        if y3.shape[1] > 1:
            z_src = z[:, :-1]
            r_src = r[:, :-1]
            one_step_r = self.transition(r_src, z_src)
            one_step_z = prior_mean[:, 1:]
            one_step_x = self.decode(one_step_z, one_step_r)
            one_step_y = self.one_step_observation(x_hat, one_step_x)
        else:
            one_step_r = r[:, :0]
            one_step_z = z[:, :0]
            one_step_x = x_hat[:, :0]
            one_step_y = y_hat[:, :0]

        out = {
            "y_hat": y_hat,
            "x_hat": x_hat,
            "z": z,
            "z_mean": z_mean,
            "z_logvar": z_logvar,
            "r": r,
            "prior_mean": prior_mean,
            "prior_logvar": prior_logvar,
            "kl": kl,
            "kl_loss": kl.mean(),
            "one_step_r": one_step_r,
            "one_step_z": one_step_z,
            "one_step_x": one_step_x,
            "one_step_y": one_step_y,
            "obs_std": self.observation.noise_std,
        }
        if squeezed:
            out = {k: (v.squeeze(0) if torch.is_tensor(v) and v.ndim >= 2 else v) for k, v in out.items()}
        return out
