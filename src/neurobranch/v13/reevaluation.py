"""Corrected evaluator and frozen-model adapters for V13.

Scope:
- wrap existing V12 model fits as explicit linear Gaussian state-space models;
- evaluate only with ``neurobranch.metric_integrity``;
- keep E0 (historical defect) as a labelled forensic comparator;
- never modify a V11/V12 file.

The module is deliberately descriptive.  It does not promote a biological claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable

import numpy as np
from scipy.stats import chi2, norm

from ..metric_integrity import (
    CovarianceError,
    empirical_region,
    ensemble_predictive_variance,
    marginal_coverage,
    predictive_law,
    process_noise_covariance,
    region_coverage,
    simultaneous_region,
    trajectory_region,
    within_trajectory_temporal_variance,
    compare_variance_estimates,
)
from ..metric_integrity.covariance import _check_psd
from ..v12.models import (
    B4Latent,
    ErrorCorrection,
    FactorModel,
    LinearEM,
    LocalAR,
    LocalIncrement,
    PopulationVAR,
    fit_b4,
    fit_factor,
    fit_increment_ar,
    fit_linear_em,
    fit_local_ar,
    fit_population_var,
)
from ..v12.experiments import _fit_p3_like, _lowrank_q, _project_psd
from ..v12.metrics import ac1, gaussian_nll, psd_log_corr, spectral_radius, stable_cov, variogram_score


# ---------------------------------------------------------------------------
# Candidate representation
# ---------------------------------------------------------------------------


def _augment(A0: np.ndarray, b0: np.ndarray, G0: np.ndarray, H0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Augment a constant into the state; the last state coordinate is exactly 1."""
    A0 = np.asarray(A0, float)
    b0 = np.asarray(b0, float).reshape(-1)
    G0 = np.asarray(G0, float)
    H0 = np.asarray(H0, float)
    n = A0.shape[0]
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = A0
    A[:n, n] = b0
    A[n, n] = 1.0
    G = np.zeros((n + 1, G0.shape[1]))
    G[:n, :] = G0
    H = np.zeros((H0.shape[0], n + 1))
    H[:, :n] = H0
    return A, G, H


@dataclass
class LinearCandidate:
    model_id: str
    label: str
    family: str
    source: str
    equation: str
    fit_scope: str
    model_class: str
    A: np.ndarray
    G: np.ndarray
    Q: np.ndarray
    H: np.ndarray
    R: np.ndarray
    offset: np.ndarray
    state_kind: str
    base_q: np.ndarray
    v12_model: Any = None
    p: int = 1
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.A = np.asarray(self.A, float)
        self.G = np.asarray(self.G, float)
        self.Q = _check_psd(self.Q, "Q")
        self.H = np.asarray(self.H, float)
        self.R = _check_psd(self.R, "R")
        self.offset = np.asarray(self.offset, float).reshape(-1)
        self.base_q = np.asarray(self.base_q, float)
        self.q_state = process_noise_covariance(self.Q, self.G)
        augmented_constant = bool(
            self.A.shape[0] > 1
            and abs(self.A[-1, -1] - 1.0) < 1e-12
            and np.all(np.abs(self.A[-1, :-1]) < 1e-12)
        )
        core = self.A[:-1, :-1] if augmented_constant else self.A
        self.rho = float(spectral_radius(core))
        self.meta["augmented_constant"] = augmented_constant

    @property
    def n_state(self) -> int:
        return int(self.A.shape[0])

    @property
    def m(self) -> int:
        return int(self.H.shape[0])

    def state_at(self, Y: np.ndarray, t: int, prepared: Any = None) -> tuple[np.ndarray, np.ndarray]:
        Y = np.asarray(Y, float)
        m = Y.shape[1]
        kind = self.state_kind
        if kind == "persistence":
            return np.zeros(m), np.zeros((m, m))
        if kind == "ar":
            p = self.p
            hist = Y[t - p + 1 : t + 1][::-1].reshape(-1)
            x = np.r_[hist, 1.0]
            return x, np.zeros((len(x), len(x)))
        if kind == "increment":
            p = self.p
            D = np.diff(Y[: t + 1], axis=0)
            x0 = np.r_[Y[t], D[-p:][::-1].reshape(-1), 1.0]
            return x0, np.zeros((len(x0), len(x0)))
        if kind == "ec":
            x0 = np.r_[Y[t], Y[t] - Y[t - 1], 1.0]
            return x0, np.zeros((len(x0), len(x0)))
        if kind == "var":
            x0 = np.r_[Y[t], 1.0]
            return x0, np.zeros((len(x0), len(x0)))
        if kind in ("factor", "b4"):
            s = self.v12_model.score(Y[t])
            x0 = np.r_[s, 1.0]
            return x0, np.zeros((len(x0), len(x0)))
        if kind == "em":
            if prepared is None:
                raise ValueError("EM candidate requires prepared filter states")
            xs, Ps = prepared
            P = np.zeros((self.n_state, self.n_state))
            P[:-1, :-1] = Ps[t] * float(self.meta.get("p0_scale", 1.0))
            return np.r_[xs[t], 1.0], P
        raise ValueError(f"unknown state kind {kind}")

    def prepare(self, Y: np.ndarray) -> Any:
        if self.state_kind == "em":
            return self.v12_model._filter(np.asarray(Y, float))
        return None

    def marginals(self, Y: np.ndarray, t: int, horizon: int, prepared: Any = None):
        """Observation means/covariances without constructing the full joint matrix."""
        x, P = self.state_at(Y, t, prepared)
        means = np.empty((horizon, self.m))
        covs = np.empty((horizon, self.m, self.m))
        for h in range(horizon):
            x = self.A @ x
            P = self.A @ P @ self.A.T + self.q_state
            means[h] = self.H @ x + self.offset
            covs[h] = self.H @ P @ self.H.T + self.R
        return means, covs

    def law(self, Y: np.ndarray, t: int, horizon: int, prepared: Any = None):
        x0, P0 = self.state_at(Y, t, prepared)
        law = predictive_law(
            self.A,
            self.q_state,
            P0,
            horizon,
            C=self.H,
            R=self.R,
            initial_mean=x0,
        )
        if np.any(self.offset):
            return replace(
                law,
                means=law.means + self.offset[None, :],
                joint_mean=law.joint_mean + np.tile(self.offset, horizon),
            )
        return law

    def mean_path(self, Y: np.ndarray, t: int, horizon: int, prepared: Any = None) -> np.ndarray:
        return self.marginals(Y, t, horizon, prepared)[0]

    def simulate(self, prefix: np.ndarray, horizon: int, n: int, seed: int, prepared: Any = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        prefix = np.asarray(prefix, float)
        x0, P0 = self.state_at(prefix, len(prefix) - 1, prepared)

        def draw(cov: np.ndarray, size: int) -> np.ndarray:
            ev, V = np.linalg.eigh(0.5 * (cov + cov.T))
            L = V * np.sqrt(np.maximum(ev, 0.0))[None, :]
            return rng.normal(size=(size, cov.shape[0])) @ L.T

        X = x0[None, :] + draw(P0, n) if np.any(P0) else np.tile(x0[None, :], (n, 1))
        X[:, -1] = 1.0
        out = np.empty((n, horizon, self.m))
        for k in range(horizon):
            X = X @ self.A.T
            X = X + draw(self.q_state, n)
            X[:, -1] = 1.0
            y = X @ self.H.T + self.offset[None, :]
            if np.any(self.R):
                y = y + draw(self.R, n)
            out[:, k, :] = y
        return out


# ---------------------------------------------------------------------------
# Adapters from the frozen V12 classes
# ---------------------------------------------------------------------------


def _from_local_ar(model: LocalAR, model_id: str, fit_scope: str) -> LinearCandidate:
    m = model.sigma.shape[0]
    p = model.p
    n = p * m
    A0 = np.zeros((n, n))
    A0[:m, :] = model.coefs.T
    for j in range(1, p):
        A0[j * m : (j + 1) * m, (j - 1) * m : j * m] = np.eye(m)
    b0 = np.zeros(n)
    b0[:m] = model.intercept
    G0 = np.zeros((n, m))
    G0[:m, :] = np.eye(m)
    H0 = np.zeros((m, n))
    H0[:, :m] = np.eye(m)
    A, G, H = _augment(A0, b0, G0, H0)
    return LinearCandidate(
        model_id=model_id,
        label=model.name,
        family="local_autoregressive",
        source="v12/models.py:LocalAR; reconstructed on permitted prefix",
        equation="state=[y_t,...,y_{t-p+1}], A companion with subdiagonal I, G=[I;0]",
        fit_scope=fit_scope,
        model_class="LocalAR",
        A=A,
        G=G,
        Q=model.sigma,
        H=H,
        R=np.zeros((m, m)),
        offset=np.zeros(m),
        state_kind="ar",
        base_q=model.sigma,
        v12_model=model,
        p=p,
    )


def _from_increment(model: LocalIncrement, model_id: str, fit_scope: str) -> LinearCandidate:
    m = model.sigma.shape[0]
    p = model.p
    n = (p + 1) * m
    A0 = np.zeros((n, n))
    A0[:m, :m] = np.eye(m)
    A0[:m, m:] = model.coefs.T
    A0[m : 2 * m, m:] = model.coefs.T
    for j in range(1, p):
        A0[(j + 1) * m : (j + 2) * m, j * m : (j + 1) * m] = np.eye(m)
    b0 = np.zeros(n)
    b0[:m] = model.intercept
    b0[m : 2 * m] = model.intercept
    G0 = np.zeros((n, m))
    G0[:m, :] = np.eye(m)
    G0[m : 2 * m, :] = np.eye(m)
    H0 = np.zeros((m, n))
    H0[:, :m] = np.eye(m)
    A, G, H = _augment(A0, b0, G0, H0)
    return LinearCandidate(
        model_id=model_id,
        label=model.name,
        family="local_increment",
        source="v12/models.py:LocalIncrement; reconstructed on permitted prefix",
        equation="state=[level,Delta_t,...,Delta_{t-p+1}], G=[I;I;0...]",
        fit_scope=fit_scope,
        model_class="LocalIncrement",
        A=A,
        G=G,
        Q=model.sigma,
        H=H,
        R=np.zeros((m, m)),
        offset=np.zeros(m),
        state_kind="increment",
        base_q=model.sigma,
        v12_model=model,
        p=p,
    )


def _from_ec(p: dict, model_id: str, label: str, source: str) -> LinearCandidate:
    m = p["Q"].shape[0]
    A0 = np.block(
        [
            [np.eye(m) + p["A_y"], p["A_d"]],
            [p["A_y"], p["A_d"]],
        ]
    )
    b0 = np.r_[p["b"], p["b"]]
    G0 = np.vstack([np.eye(m), np.eye(m)])
    H0 = np.c_[np.eye(m), np.zeros((m, m))]
    A, G, H = _augment(A0, b0, G0, H0)
    return LinearCandidate(
        model_id=model_id,
        label=label,
        family="error_correction",
        source=source,
        equation="state=[level,Delta], A=[[I+A_y,A_d],[A_y,A_d]], G=[I;I]",
        fit_scope="16 training recordings (historical split)",
        model_class="ErrorCorrectionVA",
        A=A,
        G=G,
        Q=p["Q"],
        H=H,
        R=np.zeros((m, m)),
        offset=np.zeros(m),
        state_kind="ec",
        base_q=p["Q"],
        v12_model=p,
        meta={"rho": float(p.get("rho", np.nan)), "A_y": p["A_y"], "A_d": p["A_d"], "b": p["b"]},
    )


def _from_var(model: PopulationVAR, model_id: str) -> LinearCandidate:
    m = model.Q.shape[0]
    A, G, H = _augment(model.A, model.b, np.eye(m), np.eye(m))
    return LinearCandidate(
        model_id=model_id,
        label=model.name,
        family="population_var",
        source="v12/models.py:PopulationVAR; reconstructed on 16 training recordings",
        equation="y_{t+1}=A y_t+b+w, G=I, H=I",
        fit_scope="16 training recordings (historical split)",
        model_class="PopulationVAR",
        A=A,
        G=G,
        Q=model.Q,
        H=H,
        R=np.zeros((m, m)),
        offset=np.zeros(m),
        state_kind="var",
        base_q=model.Q,
        v12_model=model,
    )


def _from_factor(model: FactorModel, model_id: str, Yprefix: np.ndarray) -> LinearCandidate:
    q = model.Q.shape[0]
    A, G, H = _augment(model.A, model.b, np.eye(q), model.components.T)
    m = model.mean.size
    R = stable_cov(Yprefix, 0.2)
    return LinearCandidate(
        model_id=model_id,
        label=model.name,
        family="latent_factor",
        source="v12/models.py:FactorModel; reconstructed on 16 training recordings",
        equation="x_{t+1}=A x_t+b+w; y=mean+C x+v",
        fit_scope="16 training recordings (historical split)",
        model_class="FactorModel",
        A=A,
        G=G,
        Q=model.Q,
        H=H,
        R=R,
        offset=model.mean,
        state_kind="factor",
        base_q=model.Q,
        v12_model=model,
        meta={"q": int(q), "m": int(m)},
    )


def _from_b4(model: B4Latent, model_id: str, Yprefix: np.ndarray) -> LinearCandidate:
    q = model.Q.shape[0]
    A, G, H = _augment(np.diag(model.A_diag), model.b, np.eye(q), model.components.T)
    R = stable_cov(Yprefix, 0.2)
    return LinearCandidate(
        model_id=model_id,
        label=model.name,
        family="latent_b4",
        source="v12/models.py:B4Latent; V12 refit, not the missing V9 archive",
        equation="x_{t+1}=diag(A)x_t+b+w; y=mean+C x+v",
        fit_scope="16 training recordings (historical split)",
        model_class="B4Latent",
        A=A,
        G=G,
        Q=model.Q,
        H=H,
        R=R,
        offset=model.mean,
        state_kind="b4",
        base_q=model.Q,
        v12_model=model,
        meta={"q": int(q), "frozen_weights": False},
    )


def _from_em(model: LinearEM, model_id: str, Yprefix: np.ndarray) -> LinearCandidate:
    q = model.Q.shape[0]
    A, G, H = _augment(model.A, np.zeros(q), np.eye(q), model.C)
    return LinearCandidate(
        model_id=model_id,
        label=model.name,
        family="latent_em",
        source="v12/models.py:LinearEM; reconstructed on 16 training recordings",
        equation="x_{t+1}=A x_t+w; y=C x+v",
        fit_scope="16 training recordings (historical split)",
        model_class="LinearEM",
        A=A,
        G=G,
        Q=model.Q,
        H=H,
        R=model.R,
        offset=np.zeros(model.R.shape[0]),
        state_kind="em",
        base_q=model.Q,
        v12_model=model,
        meta={"q": int(q), "meta": model.meta},
    )


def persistence_candidate(prefix: np.ndarray, model_id: str = "M0") -> LinearCandidate:
    m = prefix.shape[1]
    Q = stable_cov(np.diff(prefix, axis=0), 0.1)
    return LinearCandidate(
        model_id=model_id,
        label="stochastic_persistence",
        family="persistence",
        source="v12/models.py:simulate_local(None); V12 stochastic persistence",
        equation="y_t=anchor+w_t, w~N(0,cov(diff(prefix)))",
        fit_scope="per test prefix",
        model_class="stochastic_persistence",
        A=np.zeros((m, m)),
        G=np.eye(m),
        Q=Q,
        H=np.eye(m),
        R=np.zeros((m, m)),
        offset=prefix[-1],
        state_kind="persistence",
        base_q=Q,
    )


def independent_noise_candidate(prefix: np.ndarray, model_id: str = "M12") -> LinearCandidate:
    m = prefix.shape[1]
    Q = stable_cov(prefix, 0.1)
    return LinearCandidate(
        model_id=model_id,
        label="covariance_matched_independent_noise",
        family="control",
        source="V13 control; no dynamics",
        equation="y_t=anchor+w_t, w~N(0,cov(prefix))",
        fit_scope="per test prefix",
        model_class="control",
        A=np.zeros((m, m)),
        G=np.eye(m),
        Q=Q,
        H=np.eye(m),
        R=np.zeros((m, m)),
        offset=prefix[-1],
        state_kind="persistence",
        base_q=Q,
    )


# ---------------------------------------------------------------------------
# Registry construction
# ---------------------------------------------------------------------------


def build_registry(recs: list, split: dict[str, list[str]]) -> dict[str, Any]:
    """Build frozen candidates and a machine-readable registry.

    Global candidates are fit on the 16 training recordings.  Local candidates
    are fit on the first 320 frames of each test recording (causal prefix).
    """
    by = {r.recording_id: r for r in recs}
    trs = [by[i].Y[320:] for i in split["train"]]
    test_ids = list(split["test"])

    global_models: dict[str, LinearCandidate] = {}
    p3 = _fit_p3_like(trs, "legacy_EC")
    global_models["M4"] = _from_ec(p3, "M4", "P3 error-correction (legacy)", "v12/experiments.py:_fit_p3_like")
    p3s = _fit_p3_like(trs, "stable_regularized", ridge=0.98)
    global_models["M5"] = _from_ec(p3s, "M5", "S2 stable regularized EC", "v12/experiments.py:_fit_p3_like ridge=0.98")

    Acomp = p3["companion"]
    states = np.vstack([np.c_[Y[1:], np.diff(Y, axis=0)] for Y in trs])
    P_state = np.cov(states.T)
    m = p3["Q"].shape[0]
    Q_target = (P_state - Acomp @ P_state @ Acomp.T)[m:, m:]
    Qpsd = _project_psd(Q_target)
    global_models["M6"] = _from_ec(
        {**p3, "Q": Qpsd},
        "M6",
        "S4 stationary-covariance EC (PSD projection)",
        "v12/experiments.py:S4; projected Q_target",
    )
    global_models["M7"] = _from_ec(
        {**p3, "Q": _lowrank_q(p3["Q"], 4)},
        "M7",
        "S5 low-rank EC",
        "v12/experiments.py:S5; rank-4 Q",
    )
    var = fit_population_var(np.vstack(trs))
    global_models["M8"] = _from_var(var, "M8")
    train_prefix = by[split["train"][0]].Y[:320]
    factor = fit_factor(np.vstack(trs), 8)
    global_models["M9"] = _from_factor(factor, "M9", train_prefix)
    b4 = fit_b4(np.vstack(trs), 6)
    global_models["M10"] = _from_b4(b4, "M10", train_prefix)
    em = fit_linear_em(trs, q=4, iters=6, seed=0)
    global_models["M11"] = _from_em(em, "M11", train_prefix)

    registry: dict[str, Any] = {
        "source": "V13 frozen-model recovery; no hyperparameter search",
        "split": split,
        "global_models": {},
        "local_models": {},
        "controls": {},
        "notes": [
            "M4/M5/M6/M7 are existing V12 candidates, not new architectures.",
            "M10 is a B4-style refit; the original V9 B4 archive is absent.",
            "Local models are refit on the first 320 frames of each test recording.",
            "No test-future data is used for fitting.",
        ],
    }
    for k, c in global_models.items():
        registry["global_models"][k] = _registry_row(c, train_ids=split["train"])
    for mid, kind in (("M1", "ar1"), ("M2", "ar3"), ("M3", "inc3")):
        rows = []
        for te in test_ids:
            Y = by[te].Y
            if kind == "ar1":
                c = _from_local_ar(fit_local_ar(Y[:320], 1), mid, "per test 320-frame prefix")
            elif kind == "ar3":
                c = _from_local_ar(fit_local_ar(Y[:320], 3), mid, "per test 320-frame prefix")
            else:
                c = _from_increment(fit_increment_ar(Y[:320], 3), mid, "per test 320-frame prefix")
            rows.append({"test": te, **_registry_row(c, train_ids=[te])})
        registry["local_models"][mid] = rows
    for te in test_ids:
        c0 = persistence_candidate(by[te].Y[:320], "M0")
        c12 = independent_noise_candidate(by[te].Y[:320], "M12")
        registry["controls"].setdefault("M0", []).append({"test": te, **_registry_row(c0, [te])})
        registry["controls"].setdefault("M12", []).append({"test": te, **_registry_row(c12, [te])})
    return {
        "registry": registry,
        "global_models": global_models,
        "local_models": {"M1": {}, "M2": {}, "M3": {}},
        "controls": {},
    }


def _registry_row(c: LinearCandidate, train_ids: list[str]) -> dict[str, Any]:
    return {
        "label": c.label,
        "family": c.family,
        "source": c.source,
        "equation": c.equation,
        "fit_scope": c.fit_scope,
        "model_class": c.model_class,
        "train_recordings": list(train_ids),
        "state_dim": c.n_state,
        "obs_dim": c.m,
        "spectral_radius": c.rho,
        "base_q_trace": float(np.trace(c.base_q)),
        "q_state_trace": float(np.trace(c.q_state)),
        "q_min_eigen": float(np.linalg.eigvalsh(0.5 * (c.Q + c.Q.T)).min()),
        "r_trace": float(np.trace(c.R)),
        "reconstructed": True,
        "known_defects": "inherits original V12 model; no parameter repair",
    }


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def _gaussian_nll(mean: np.ndarray, truth: np.ndarray, cov: np.ndarray) -> float | None:
    try:
        return float(gaussian_nll(np.asarray(mean)[None, :], np.asarray(truth)[None, :], cov)[0])
    except np.linalg.LinAlgError:
        return None


def crps_marginal(mean: np.ndarray, sd: np.ndarray, truth: np.ndarray) -> np.ndarray:
    z = (np.asarray(truth) - np.asarray(mean)) / np.maximum(sd, 1e-12)
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def _e0_marginal(mean: np.ndarray, truth: np.ndarray, Q: np.ndarray, level: float) -> float:
    z = norm.ppf((1 + level) / 2)
    half = z * np.sqrt(np.maximum(np.diag(Q), 1e-12))
    return float(np.mean(np.abs(truth - mean) <= half))


def _e0_simultaneous(mean: np.ndarray, truth: np.ndarray, Q: np.ndarray, level: float) -> float:
    d = np.asarray(truth) - np.asarray(mean)
    try:
        return float(d @ np.linalg.pinv(Q) @ d <= chi2.ppf(level, len(d)))
    except np.linalg.LinAlgError:
        return float("nan")


def _row_scores(
    mean: np.ndarray,
    truth: np.ndarray,
    cov: np.ndarray,
    joint_mean: np.ndarray,
    joint_cov: np.ndarray,
    Q0: np.ndarray | None,
    levels: tuple[float, ...],
) -> dict[str, Any]:
    out: dict[str, Any] = {"mse": float(np.mean((mean - truth) ** 2))}
    for level in levels:
        out[f"e1_marginal_{int(level*100)}"] = float(
            marginal_coverage(truth[None, :], mean, cov, level)["mean_marginal_coverage"]
        )
        region = simultaneous_region(mean, cov, level)
        out[f"e1_simultaneous_{int(level*100)}"] = float(region.contains(truth))
        if Q0 is not None:
            out[f"e0_marginal_{int(level*100)}"] = _e0_marginal(mean, truth, Q0, level)
            out[f"e0_simultaneous_{int(level*100)}"] = _e0_simultaneous(mean, truth, Q0, level)
    if Q0 is not None:
        out["e0_nll"] = _gaussian_nll(mean, truth, Q0)
        out["e0_sharpness_width"] = float(2 * norm.ppf(0.95) * np.mean(np.sqrt(np.maximum(np.diag(Q0), 1e-12))))
    out["e1_nll"] = _gaussian_nll(mean, truth, cov)
    out["e1_crps"] = float(np.mean(crps_marginal(mean, np.sqrt(np.maximum(np.diag(cov), 0)), truth)))
    out["e1_sharpness_width"] = float(2 * norm.ppf(0.95) * np.mean(np.sqrt(np.maximum(np.diag(cov), 1e-12))))
    out["e1_sd_mean"] = float(np.mean(np.sqrt(np.maximum(np.diag(cov), 0))))
    ev = np.linalg.eigvalsh(0.5 * (cov + cov.T))
    out["e1_logdet"] = float(np.sum(np.log(np.maximum(ev, 1e-12))))
    out["e1_rank"] = int(np.sum(ev > 1e-8 * max(1.0, ev.max())))
    return out


# ---------------------------------------------------------------------------
# Conditional evaluation
# ---------------------------------------------------------------------------


def _joint_region_scores(mean: np.ndarray, cov: np.ndarray, target: np.ndarray, level: float = 0.90) -> dict[str, Any]:
    """Trajectory-region containment with a fast full-rank path and singular fallback."""
    d = np.asarray(target, float) - np.asarray(mean, float)
    try:
        L = np.linalg.cholesky(0.5 * (cov + cov.T))
        z = np.linalg.solve(L, d)
        return {
            "e2_joint_90": float(z @ z <= chi2.ppf(level, d.size)),
            "e2_region_rank": int(d.size),
            "e2_region_dim": int(d.size),
            "e2_threshold": float(chi2.ppf(level, d.size)),
            "e2_region_method": "cholesky_full_rank",
        }
    except np.linalg.LinAlgError:
        jr = trajectory_region(mean, cov, level)
        return {
            "e2_joint_90": float(jr.contains(np.asarray(target, float))),
            "e2_region_rank": jr.rank,
            "e2_region_dim": int(jr.mean.size),
            "e2_threshold": jr.threshold,
            "e2_region_method": "eigendecomposition_support",
        }


def evaluate_conditional(
    candidate: LinearCandidate,
    Y: np.ndarray,
    starts: list[int] | np.ndarray,
    horizons: tuple[int, ...] = (1, 2, 5, 10, 20),
    levels: tuple[float, ...] = (0.50, 0.80, 0.90, 0.95),
    joint_horizons: tuple[int, ...] = (1, 5, 10, 20),
) -> dict[str, Any]:
    Y = np.asarray(Y, float)
    m = Y.shape[1]
    maxH = max(horizons)
    prepared = candidate.prepare(Y)
    rows = []
    for t in starts:
        if t - candidate.p + 1 < 0 or t + maxH >= len(Y):
            continue
        Q0 = candidate.base_q if candidate.base_q.shape == (m, m) else None
        for H in horizons:
            mean, covs = candidate.marginals(Y, t, H, prepared)
            joint_scores = None
            if H in joint_horizons:
                law = candidate.law(Y, t, H, prepared)
                joint_scores = _joint_region_scores(
                    law.joint_mean,
                    law.joint_covariance,
                    Y[t + 1 : t + H + 1].reshape(-1),
                )
            for h in range(H):
                r = _row_scores(mean[h], Y[t + h + 1], covs[h], np.zeros(1), np.eye(1), Q0, levels)
                r.update({"origin": int(t), "horizon": int(h + 1), "window_horizon": int(H)})
                if h == H - 1 and joint_scores is not None:
                    r.update(joint_scores)
                rows.append(r)
    return {"model_id": candidate.model_id, "rows": rows}


# ---------------------------------------------------------------------------
# Autonomous evaluation
# ---------------------------------------------------------------------------


def _temporal_var(samples: np.ndarray, observed: np.ndarray) -> dict[str, Any]:
    from ..metric_integrity.variance import VarianceEstimate

    sim = within_trajectory_temporal_variance(samples)
    obs_value = float(np.mean(np.var(observed, axis=0, ddof=1)))
    obs = VarianceEstimate(
        name="within_trajectory_temporal_variance",
        value=obs_value,
        estimand=sim.estimand,
        conditioning=sim.conditioning,
        horizon=sim.horizon,
        aggregation=sim.aggregation,
        unit=sim.unit,
        population=sim.population,
        units=sim.units,
        n=1,
        supported=True,
        reason="single observed trajectory; temporal variance is estimable, across-trajectory uncertainty is not",
    )
    cmp = compare_variance_estimates(sim, obs)
    return {
        "simulated": sim.as_dict(),
        "observed": obs.as_dict(),
        "comparison": cmp,
        "ratio": cmp.get("ratio"),
    }


def evaluate_autonomous(
    candidate: LinearCandidate,
    Y: np.ndarray,
    horizons: tuple[int, ...] = (20, 50, 100, 200),
    n: int = 64,
    seed: int = 20261206,
    prefix_len: int = 100,
) -> dict[str, Any]:
    Y = np.asarray(Y, float)
    prefix = Y[:prefix_len]
    prepared = candidate.prepare(prefix)
    out = {"model_id": candidate.model_id, "rows": []}
    for H in horizons:
        if prefix_len + H > len(Y):
            continue
        observed = Y[prefix_len : prefix_len + H]
        samples = candidate.simulate(prefix, H, n, seed, prepared)
        finite = bool(np.isfinite(samples).all())
        means, covs = candidate.marginals(prefix, len(prefix) - 1, H, prepared)
        tv = _temporal_var(samples, observed)
        old_num = float(np.mean(samples.var(0, ddof=1)))
        old_den = float(np.mean(np.var(observed, axis=0)) + 1e-12)
        old_ratio = old_num / old_den
        row: dict[str, Any] = {
            "horizon": H,
            "n": n,
            "finite": finite,
            "mean_mse": float(np.mean((samples.mean(0) - observed) ** 2)),
            "mean_bias": float(np.mean(samples.mean(0) - observed)),
            "old_variance_ratio": old_ratio,
            "old_numerator_ensemble": old_num,
            "old_denominator_temporal": old_den,
            "matched_temporal": tv,
            "ac1_observed": float(ac1(observed)),
            "ac1_simulated": float(np.mean([ac1(samples[i]) for i in range(min(n, 32))])),
            "ac1_diff": float(abs(ac1(observed) - np.mean([ac1(samples[i]) for i in range(min(n, 32))]))),
            "psd_log_corr": float(psd_log_corr(observed, samples.mean(0))),
            "energy": float(np.mean([_energy(samples[::8, k, :], observed[k]) for k in range(H)])),
            "variogram": float(variogram_score(samples, observed)),
            "min": float(np.min(samples)),
            "max": float(np.max(samples)),
            "sd_mean": float(np.mean(samples.std(0))),
        }
        for level in (0.50, 0.80, 0.90, 0.95):
            vals = []
            for k in range(H):
                vals.append(marginal_coverage(observed[k][None, :], means[k], covs[k], level)["mean_marginal_coverage"])
            row[f"analytic_marginal_{int(level*100)}"] = float(np.mean(vals))
        for k in range(H):
            row[f"analytic_simultaneous_90_h{k+1}"] = float(
                simultaneous_region(means[k], covs[k], 0.90).contains(observed[k])
            )
            row[f"empirical_region_90_h{k+1}"] = float(
                region_coverage(observed[k][None, :], empirical_region(samples[:, k, :], 0.90))
            )
        if H <= 20:
            law = candidate.law(prefix, len(prefix) - 1, H, prepared)
            jr = _joint_region_scores(law.joint_mean, law.joint_covariance, observed.reshape(-1))
            row.update({"analytic_joint_90": jr["e2_joint_90"], "joint_method": jr["e2_region_method"]})
        else:
            row.update({"analytic_joint_90": None, "joint_method": "unsupported: joint dimension > 460"})
        out["rows"].append(row)
    return out


def _energy(samples: np.ndarray, observed: np.ndarray) -> float:
    S = np.asarray(samples)
    y = np.asarray(observed)
    a = np.linalg.norm(S - y, axis=1).mean()
    b = np.linalg.norm(S[:, None, :] - S[None, :, :], axis=2).mean()
    return float(a - 0.5 * b)


# ---------------------------------------------------------------------------
# Historical E0 reconstruction
# ---------------------------------------------------------------------------


def historical_e0(candidate: LinearCandidate, Y: np.ndarray, starts, horizon: int = 5) -> dict[str, Any]:
    """Exact historical E0 calculation for an EC candidate, including per-horizon rows."""
    Y = np.asarray(Y, float)
    m = Y.shape[1]
    if candidate.base_q.shape != (m, m):
        raise ValueError("historical E0 requires an observation-space Q")
    rows = []
    for t in starts:
        law = candidate.law(Y, t, horizon)
        for k in range(horizon):
            mean = law.means[k]
            truth = Y[t + k + 1]
            d = truth - mean
            rows.append(
                {
                    "origin": int(t),
                    "horizon": k + 1,
                    "mse": float(np.mean(d**2)),
                    "coverage_marginal_90": _e0_marginal(mean, truth, candidate.base_q, 0.90),
                    "coverage_joint_90": _e0_simultaneous(mean, truth, candidate.base_q, 0.90),
                    "nll": _gaussian_nll(mean, truth, candidate.base_q),
                }
            )
    return {"model_id": candidate.model_id, "rows": rows}
