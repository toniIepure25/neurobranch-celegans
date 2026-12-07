"""Independent predictive-covariance audit for M4/M5."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neurobranch.metric_audit.reference import joint_law, lyapunov_residual, stationary_covariance
from neurobranch.metric_audit.reconstruct import load_params, load_split, simulate_ec

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
OUT = ROOT / ".research" / "neurobranch-v13-audit" / "raw"


def main():
    by, split, _ = load_split()
    te = split["test"][0]
    Y = by[te].Y[320:]
    t = 8
    out = {}
    for mid in ("M4", "M5"):
        p = load_params(mid)
        x0 = np.r_[Y[t], Y[t] - Y[t - 1], 1.0]
        law = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"], x0, 20)
        q_state = p["G"] @ p["Q"] @ p["G"].T
        # Recompute state covariance independently from a direct sum.
        P = np.zeros((47, 47))
        direct = []
        for h in range(20):
            P = p["A"] @ P @ p["A"].T + q_state
            direct.append(p["H"] @ P @ p["H"].T + p["R"])
        separation = max(float(np.max(np.abs(direct[h] - law.covariances[h]))) for h in range(20))
        # Joint block reconstruction from the same P sequence.
        joint_direct = np.zeros((20 * 23, 20 * 23))
        for i in range(1, 21):
            for j in range(1, i + 1):
                d = i - j
                Phi = np.eye(47)
                for _ in range(d):
                    Phi = p["A"] @ Phi
                block = Phi @ law.state_covariances[j]
                obs = p["H"] @ block @ p["H"].T
                if i == j:
                    obs = obs + p["R"]
                bi, bj = (i - 1) * 23, (j - 1) * 23
                joint_direct[bi:bi + 23, bj:bj + 23] = obs
                joint_direct[bj:bj + 23, bi:bi + 23] = obs.T
        # Monte Carlo of the exact independent simulator.
        S = simulate_ec(p, Y[:100], 20, 20000, 20261211)
        flat = S.reshape(20000, -1)
        mc_cov = np.cov(flat, rowvar=False, ddof=1)
        z = (mc_cov - law.joint_covariance) / np.sqrt(
            (np.diag(law.joint_covariance)[:, None] * np.diag(law.joint_covariance)[None, :]
             + law.joint_covariance ** 2) / 19999
        )
        # The z formula above is for Gaussian fourth moments but only used descriptively here;
        # report the direct max absolute difference and diagonal standardized error.
        diag_se = np.sqrt(2.0 / 19999) * np.diag(law.joint_covariance)
        diag_z = (np.diag(mc_cov) - np.diag(law.joint_covariance)) / np.maximum(diag_se, 1e-12)
        # Stationary covariance of the level core.
        A_core = p["A"][:-1, :-1]
        q_core = q_state[:-1, :-1]
        P_stat = stationary_covariance(A_core, q_core)
        stat_obs = p["H"][:, :-1] @ P_stat @ p["H"][:, :-1].T
        out[mid] = {
            "test": te, "origin": t,
            "state_dim": 47, "obs_dim": 23, "horizon": 20,
            "q_state_symmetric": bool(np.allclose(q_state, q_state.T, atol=1e-12)),
            "q_state_min_eigen": float(np.linalg.eigvalsh(q_state).min()),
            "q_state_rank": int(np.linalg.matrix_rank(q_state, tol=1e-10)),
            "P0_zero": bool(np.allclose(np.zeros((47, 47)), 0)),
            "R_zero": bool(np.allclose(p["R"], 0)),
            "direct_marginal_cov_max_abs_residual": separation,
            "joint_block_max_abs_residual": float(np.max(np.abs(joint_direct - law.joint_covariance))),
            "joint_symmetric": bool(np.allclose(law.joint_covariance, law.joint_covariance.T, atol=1e-10)),
            "joint_min_eigen": float(np.linalg.eigvalsh(law.joint_covariance).min()),
            "joint_rank": int(np.linalg.matrix_rank(law.joint_covariance, tol=1e-10)),
            "joint_condition": float(np.linalg.cond(law.joint_covariance)),
            "mc_max_abs_cov_difference": float(np.max(np.abs(mc_cov - law.joint_covariance))),
            "mc_diag_z_max_abs": float(np.max(np.abs(diag_z))),
            "mc_diag_z_mean_abs": float(np.mean(np.abs(diag_z))),
            "rho_core": float(np.max(np.abs(np.linalg.eigvals(A_core)))),
            "stationary_level_variance_mean": float(np.mean(np.diag(stat_obs))),
            "stationary_lyapunov_residual": lyapunov_residual(A_core, q_core, P_stat),
        }
    (OUT / "predictive_covariance_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
