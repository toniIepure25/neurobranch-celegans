"""Independent reconstruction of autonomous energy/variogram/AC1 diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neurobranch.metric_audit.reference import ac1, energy_score, variogram_score
from neurobranch.metric_audit.reconstruct import load_params, load_split, simulate_ec

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
OUT = ROOT / ".research" / "neurobranch-v13-audit" / "raw"


def cluster_mean(values, draws=5000, seed=20261206):
    x = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    boot = rng.choice(x, size=(draws, x.size), replace=True).mean(1)
    return {"mean": float(x.mean()), "low": float(np.percentile(boot, 2.5)),
            "high": float(np.percentile(boot, 97.5)), "n_clusters": int(x.size)}


def main():
    by, split, _ = load_split()
    test = split["test"]
    p = load_params("M4")
    archived = json.load(open(ROOT / ".research" / "neurobranch-v13" / "raw" / "autonomous_summary.json"))
    out = {"per_recording": [], "aggregates": {}}
    for te in test:
        Y = by[te].Y[320:]
        H = 20
        obs = Y[100:100 + H]
        S = simulate_ec(p, Y[:100], H, 64, 20261206)
        e8 = float(np.mean([energy_score(S[::8, k, :], obs[k]) for k in range(H)]))
        e64 = float(np.mean([energy_score(S[:, k, :], obs[k]) for k in range(H)]))
        e8u = float(np.mean([energy_score(S[::8, k, :], obs[k], unbiased=True) for k in range(H)]))
        v = float(variogram_score(S, obs))
        perm = np.random.default_rng(404).permutation(H)
        Sp, op = S[:, perm, :], obs[perm]
        ep = float(np.mean([energy_score(Sp[:, k, :], op[k]) for k in range(H)]))
        vp = float(variogram_score(Sp, op))
        # A temporal permutation leaves each per-horizon marginal set unchanged, so the
        # marginal-only scores must be unchanged, while AC1 can change.
        ac_obs = float(ac1(obs))
        ac_sim = float(np.mean([ac1(S[i]) for i in range(32)]))
        ac_sim_perm = float(np.mean([ac1(Sp[i]) for i in range(32)]))
        out["per_recording"].append({
            "test": te, "H": H,
            "energy_8": e8, "energy_64": e64, "energy_8_unbiased": e8u,
            "variogram": v, "energy_8_permuted_horizons": ep, "variogram_permuted_horizons": vp,
            "ac1_observed": ac_obs, "ac1_simulated": ac_sim, "ac1_simulated_permuted_horizons": ac_sim_perm,
            "energy_8_archive": archived["M4"]["horizons"]["20"]["energy"]["mean"],
        })
    for key in ("energy_8", "energy_64", "energy_8_unbiased", "variogram",
                "energy_8_permuted_horizons", "variogram_permuted_horizons"):
        vals = [r[key] for r in out["per_recording"]]
        out["aggregates"][key] = cluster_mean(vals)
    out["aggregates"]["ac1_observed"] = cluster_mean([r["ac1_observed"] for r in out["per_recording"]])
    out["aggregates"]["ac1_simulated"] = cluster_mean([r["ac1_simulated"] for r in out["per_recording"]])
    out["aggregates"]["ac1_simulated_permuted_horizons"] = cluster_mean([r["ac1_simulated_permuted_horizons"] for r in out["per_recording"]])
    out["archived_energy_mean"] = archived["M4"]["horizons"]["20"]["energy"]["mean"]
    out["archived_variogram_mean"] = archived["M4"]["horizons"]["20"]["variogram"]["mean"]
    out["note"] = ("The archived energy uses samples[::8] (8 of 64 members) and self-pairs; the variogram "
                   "averages cross-neuron pairs separately at each horizon and has no temporal-lag pairs. "
                   "A horizon permutation preserves both marginal-only scores but changes temporal order.")
    (OUT / "score_reconstruction.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
