"""Restricted Copper dependence factorial with independent source and target classes."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from apa_followup_copper import load_assay
from neurobranch.apa.distribution import GaussianMixture, correlation
from neurobranch.v15.models import _ridge

H, N = 4, 8
SEED = 43911


def activity(x):
    return np.abs(np.diff(x, axis=1)).mean(axis=1)


def masked_mean(array, mask):
    return (array * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)


def aux_features(x, mask):
    recent = x[:, -9:]
    return np.column_stack((masked_mean(activity(recent), mask),
                            masked_mean(recent[:, -1] - recent[:, 0], mask),
                            mask.mean(axis=1)))


def fit_scales(cal_resid, cal_state, eval_state):
    squared = cal_resid**2
    pooled = np.maximum(squared.mean(axis=0), 1e-10)
    states = []
    for level in (False, True):
        state = cal_state == level
        states.append(np.sqrt((np.where(state, squared, 0).sum(axis=0) + 60 * pooled)
                              / (state.sum(axis=0) + 60)))
    stacked = np.stack(states)
    dims = np.arange(squared.shape[1])
    return stacked[cal_state.astype(int), dims], stacked[eval_state.astype(int), dims], stacked


def fit_dependence(residual, scale, groups, fixed):
    z = residual / scale
    rows = []
    for state in (False, True):
        selected = z[groups == state]
        n = len(selected)
        if n < 2:
            rows.append(fixed)
        else:
            rows.append((n * correlation(selected, .20) + 140 * fixed) / (n + 140))
    return np.asarray(rows)


def projected_nll(mean, scale, corr, target):
    projected = []
    for h in range(H):
        ix = slice(h*N, (h+1)*N)
        chol = np.linalg.cholesky(corr[:, ix, ix])
        diff = (target[:, ix] - mean[:, ix]) / scale[:, ix]
        z = np.linalg.solve(chol, diff[..., None])[..., 0]
        projected.append(.5 * (N * np.log(2 * np.pi) + (z**2).sum(axis=1))
                         + np.log(scale[:, ix]).sum(axis=1) + np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=1))
    return np.column_stack(projected)


def compare(values, recordings):
    pooled = {k: float(a.mean()) for k, a in values.items()}
    return {"equal_recording": pooled,
            "per_recording": {str(r): {k: float(a[recordings == r].mean()) for k, a in values.items()}
                              for r in np.unique(recordings)}}


def paired_atlas(base, fitted, recordings, regimes):
    contrasts = {k: base[k] - fitted[k] for k in base}
    ids = np.unique(recordings)
    row_nll = np.array([contrasts["joint_nll"][recordings == r].mean() for r in ids])
    horizon_nll = np.stack([contrasts["horizon_nll"][recordings == r].mean(axis=0) for r in ids])
    denominator = np.maximum(np.sqrt((horizon_nll**2).mean(axis=0)), 1e-12)
    all_signs = np.asarray(list(itertools.product((-1, 1), repeat=len(ids))))
    max_stats = np.abs((all_signs @ horizon_nll / len(ids)) / denominator).max(axis=1)
    observed = np.abs(horizon_nll.mean(axis=0) / denominator)
    rng = np.random.default_rng(9981)
    draws = rng.integers(len(ids), size=(10000, len(ids)))
    return {
        "support_recordings": int(len(ids)),
        "recording_order": ids.tolist(),
        "mse_horizon_by_class": contrasts["squared_error"].mean(axis=0).reshape(H, N).tolist(),
        "crps_horizon_by_class": contrasts["crps"].mean(axis=0).reshape(H, N).tolist(),
        "joint_nll_gain": float(row_nll.mean()),
        "paired_joint_nll_95": np.quantile(row_nll[draws].mean(axis=1), [.025, .975]).tolist(),
        "projected_horizon_nll_gain": horizon_nll.mean(axis=0).tolist(),
        "projected_horizon_max_t_p": (max_stats[:, None] >= observed - 1e-12).mean(axis=0).tolist(),
        "dependence_variogram_gains": {k: float(a.mean()) for k, a in contrasts.items() if "variogram" in k},
        "negative_transfer_fraction": float((contrasts["joint_nll"] < 0).mean()),
        "negative_transfer_recording_fraction": float((row_nll < 0).mean()),
        "by_regime": {str(s): {"n_windows": int((regimes == s).sum()),
                              "n_recordings": int(len(np.unique(recordings[regimes == s]))),
                              "nll_gain": float(contrasts["joint_nll"][regimes == s].mean())}
                      for s in (False, True) if np.any(regimes == s)},
    }


def run(archive, out):
    wall, cpu = time.monotonic(), time.process_time()
    labels, windows, means = load_assay(archive)
    train, cal, test = [windows[k] for k in ("train", "validation", "evaluation")]
    cal_y, test_y = [w.y[:, :H, :N].reshape(len(w.y), -1) for w in (cal, test)]
    cal_local, local = [means[k]["multiscale_C192"][:, :H, :N].reshape(-1, H*N)
                        for k in ("validation", "evaluation")]
    cal_resid = cal_y - cal_local
    train_local_activity = activity(train.x[:, -9:, :N])
    local_cut = np.median(train_local_activity, axis=0)
    cal_a, test_a = [activity(w.x[:, -9:, :N]) for w in (cal, test)]
    local_cal_state = np.tile(cal_a > local_cut, (1, H))
    local_test_state = np.tile(test_a > local_cut, (1, H))
    cal_scale, score_scale, local_scales = fit_scales(cal_resid, local_cal_state, local_test_state)
    fixed = correlation(cal_resid / cal_scale)
    auxiliary = [w.x[:, :, N:] for w in (train, cal, test)]
    complete = [np.ones((len(a), a.shape[2]), dtype=bool) for a in auxiliary]
    all_x, x_cal, x = [aux_features(a, m) for a, m in zip(auxiliary, complete)]
    threshold = np.median(all_x[:, 0])
    pop_cal_state, pop_state = x_cal[:, 0] > threshold, x[:, 0] > threshold
    _, pop_scale, pop_scales = fit_scales(cal_resid / cal_scale,
                                         np.broadcast_to(pop_cal_state[:, None], cal_resid.shape),
                                         np.broadcast_to(pop_state[:, None], test_y.shape))
    pop_scale *= score_scale
    pop_bank = fit_dependence(cal_resid, cal_scale, pop_cal_state, fixed)
    own_cut = np.median(train_local_activity.mean(axis=1))
    own_cal_state, own_state = cal_a.mean(axis=1) > own_cut, test_a.mean(axis=1) > own_cut
    own_bank = fit_dependence(cal_resid, cal_scale, own_cal_state, fixed)
    w, center, sd, bias = _ridge(x_cal, cal_resid, 20)
    pop_mean = local + ((x - center) / sd) @ w + bias
    score_rows, atlas = {}, {}
    arrays = {"target": test_y, "calibration_target": cal_y, "calibration_mean": cal_local, "calibration_scale": cal_scale,
              "origin": test.origins, "absolute_target_indices": 320 + test.origins[:, None] + np.arange(H),
              "recordings": test.recordings, "mask": np.ones_like(test_y, dtype=bool),
              "auxiliary_activity": x[:, 0], "auxiliary_state": pop_state,
              "own_coordinate_scale_fit": local_scales, "aux_scale_correction_fit": pop_scales,
              "aux_mean_weights": w, "aux_mean_feature_center": center, "aux_mean_feature_scale": sd, "aux_mean_intercept": bias}

    def score(name, mean, scale, bank, route):
        matrices = bank[route]
        per = GaussianMixture.normal(mean, scale, matrices).score(test_y, H, N, SEED)
        per["horizon_nll"] = projected_nll(mean, scale, matrices, test_y)
        score_rows[name] = compare(per, test.recordings)
        arrays.update({f"{name}_{k}": a for k, a in (("mean", mean), ("scale", scale), ("corr_bank", bank), ("route", route))})
        return per

    zero = np.zeros(len(test_y), dtype=int)
    base = score("local_ownV_staticD", local, score_scale, fixed[None], zero)
    for m, v, d in itertools.product((0, 1), repeat=3):
        if m == v == d == 0:
            continue
        name = f"M{m}V{v}D{d}"
        per = score(name, pop_mean if m else local, pop_scale if v else score_scale,
                    pop_bank if d else fixed[None], pop_state.astype(int) if d else zero)
        atlas[name] = paired_atlas(base, per, test.recordings, pop_state)
    rng = np.random.default_rng(33761)
    null_cal, null_test = rng.normal(size=len(cal_y)) > 0, rng.normal(size=len(test_y)) > 0
    delay_vals = [masked_mean(activity(a[:, -41:-32]), mask) for a, mask in zip(auxiliary, complete)]
    delay_cut = np.median(delay_vals[0])
    delay_cal, delay_eval = [z > delay_cut for z in delay_vals[1:]]
    for name, bank, route in [
        ("own_activity_D", own_bank, own_state),
        ("irrelevant_D", fit_dependence(cal_resid, cal_scale, null_cal, fixed), null_test),
        ("misaligned_D", fit_dependence(cal_resid, cal_scale, delay_cal, fixed), delay_eval),
        ("independent_D", np.eye(H*N)[None], zero),
        ("fixed_V_static_D", fixed[None], zero),
    ]:
        held_scale = score_scale if name != "fixed_V_static_D" else np.broadcast_to(
            np.sqrt(np.mean(cal_resid**2, axis=0)), score_scale.shape)
        per = score(name, local, held_scale, bank, route.astype(int))
        atlas[name] = paired_atlas(base, per, test.recordings, pop_state)

    ranked = np.argsort(-activity(auxiliary[0][:, -9:]).var(axis=0), kind="stable")
    random_ranked = rng.permutation(auxiliary[0].shape[2])
    for strategy in ("ranked", "random", "ranked_mcar"):
        full_missing = [rng.random(mask.shape) < .45 for mask in complete] if strategy == "ranked_mcar" else complete
        for count in (4, 8, 15):
            selection = random_ranked[:count] if strategy == "random" else ranked[:count]
            use = [np.array(mask, copy=True) for mask in full_missing]
            for mask in use:
                mask[:, np.setdiff1d(np.arange(mask.shape[1]), selection)] = False
            a, b, c = [aux_features(data, mask)[:, 0] for data, mask in zip(auxiliary, use)]
            cut = np.median(a)
            route_cal, route = b > cut, c > cut
            bank = fit_dependence(cal_resid, cal_scale, route_cal, fixed)
            # Missing all requested observations selects the exact fixed correlation.
            eligible = use[-1].any(axis=1)
            route_index = np.where(eligible, route.astype(int) + 1, 0)
            tag = f"budget_{strategy}_{count}"
            per = score(tag, local, score_scale, np.concatenate([fixed[None], bank]), route_index)
            score_rows[tag]["mean_aux_read"] = float(use[-1].sum(axis=1).mean())
            score_rows[tag]["fully_missing_fraction"] = float((~eligible).mean())
            arrays[f"{tag}_aux_mask"] = use[-1]
            atlas[tag] = paired_atlas(base, per, test.recordings, pop_state)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "bio_laws.npz", **arrays)
    output = {"schema": "apa-bio-dependence-01", "metric": "v14-eval-1 with analytic Gaussian extension",
              "seed": SEED, "targets": labels[:N], "auxiliary": labels[N:], "n_evaluation_recordings": 6,
              "score": score_rows, "atlas": atlas, "runtime": {"wall_seconds": time.monotonic()-wall,
                                                              "process_cpu_seconds": time.process_time()-cpu}}
    (out / "bio_dependence.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({k: round(v["equal_recording"]["joint_nll"], 4) for k, v in score_rows.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.archive, args.out)


if __name__ == "__main__":
    main()
