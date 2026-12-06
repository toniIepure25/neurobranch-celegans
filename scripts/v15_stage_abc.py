"""V15 Stage A/B/C development-only model selection.

All selection is leave-one-recording-out inside the 16 training recordings.  The six
historical evaluation recordings are not loaded by this script.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from neurobranch.evaluation_final import mse
from neurobranch.v15 import (
    DirectRidge, FrozenAR3, FrozenMLP, FrozenNLinear, Persistence, RecursiveAR,
    common_windows, load_split, subset,
)

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
OUT = ROOT / ".research" / "neurobranch-v15" / "raw"
OUT.mkdir(parents=True, exist_ok=True)
V14 = ROOT / ".research" / "neurobranch-v14" / "raw"
GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
CONTEXTS = (12, 24, 48, 96, 192)


def make_model(name, alpha, cfg):
    stage = name.split("_")[0]
    if stage == "A2":
        return RecursiveAR(p=24, alpha=alpha)
    feature, mode = cfg["feature"], cfg["mode"]
    if stage == "A3":
        feature, mode = "raw", "per_neuron"
    elif stage == "A5":
        feature, mode = "raw", "shared"
    elif stage == "T1":
        feature, mode = "raw", "shared"
    elif stage == "T2":
        feature, mode = "multiscale", "shared"
    elif stage == "T3":
        feature, mode = "trend", "shared"
    elif stage == "L0":
        mode = "per_neuron"
    elif stage == "L1":
        mode = "shared"
    elif stage == "L2":
        mode = "shared_intercept"
    elif stage == "L3":
        mode = "partial"
    return DirectRidge(mode=mode, feature=feature, alpha=alpha, partial_lam=cfg.get("partial_lam", 10.0))


def cv_select(name, cfg, train, split):
    """LORO-CV inside train. Returns best alpha, CV MSE, folds."""
    best = None
    for alpha in GRID:
        fold = {}
        for rec in split.train:
            tr = subset(train, train.recordings != rec)
            te = subset(train, train.recordings == rec)
            model = make_model(name, alpha, cfg).fit(tr, split)
            p = model.predict(te)
            fold[rec] = mse(p, te.y)
        score = float(np.mean(list(fold.values())))
        row = {"alpha": alpha, "cv_mse": score, "fold_mse": fold}
        if best is None or score < best["cv_mse"]:
            best = row
    return best


def main():
    t0 = time.time(); split = load_split(2027)
    train = common_windows(split, split.train, 48, 16, min_origin=192)
    candidates = {}
    # Stage A references and CV-eligible models at C48.
    refs = {
        "A0_persistence": Persistence(),
        "A1_frozen_ar3": FrozenAR3(V14 / "fitted_models.npz"),
        "A4_frozen_nlinear": FrozenNLinear(V14 / "fitted_models.npz"),
        "A6_reconstructed_mlp": FrozenMLP(V14 / "e2_mlp_state.pt"),
    }
    for name, model in refs.items():
        model.fit(train, split)
        p = model.predict(train)
        candidates[name] = {"stage": "A", "reference": True, "cv_mse": None,
                            "train_in_sample_mse": float(mse(p, train.y)),
                            "params": int(getattr(model, "params", 0)),
                            "config": {"feature": "raw", "mode": "reference", "context": 48}}
    for name, cfg in {
        "A2_recursive": {"feature": "raw", "mode": "recursive", "context": 48, "p": 24},
        "A3_per_neuron_direct": {"feature": "raw", "mode": "per_neuron", "context": 48},
        "A5_shared_direct": {"feature": "raw", "mode": "shared", "context": 48},
    }.items():
        best = cv_select(name.split("_")[0], cfg, train, split)
        candidates[name] = {"stage": "A", "reference": False, **best, "config": cfg,
                            "params": None}
        print(name, {k: best[k] for k in ("alpha", "cv_mse")}, flush=True)
    # Stage B: context and feature candidates, all common-origin.
    for C in CONTEXTS:
        tr = common_windows(split, split.train, C, 16, min_origin=192)
        for stem, feat in (("T1_raw", "raw"), ("T2_multiscale", "multiscale"), ("T3_trend", "trend")):
            if stem == "T3_trend" and C < 48:
                continue
            name = f"{stem}_C{C}"
            cfg = {"feature": feat, "mode": "shared", "context": C}
            best = cv_select(stem.split("_")[0], cfg, tr, split)
            candidates[name] = {"stage": "B", "reference": False, **best, "config": cfg,
                                "params": None}
            print(name, {k: best[k] for k in ("alpha", "cv_mse")}, flush=True)
    # Stage C: compare sharing at the best Stage-B feature/context.
    b = [(v["cv_mse"], k, v["config"]) for k, v in candidates.items()
         if v["stage"] == "B" and v["cv_mse"] is not None]
    _, base_name, base_cfg = min(b, key=lambda z: z[0])
    tr = common_windows(split, split.train, base_cfg["context"], 16, min_origin=192)
    for stem in ("L0", "L1", "L2", "L3"):
        name = f"{stem}_at_{base_name}"
        cfg = dict(base_cfg)
        best = cv_select(stem, cfg, tr, split)
        candidates[name] = {"stage": "C", "reference": False, **best, "config": cfg,
                            "params": None, "base_stage_b": base_name}
        print(name, {k: best[k] for k in ("alpha", "cv_mse")}, flush=True)
    eligible = [(v["cv_mse"], k) for k, v in candidates.items() if v["cv_mse"] is not None]
    _, selected_name = min(eligible, key=lambda z: z[0])
    sel = candidates[selected_name]
    frozen = {"schema": "v15-frozen-config-v1", "selected_model": selected_name,
              "selected_stage": sel["stage"], "selected_config": sel["config"],
              "selected_alpha": sel["alpha"], "selected_cv_mse": sel["cv_mse"],
              "selection": "leave-one-recording-out inside the 16 training recordings; six test recordings not loaded",
              "common_min_origin": 192, "primary_horizon": 16,
              "candidate_count": len(candidates)}
    (ROOT / ".research" / "neurobranch-v15" / "V15_FROZEN_CONFIG.json").write_text(
        json.dumps(frozen, indent=2), encoding="utf-8")
    doc = {"schema": "v15-stage-abc-cv-v1", "candidates": candidates,
           "selected": selected_name, "runtime_seconds": time.time() - t0,
           "notes": ["All CV predictions are on held-out training recordings.",
                     "Reference models are not CV-eligible because they were fitted on all 16 train recordings in V14.",
                     "Test recordings were not loaded in this script."]}
    (OUT / "stage_abc_cv.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps({"selected": selected_name, "config": sel["config"], "alpha": sel["alpha"],
                      "cv_mse": sel["cv_mse"], "candidate_count": len(candidates),
                      "runtime": doc["runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
