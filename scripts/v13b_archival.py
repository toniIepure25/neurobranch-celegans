"""Close archival gaps where the frozen data and configuration permit.

Categories:
  A exact replay from saved outputs (M4/M5 H5 predictive archive here)
  B deterministic reconstruction from saved fitted parameters (M4/M5)
  C refit with original frozen configuration (M1/M2/M3; labeled)
  D unresolved (M6-M11 controls not all independently replayed)
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np

from neurobranch.metric_audit.reference import joint_law
from neurobranch.metric_audit.reconstruct import load_params, load_split

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
OUT = ROOT / ".research" / "neurobranch-v13-finalization" / "raw"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    by, split, audit = load_split()
    test = split["test"]
    Y = {r: by[r].Y[320:] for r in test}
    arrays = {}
    meta = {"schema": "v13b-archival-v1", "test_recordings": test, "split_audit": audit,
            "categories": {}, "software": {"python": sys.version, "numpy": np.__version__,
                          "platform": platform.platform()}}
    # M4/M5 H5 predictive archive: complete mean and covariance per primary origin.
    for mid in ("M4", "M5"):
        p = load_params(mid)
        means, covs, targets, origins, recs = [], [], [], [], []
        for te in test:
            yy = Y[te]
            for t in range(8, len(yy) - 21, 12):
                law = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"],
                                np.r_[yy[t], yy[t] - yy[t - 1], 1.0], 5)
                means.append(law.means); covs.append(law.covariances)
                targets.append(yy[t:t + 5])
                origins.append(t); recs.append(te)
        arrays[f"{mid}_H5_mean"] = np.asarray(means, float)
        arrays[f"{mid}_H5_cov"] = np.asarray(covs, float)
        arrays[f"{mid}_H5_target"] = np.asarray(targets, float)
        arrays[f"{mid}_H5_origin"] = np.asarray(origins, int)
        arrays[f"{mid}_H5_recording"] = np.asarray(recs)
        meta["categories"][f"{mid}_H5_predictive"] = {
            "category": "A/B", "n_origins": len(origins), "shape": list(np.asarray(covs).shape),
            "note": "complete Gaussian predictive law for H5; deterministic from frozen params",
        }
    # Local baselines: refit from each test prefix under the original V13 configuration.
    try:
        from neurobranch.v12.models import fit_increment_ar, fit_local_ar
        from neurobranch.v13.reevaluation import _from_local_ar, persistence_candidate, independent_noise_candidate
        for mid in ("M1", "M2", "M3"):
            for te in test:
                Yp = by[te].Y[:320]
                if mid == "M1":
                    c = _from_local_ar(fit_local_ar(Yp, 1), mid, "per test 320-frame prefix")
                elif mid == "M2":
                    c = _from_local_ar(fit_local_ar(Yp, 3), mid, "per test 320-frame prefix")
                else:
                    c = _from_local_ar(fit_increment_ar(Yp, 3), mid, "per test 320-frame prefix")
                for k in ("A", "G", "Q", "H", "R", "offset"):
                    arrays[f"{mid}__{te}__{k}"] = np.asarray(getattr(c, k), float)
        for mid, fn in (("M0", persistence_candidate), ("M12", independent_noise_candidate)):
            for te in test:
                c = fn(by[te].Y[:320], mid)
                for k in ("A", "G", "Q", "H", "R", "offset"):
                    arrays[f"{mid}__{te}__{k}"] = np.asarray(getattr(c, k), float)
        meta["categories"]["M0_M1_M2_M3_M12"] = {
            "category": "C", "note": "refit from the frozen 320-frame test prefix; no byte-identical claim",
            "models": ["M0", "M1", "M2", "M3", "M12"], "recordings": test,
        }
    except Exception as exc:  # noqa: BLE001
        meta["categories"]["M0_M1_M2_M3_M12"] = {"category": "D", "error": repr(exc)}
    for mid in ("M6", "M7", "M8", "M9", "M10", "M11"):
        meta["categories"][mid] = {"category": "D", "note": "not independently replayed in V13-B; no parameter archive"}
    np.savez_compressed(OUT / "archival_parameters_and_H5_predictive.npz", **arrays)
    (OUT / "archive_manifest.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print("saved", len(arrays), "arrays;", (OUT / "archival_parameters_and_H5_predictive.npz").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
