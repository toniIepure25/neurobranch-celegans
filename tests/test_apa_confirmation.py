import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_synthetic_confirmation_and_separate_outcome_release(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import apa_confirm_copper as runner

    rng = np.random.default_rng(349)
    labels = np.asarray([f"cell{i}" for i in range(23)])
    params = {"labels": labels, "normalization_center": rng.uniform(size=23),
              "normalization_sd": rng.uniform(1, 2, size=23)}
    for fields in (("mean_weights", "mean_feature_center", "mean_feature_scale", "mean_intercept"),
                   ("matched_C48_weights", "matched_C48_center", "matched_C48_scale", "matched_C48_bias")):
        params.update(dict(zip(fields, (rng.normal(size=(19, 16)), np.zeros(19), np.ones(19), np.zeros(16)))))
    model_hash = "1" * 64
    monkeypatch.setattr(runner, "load_frozen", lambda _: (params, model_hash))
    animal = np.repeat(["fixture-1", "fixture-2", "fixture-3"], [54, 60, 68])
    origins = np.concatenate([runner.ORIGINS[:count] for count in (54, 60, 68)])
    history = rng.normal(size=(len(animal), 192, 23))
    target = rng.normal(size=(len(animal), 16, 23))
    histories, targets, predictions = [tmp_path / f"{name}.npz" for name in ("histories", "targets", "predictions")]
    np.savez(histories, animal=animal, origins=origins, labels=labels, history=history)
    np.savez(targets, animal=animal, origins=origins, labels=labels, target=target)
    lock, release, eligibility = [tmp_path / f"{name}.json" for name in ("lock", "release", "eligibility")]
    eligibility.write_text(json.dumps({"included_animals": [{"animal": name, "origins": origins[animal == name].tolist()}
                                                             for name in np.unique(animal)]}), encoding="utf-8")
    lock.write_text(json.dumps({"schema": runner.SCHEMA, "model_sha256": model_hash, "target_analyzable": 4,
                                "histories_sha256": runner.digest(histories), "targets_sha256": runner.digest(targets),
                                "eligibility_manifest_sha256": runner.digest(eligibility)}), encoding="utf-8")
    runner.predict(tmp_path, lock, eligibility, histories, predictions)
    release.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="separate authorized release"):
        runner.analyze(tmp_path, lock, predictions, tmp_path / "missing-targets.npz", release)
    release.write_text(json.dumps({"schema": runner.SCHEMA, "authorized": True, "custodian": "synthetic test",
                                   "owner_approval": "synthetic test", "lock_sha256": runner.digest(lock),
                                   "predictions_sha256": runner.digest(predictions),
                                   "targets_sha256": runner.digest(targets)}), encoding="utf-8")
    result = runner.analyze(tmp_path, lock, predictions, targets, release)
    with np.load(predictions, allow_pickle=False) as pred:
        y = (target - params["normalization_center"]) / params["normalization_sd"]
        paired = []
        for identity in np.unique(animal):
            keep = animal == identity
            mse = [np.mean((pred[f"point_C{context}"][keep] - y[keep]) ** 2) for context in (48, 192)]
            paired.append(np.log(mse[0] / mse[1]))
    assert result["n"] == 3
    assert result["mean_log_ratio"] == pytest.approx(np.mean(paired))
    assert not result["passes_statistical_gate"]
    with targets.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="target package hash"):
        runner.analyze(tmp_path, lock, predictions, targets, release)


def test_confirmation_rejects_duplicate_wrong_and_sparse_origins(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from apa_confirm_copper import ORIGINS, validate_rows

    with pytest.raises(ValueError, match="duplicate"):
        validate_rows(np.asarray(["a", "a"]), np.array([512, 512]))
    with pytest.raises(ValueError, match="grid"):
        validate_rows(np.asarray(["a"]), np.array([513]))
    with pytest.raises(ValueError, match="at least 54"):
        validate_rows(np.repeat(["a", "b", "c"], 53), np.tile(ORIGINS[:53], 3))


def _synthetic_package(tmp_path, monkeypatch):
    """Build a complete synthetic lock/eligibility/history package for fail-closed tests."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import apa_confirm_copper as runner

    rng = np.random.default_rng(771)
    labels = np.asarray([f"cell{i}" for i in range(23)])
    params = {"labels": labels, "normalization_center": rng.uniform(size=23),
              "normalization_sd": rng.uniform(1, 2, size=23)}
    for fields in (("mean_weights", "mean_feature_center", "mean_feature_scale", "mean_intercept"),
                   ("matched_C48_weights", "matched_C48_center", "matched_C48_scale", "matched_C48_bias")):
        params.update(dict(zip(fields, (rng.normal(size=(19, 16)), np.zeros(19), np.ones(19), np.zeros(16)))))
    model_hash = "3" * 64
    monkeypatch.setattr(runner, "load_frozen", lambda _: (params, model_hash))
    animal = np.repeat(["animal-a", "animal-b", "animal-c"], [54, 55, 56])
    origins = np.concatenate([runner.ORIGINS[:count] for count in (54, 55, 56)])
    history = rng.normal(size=(len(animal), 192, 23))
    target = rng.normal(size=(len(animal), 16, 23))
    paths = {name: tmp_path / f"{name}.npz" for name in ("histories", "targets", "predictions")}
    np.savez(paths["histories"], animal=animal, origins=origins, labels=labels, history=history)
    np.savez(paths["targets"], animal=animal, origins=origins, labels=labels, target=target)
    eligibility, lock, release = (tmp_path / f"{name}.json" for name in ("eligibility", "lock", "release"))
    eligibility.write_text(json.dumps({"included_animals": [
        {"animal": name, "origins": origins[animal == name].tolist()} for name in np.unique(animal)
    ]}), encoding="utf-8")

    def write_lock(**overrides):
        payload = {"schema": runner.SCHEMA, "model_sha256": model_hash, "target_analyzable": 3,
                   "histories_sha256": runner.digest(paths["histories"]),
                   "targets_sha256": runner.digest(paths["targets"]),
                   "eligibility_manifest_sha256": runner.digest(eligibility)}
        payload.update(overrides)
        lock.write_text(json.dumps(payload), encoding="utf-8")

    write_lock()
    return {"runner": runner, "params": params, "labels": labels, "animal": animal, "origins": origins,
            "model_hash": model_hash, "eligibility": eligibility, "lock": lock, "release": release,
            "write_lock": write_lock, **paths}


def test_predict_rejects_lock_model_hash_and_roster_mismatch(tmp_path, monkeypatch):
    fixture = _synthetic_package(tmp_path, monkeypatch)
    runner = fixture["runner"]
    fixture["write_lock"](model_sha256="4" * 64)
    with pytest.raises(ValueError, match="model or history hash"):
        runner.predict(tmp_path, fixture["lock"], fixture["eligibility"], fixture["histories"],
                       tmp_path / "predictions-a.npz")
    # Restore a consistent lock, then add an animal that the history package does not contain.
    fixture["write_lock"]()
    roster = json.loads(fixture["eligibility"].read_text(encoding="utf-8"))
    roster["included_animals"].append({"animal": "animal-z", "origins": [512]})
    fixture["eligibility"].write_text(json.dumps(roster), encoding="utf-8")
    fixture["write_lock"]()
    with pytest.raises(ValueError, match="disagree with the locked eligibility roster"):
        runner.predict(tmp_path, fixture["lock"], fixture["eligibility"], fixture["histories"],
                       tmp_path / "predictions-b.npz")


def test_predict_rejects_nonfinite_history_and_refuses_overwrite(tmp_path, monkeypatch):
    fixture = _synthetic_package(tmp_path, monkeypatch)
    runner = fixture["runner"]
    runner.predict(tmp_path, fixture["lock"], fixture["eligibility"], fixture["histories"],
                   fixture["predictions"])
    with pytest.raises(FileExistsError):
        runner.predict(tmp_path, fixture["lock"], fixture["eligibility"], fixture["histories"],
                       fixture["predictions"])
    with np.load(fixture["histories"], allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["history"][0, 0, 0] = np.nan
    np.savez(fixture["histories"], **arrays)
    fixture["write_lock"]()
    with pytest.raises(ValueError, match="history must be finite"):
        runner.predict(tmp_path, fixture["lock"], fixture["eligibility"], fixture["histories"],
                       tmp_path / "predictions-c.npz")


def test_analyze_rejects_row_mismatch_under_bound_release(tmp_path, monkeypatch):
    fixture = _synthetic_package(tmp_path, monkeypatch)
    runner = fixture["runner"]
    # A custodian error: the sequestered target package is bound by the lock but
    # carries a different animal label than the frozen prediction rows.
    with np.load(fixture["targets"], allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["animal"] = np.where(arrays["animal"] == "animal-a", "animal-x", arrays["animal"])
    np.savez(fixture["targets"], **arrays)
    fixture["write_lock"]()
    runner.predict(tmp_path, fixture["lock"], fixture["eligibility"], fixture["histories"],
                   fixture["predictions"])
    fixture["release"].write_text(json.dumps({
        "schema": runner.SCHEMA, "authorized": True, "custodian": "synthetic custodian",
        "owner_approval": "synthetic approval", "lock_sha256": runner.digest(fixture["lock"]),
        "predictions_sha256": runner.digest(fixture["predictions"]),
        "targets_sha256": runner.digest(fixture["targets"])}), encoding="utf-8")
    with pytest.raises(AssertionError, match="mismatch: animal"):
        runner.analyze(tmp_path, fixture["lock"], fixture["predictions"], fixture["targets"],
                       fixture["release"])


def test_power_and_full_gate_are_distinct(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from apa_confirmation_power import plan, sensitivity

    differences = np.array([.070487, .066961, .022288, .062221, .074531, .048026])
    base = plan(differences)
    assert base["scenarios"][1]["both_analyzable_animals"] == 35
    detail = sensitivity(base, differences)
    chosen = detail["expected_effects_normal_iid"][1]["effects"][2]
    assert chosen["power_against_zero"] > .95
    assert .49 < chosen["probability_both_statistical_gates"] <= .5
    assert detail["eligibility_binomial_iid"][1]["probability_at_least_35_from_42"] == pytest.approx(binom.sf(34, 42, .85))
