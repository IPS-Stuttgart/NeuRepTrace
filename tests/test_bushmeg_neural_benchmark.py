"""Scientific access, preprocessing, probability and checkpoint contracts.

All recordings in this file are synthetic. Optional neural training is stubbed
only in the scaler-equivalence test, which still exercises BrainDecoder.fit and
predict_proba; it does not report fabricated participant performance.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat
from scipy.special import softmax
from sklearn.covariance import OAS

from neureptrace import bushmeg_neural_benchmark as benchmark
from neureptrace.bushmeg_protocol_splits import _digest


REFERENCE = Path(__file__).resolve().parents[1] / "configs" / "bush_meg" / "neural_reference.json"


def _config(**updates):
    value = {
        "version": 1,
        "data_kind": "synthetic",
        "track": "evoked",
        "participants": [1, 2, 3],
        "targets": [1],
        "models": ["raw_logistic", "eegnet"],
        "protocols": ["source_only", "target_k", "target_full", "pooled_k"],
        "budgets": [1, 2, 4],
        "calibration_seeds": [0, 1],
        "model_seeds": [11, 22],
        "segments": "original",
        "training": {
            "epochs": 1,
            "batch_size": 4,
            "learning_rate": 0.001,
            "device": "cpu",
            "deterministic": True,
            "threads": 1,
        },
    }
    value.update(updates)
    return value


def _subjects():
    result = {}
    for participant in (1, 2, 3):
        rng = np.random.default_rng(participant)
        labels = np.tile([2, 7, 13], 20)
        times = np.arange(4, 34, dtype=float) / 100
        groups = np.repeat(np.arange(5), 12)
        starts = np.tile(np.arange(12) * 200, 5)
        baseline = rng.normal(size=(60, 3)) + participant
        data = rng.normal(size=(60, 3, len(times))).astype(np.float32)
        result[participant] = SimpleNamespace(
            participant=participant,
            data=data,
            baseline=baseline,
            labels=labels,
            trial_ids=np.array([f"{participant}:main:{i}" for i in range(len(labels))]),
            groups=groups,
            sampleinfo=np.column_stack((starts, starts + 499)),
            channels=np.array(["M1", "M2", "M3"]),
            times=times,
            sfreq=100.0,
            sha256=_digest([participant, "synthetic arrays"]),
            temporal_sha256=_digest([times.tolist(), "same three channels"]),
        )
    return result


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"models": ["raw_logistic", "fbcnet"]}, "evoked track"),
        ({"models": ["bandpower_logistic"]}, "evoked track"),
        ({"track": "spectral", "models": ["dct_logistic"]}, "spectral track"),
        ({"protocols": ["p2"]}, "protocols"),
        ({"participants": [1], "targets": [1], "protocols": ["source_only"]}, "Source protocols"),
    ],
)
def test_invalid_information_or_protocol_comparisons_are_rejected(updates, message):
    with pytest.raises(ValueError, match=message):
        benchmark.validate_config(_config(**updates))


def test_models_and_network_seeds_share_exact_trial_access(tmp_path):
    config = benchmark.validate_config(_config())
    subjects = _subjects()
    records, jobs = benchmark.plan_cells(subjects, config, tmp_path)
    manifest = benchmark.freeze_split(subjects[1], config)
    expected_cells = {(cell["k"], cell["seed"]): cell for cell in manifest["cells"]}
    evaluation = np.asarray(manifest["evaluation_indices"])
    access_by_fit = {}
    assert len(records) == len(jobs) == 56
    assert len({row["cell_id"] for row in records}) == 56
    for row in records:
        target, training, actual_evaluation = jobs[row["cell_id"]]
        assert target == 1
        np.testing.assert_array_equal(actual_evaluation, evaluation)
        assert row["evaluation_sha256"] == manifest["evaluation_sha256"]
        assert row["n_target_unlabeled"] == 0
        key = (row["protocol"], row["k"], row["calibration_seed"])
        access_by_fit.setdefault(key, set()).add(row["access_sha256"])
        if row["protocol"] in ("source_only", "pooled_k"):
            assert set(training) - {1} == {2, 3}
            for source in (2, 3):
                np.testing.assert_array_equal(training[source], np.arange(len(subjects[source].labels)))
            assert row["n_source_labeled"] == 120
        else:
            assert set(training) == {1}
            assert row["n_source_labeled"] == 0
        if row["protocol"] == "source_only":
            assert 1 not in training
            assert row["n_target_labeled"] == 0
        elif row["protocol"] == "target_full":
            np.testing.assert_array_equal(training[1], manifest["non_test_indices"])
            assert row["n_target_labeled"] == 48
        else:
            cell = expected_cells[(row["k"], row["calibration_seed"])]
            np.testing.assert_array_equal(training[1], cell["calibration_indices"])
            assert row["n_target_labeled"] == 3 * row["k"]
        if 1 in training:
            assert not np.intersect1d(training[1], evaluation).size
    assert all(len(accesses) == 1 for accesses in access_by_fit.values())
    # A separate network replicate cannot silently redraw calibration trials.
    other, _ = benchmark.plan_cells(subjects, dict(config, model_seeds=[99]), tmp_path / "other")
    for row in other:
        key = (row["protocol"], row["k"], row["calibration_seed"])
        assert row["access_sha256"] in access_by_fit[key]


def test_private_frozen_manifest_allows_subset_but_rejects_changed_calibration(tmp_path):
    subjects = _subjects()
    original_config = _config(budgets=[1, 2, 4], calibration_seeds=[0, 1])
    original = benchmark.freeze_split(subjects[1], original_config)
    reference_dir = tmp_path / "reference"
    reference_dir.mkdir()
    path = reference_dir / "part-1.json"
    path.write_text(json.dumps(original))
    pilot = _config(budgets=[2], calibration_seeds=[0])
    records, _ = benchmark.plan_cells(subjects, pilot, tmp_path / "pilot", reference_dir)
    assert records and all(row["evaluation_sha256"] == original["evaluation_sha256"] for row in records)
    changed = deepcopy(original)
    changed["cells"][0]["calibration_indices"][0] = original["evaluation_indices"][0]
    changed["manifest_sha256"] = _digest({key: value for key, value in changed.items() if key != "manifest_sha256"})
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="private frozen manifest does not reproduce"):
        benchmark.plan_cells(subjects, pilot, tmp_path / "rejected", reference_dir)


@pytest.mark.parametrize("protocol", benchmark.PROTOCOLS)
def test_heldout_values_and_labels_cannot_change_training_preprocessing(protocol):
    subjects = _subjects()
    config = _config(budgets=[2], calibration_seeds=[0])
    manifest = benchmark.freeze_split(subjects[1], config)
    cell = manifest["cells"][0]
    training = benchmark._access(subjects, 1, manifest, protocol, cell)
    evaluation = np.asarray(manifest["evaluation_indices"])
    before = benchmark._training_arrays(subjects, 1, training, evaluation)
    altered = deepcopy(subjects)
    changed = np.arange(len(altered[1].labels)) if protocol == "source_only" else evaluation
    altered[1].data[changed] *= -123.0
    altered[1].baseline[changed] += 1e5
    altered[1].labels[changed] = 999
    after = benchmark._training_arrays(altered, 1, training, evaluation)
    np.testing.assert_array_equal(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])
    assert before[3] == after[3]
    assert not np.array_equal(before[2], after[2])


def test_raw_logistic_and_actual_brain_decoder_share_channel_scaler(monkeypatch):
    pytest.importorskip("torch")
    from neureptrace.decoding import brain_decoder

    captured = {}
    rng = np.random.default_rng(42)
    scale = np.array([0.1, 5.0, 100.0])[None, :, None]
    train = (rng.normal(size=(12, 3, 64)) * scale + np.arange(3)[None, :, None]).astype(np.float32)
    test = (rng.normal(size=(5, 3, 64)) * scale + 7).astype(np.float32)
    labels = np.tile([-2, 3, 19], 4)

    class FakeClassical:
        classes_ = np.unique(labels)
        n_iter_ = np.array([1])

        def predict_proba(self, inputs):
            captured["raw_test"] = inputs.copy()
            return np.full((len(inputs), 3), 1 / 3)

    def classical_fit(inputs, labels_in, classes):
        assert inputs.dtype == np.float64
        captured["raw_train"] = inputs.copy()
        np.testing.assert_array_equal(labels_in, labels)
        np.testing.assert_array_equal(classes, np.unique(labels))
        return FakeClassical()

    class FakeNeural:
        history = [{"epoch": 1, "train_loss": 1.0}]

        def predict_proba(self, inputs):
            captured["neural_test"] = inputs.copy()
            return np.full((len(inputs), 3), 1 / 3)

    def neural_fit(estimator, model, inputs, targets):
        captured["neural_train"] = inputs.copy()
        np.testing.assert_array_equal(targets, np.tile([0, 1, 2], 4))
        return FakeNeural()

    monkeypatch.setattr(benchmark, "_fit_decoder", classical_fit)
    monkeypatch.setattr(brain_decoder, "build_brain_model", lambda *args, **kwargs: object())
    monkeypatch.setattr(brain_decoder, "_fit_classifier", neural_fit)
    settings = _config()["training"]
    times = np.arange(64) / 128
    for model in ("raw_logistic", "eegnet"):
        classes, _, _ = benchmark.fit_predict(model, train, labels, test, times, 128, settings, 17)
        np.testing.assert_array_equal(classes, np.unique(labels))
    np.testing.assert_allclose(captured["raw_train"].reshape(train.shape), captured["neural_train"], rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(captured["raw_test"].reshape(test.shape), captured["neural_test"], rtol=2e-6, atol=2e-7)
    assert captured["raw_test"].dtype == np.float64
    np.testing.assert_allclose(captured["neural_train"].mean(axis=(0, 2)), 0, atol=2e-7)
    np.testing.assert_allclose(captured["neural_train"].std(axis=(0, 2)), 1, atol=2e-7)
    saved = {name: values.copy() for name, values in captured.items()}
    changed_test = test.copy()
    changed_test[1:] *= -1000
    for model in ("raw_logistic", "eegnet"):
        benchmark.fit_predict(model, train, labels, changed_test, times, 128, settings, 17)
    np.testing.assert_array_equal(saved["raw_train"], captured["raw_train"])
    np.testing.assert_array_equal(saved["neural_train"], captured["neural_train"])
    np.testing.assert_array_equal(saved["raw_test"][0], captured["raw_test"][0])
    np.testing.assert_array_equal(saved["neural_test"][0], captured["neural_test"][0])


@pytest.mark.parametrize(("per_class", "n_features"), [(4, 30), (25, 4), (5, 1)])
def test_oas_probabilities_agree_with_sklearn_direct_covariance(per_class, n_features):
    rng = np.random.default_rng(912)
    labels = np.tile([-4, 7, 19], per_class)
    scales = np.geomspace(0.1, 8, n_features)
    train = rng.normal(size=(len(labels), n_features)) * scales
    train += (labels[:, None] == 7) * np.linspace(0.0, 0.4, n_features)
    test = rng.normal(size=(7, n_features)) * scales
    classes, probabilities, diagnostics = benchmark._oas_probabilities(train, labels, test)
    center = train.mean(axis=0)
    centered = train - center
    means = np.stack([centered[labels == value].mean(axis=0) for value in np.unique(labels)])
    residuals = centered - means[np.searchsorted(np.unique(labels), labels)]
    direct = OAS(assume_centered=True).fit(residuals)
    directions = np.linalg.solve(direct.covariance_, means.T)
    logits = (test - center) @ directions - 0.5 * np.einsum("cp,pc->c", means, directions)
    expected = softmax(logits, axis=1)
    np.testing.assert_array_equal(classes, np.unique(labels))
    np.testing.assert_allclose(probabilities, expected, rtol=2e-10, atol=2e-11)
    if n_features > 1:
        assert diagnostics["shrinkage"] == pytest.approx(direct.shrinkage_, abs=1e-14)
        assert 0 < direct.shrinkage_ < 1  # Exercise the actual inverse/Gram branches.
    # In one dimension every shrinkage coefficient gives the same covariance;
    # sklearn reports zero and the equivalent isotropic branch may report one.


def test_one_shot_lda_does_not_invent_covariance_scale_for_probabilities():
    with pytest.raises(ValueError, match="within-class residual variance"):
        benchmark._oas_probabilities(np.eye(3), np.array([1, 2, 3]), np.ones((2, 3)))


def _write_small_fieldtrip(path):
    rng = np.random.default_rng(113)
    times = np.arange(-50, 150, dtype=float) / 100
    labels = np.tile([4, 11], 10)
    data = rng.normal(size=(20, 3, len(times)))
    data[:, 0, times >= 0] += (labels == 11)[:, None] * 0.8
    trial_cells = np.empty(len(data), dtype=object)
    time_cells = np.empty(len(data), dtype=object)
    for row, trial in enumerate(data):
        trial_cells[row] = trial
        time_cells[row] = times
    starts = np.tile(np.arange(4) * 200, 5)
    savemat(
        path,
        {"data": {
            "trial": trial_cells,
            "time": time_cells,
            "label": np.array(["M1", "M2", "M3"], dtype=object),
            "trialinfo": labels,
            "sampleinfo": np.column_stack((starts, starts + 499)),
        }},
    )


def _run_arguments(tmp_path, monkeypatch):
    # Freeze this test's code receipt: another worker may be editing an unrelated
    # benchmark module during development, which is not the risk under test.
    monkeypatch.setattr(benchmark, "_code_receipt", lambda: {"commit": "synthetic-test", "modules_sha256": {"runner": "fixed-test-code"}})
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "SYNTHETIC_DATA.json").write_text(json.dumps({"data_kind": "synthetic", "purpose": "pytest fixture"}))
    _write_small_fieldtrip(raw / "Part1Data.mat")
    config = _config(
        participants=[1], targets=[1], models=["raw_logistic"], protocols=["target_k"],
        budgets=[2], calibration_seeds=[0], model_seeds=[13],
    )
    arguments = dict(data_dir=raw, cache_dir=tmp_path / "cache", output_dir=tmp_path / "run", reference_path=REFERENCE)
    return config, arguments


def test_prepare_fit_resume_and_corrupt_checkpoint_with_synthetic_mat(tmp_path, monkeypatch):
    config, arguments = _run_arguments(tmp_path, monkeypatch)
    prepared = benchmark.run(config, **arguments, prepare_only=True)
    assert prepared == {"status": "prepared_only", "planned": 1, "completed": 0}
    output = arguments["output_dir"]
    empty = pd.read_csv(output / "cell_metrics.csv")
    assert empty["status"].tolist() == ["not_run"]
    assert empty[list(benchmark.METRICS)].isna().all().all()
    assert not list((output / "cells").glob("*.json"))

    counts = benchmark.run(config, **arguments)
    assert counts == {"ok": 1, "error": 0, "infeasible": 0, "not_run": 0}
    metrics = pd.read_csv(output / "cell_metrics.csv")
    assert metrics["status"].tolist() == ["ok"]
    assert np.isfinite(metrics[list(benchmark.METRICS)].to_numpy()).all()
    assert metrics["n_test"].tolist() == [4]
    status = json.loads((output / "execution_status.json").read_text())
    assert status["data_kind"] == "synthetic"
    assert status["real_fits_completed"] == 0
    assert status["real_neural_fits_completed"] == 0
    manifest_path = next((output / "private_manifests").glob("*.json"))
    split = json.loads(manifest_path.read_text())
    with np.load(next((output / "private_predictions").glob("*.npz")), allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["trial_ids"], np.array(split["trial_ids"])[split["evaluation_indices"]])
        assert saved["probabilities"].shape == (4, 2)

    def no_refit(*args, **kwargs):
        raise AssertionError("A completed cell must resume without fitting again")

    monkeypatch.setattr(benchmark, "fit_predict", no_refit)
    assert benchmark.run(config, **arguments) == counts
    checkpoint_path = next((output / "cells").glob("*.json"))
    checkpoint = json.loads(checkpoint_path.read_text())
    checkpoint["record"]["access_sha256"] = "changed-permitted-rows"
    checkpoint_path.write_text(json.dumps(checkpoint))
    with pytest.raises(ValueError, match="Stale or corrupt checkpoint"):
        benchmark.run(config, **arguments)


def test_stale_config_rejected_without_overwriting_existing_split(tmp_path, monkeypatch):
    config, arguments = _run_arguments(tmp_path, monkeypatch)
    benchmark.run(config, **arguments, prepare_only=True)
    output = arguments["output_dir"]
    protected = [output / "run_manifest.json", output / "cell_metrics.csv", *list((output / "private_manifests").glob("*.json"))]
    before = {path: path.read_bytes() for path in protected}
    changed = dict(config, budgets=[1])
    with pytest.raises(ValueError, match="manifest differs"):
        benchmark.run(changed, **arguments, prepare_only=True)
    for path, content in before.items():
        assert path.read_bytes() == content, f"Stale run altered {path.name} before rejecting it"


def test_missing_private_inputs_do_not_produce_results(tmp_path):
    config = _config(data_kind="real", participants=[1], targets=[1], models=["raw_logistic"], protocols=["target_full"])
    with pytest.raises(FileNotFoundError, match="No real-data scores were produced"):
        benchmark.run(config, data_dir=tmp_path / "absent", cache_dir=tmp_path / "cache", output_dir=tmp_path / "run", reference_path=REFERENCE)
    assert not (tmp_path / "run" / "cell_metrics.csv").exists()
    assert not (tmp_path / "run" / "run_manifest.json").exists()
