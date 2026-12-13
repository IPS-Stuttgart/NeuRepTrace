"""Matched target budgets, label isolation and calibrated neural exports."""

import json

import numpy as np
import pandas as pd
import pytest

from neureptrace import neural_decode
from neureptrace.dataset_config import load_epoch_dataset_from_config
from neureptrace.io.dataset import EpochDataset
from neureptrace.neural_protocols import adapt_channels, neural_splits


@pytest.fixture
def data():
    metadata = pd.DataFrame(
        {
            "subject": np.repeat(["a", "b", "c"], 12),
            "run": np.tile(np.repeat([1, 2, 3], 4), 3),
            "label": ["left", "right"] * 18,
            "trial": np.tile(np.arange(12), 3),
        }
    )
    epochs = np.random.default_rng(7).normal(size=(36, 3, 200))
    epochs[:, 0, 0] = np.arange(len(epochs))
    return EpochDataset(epochs, np.arange(200) / 200, ["C3", "C4", "Pz"], metadata)


@pytest.fixture
def fit_log(monkeypatch):
    log = []

    class Estimator:
        def __init__(self, **kwargs):
            self.provenance_ = dict(name=kwargs["name"], mode=kwargs.get("mode"), checkpoint="example")

        def fit(self, X, y):
            self.train = X[:, 0, 0].astype(int)
            np.testing.assert_array_equal(y, self.train % 2)
            log.append((self.train, []))

        def predict_proba(self, X):
            log[-1][1].append(X[:, 0, 0].copy())
            return np.tile([0.95, 0.05], (len(X), 1))

    monkeypatch.setattr(neural_decode, "BrainDecoder", Estimator)
    monkeypatch.setattr(neural_decode, "BrainProbe", Estimator)
    return log


def _evaluate(data, **options):
    kwargs = dict(label_column="label", group_column="subject", trial_id_column="trial", run_column="run", models=["eegnet"])
    return neural_decode.evaluate_neural_decoders(data, **(kwargs | options))


def test_paired_evaluation_and_access_counts(data, fit_log):
    expected = None
    for arm, k, n_train, labeled, unlabeled in [
        ("p1", None, 24, 0, 0),
        ("p2", 2, 24, 0, 4),
        ("p2-full", None, 24, 0, 8),
        ("p3", 2, 28, 4, 0),
        ("p3-target", 2, 4, 4, 0),
        ("p4", None, 8, 8, 0),
    ]:
        summary, table = _evaluate(data, protocol=arm, shots=k)
        assert table.validate(profile="canonical").is_valid
        assert len(summary) == 3 and len(table.frame) == 12
        assert summary.n_train.eq(n_train).all()
        assert summary.n_target_labeled.eq(labeled).all()
        assert summary.n_target_unlabeled.eq(unlabeled).all()
        assert summary.n_source_labeled.eq(n_train - labeled).all()
        current = (table.frame.sample_index.tolist(), summary.evaluation_hash.tolist())
        if expected is None:
            expected = current
        assert current == expected
        for fold, (train, _) in enumerate(fit_log[-3:]):
            test = table.frame.query("fold == @fold").sample_index
            assert set(train).isdisjoint(test)
            assert data.metadata.iloc[test].run.nunique() == 1
            assert (train // 12 == fold).sum() == labeled


def test_matched_unlabeled_draw_respects_groups_and_is_nested(data):
    meta = data.metadata
    options = dict(protocol="p2", folds=3, seed=7, runs=meta.run.to_numpy(), trial_ids=meta.trial.to_numpy(), calibration="none")

    def first(labels, shots):
        return next(neural_splits(labels, meta.subject.to_numpy(), shots=shots, **options))

    labels = (meta.label == "right").to_numpy(dtype=int)
    plan = first(labels, 2)
    assert set(plan.adapt).isdisjoint(plan.test)
    assert set(plan.adapt).issuperset(first(labels, 1).adapt)
    labels[:12] = 1 - labels[:12]
    np.testing.assert_array_equal(plan.adapt, first(labels, 2).adapt)
    train, extra, test = (data.data[idx] for idx in (plan.train, plan.adapt, plan.test))
    adjusted = adapt_channels(train, extra, test)
    test[1:] *= 100
    np.testing.assert_allclose(adjusted[0], adapt_channels(train, extra, test)[0])
    with pytest.raises(ValueError, match="zero-variance"):
        adapt_channels(train, extra * 0, test)


@pytest.mark.parametrize(
    ("protocol", "calibration", "shots", "n_fit", "n_cal"),
    [
        ("loso", "temperature", None, 12, 12),
        ("p1", "temperature", None, 12, 12),
        ("p3", "target-temperature", 1, 24, 2),
        ("within", "temperature", None, 4, 4),
        ("p4", "temperature", None, 4, 4),
    ],
)
def test_train_calibrate_and_score_are_disjoint(data, fit_log, protocol, calibration, shots, n_fit, n_cal):
    summary, table = _evaluate(data, protocol=protocol, calibration=calibration, shots=shots, run_column=None if protocol == "loso" else "run")
    assert summary.n_train.eq(n_fit).all()
    assert summary.n_calibration.eq(n_cal).all()
    assert table.validate(profile="canonical").is_valid
    for train, (test, cal) in fit_log:
        assert len(train) == n_fit and len(cal) == n_cal
        assert len(np.unique(np.r_[train, test, cal])) == len(train) + len(test) + len(cal)
        if protocol in {"p1", "loso"}:
            assert len(np.unique(cal // 12)) == 1
            assert set(cal // 12).isdisjoint(train // 12)
            assert set(cal // 12).isdisjoint(test // 12)
        if protocol == "p3":
            assert set(cal // 12) == set(test // 12)
            assert set(train // 12).isdisjoint(test // 12)
    raw = table.frame.query("emission_mode == 'uncalibrated'")
    scaled = table.frame.query("emission_mode == 'calibrated'")
    assert list(raw.sample_index) == list(scaled.sample_index)
    assert scaled.calibration_fold.str.len().gt(0).all()
    assert scaled.temperature.eq(5).all()
    assert raw.confidence.mean() > scaled.confidence.mean()
    assert set(raw.model_hash).isdisjoint(scaled.model_hash)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"protocol": "p3"}, "shots"),
        ({"protocol": "p3", "shots": 5}, "Insufficient labeled"),
        ({"protocol": "p2", "shots": 8}, "Insufficient unlabeled"),
        ({"protocol": "p1", "calibration": "target-temperature"}, "requires p3"),
        ({"protocol": "p1", "shots": 2}, "shots"),
        ({"protocol": "p1", "trial_id_column": "run"}, "Duplicate"),
        ({"protocol": "p1", "models": ["eegnet", "cbramod"]}, "neural.backbones"),
        ({"models": ["cbramod"], "mode": "linear", "augmentation": {"gaussian_noise": {}}}, "Frozen"),
        ({"models": ["cbramod"], "mode": "random", "cache_dir": "cache"}, "frozen"),
        ({"models": ["cbramod"], "backbones": {"cbramod": {"modality": "eeg", "units": "V"}}, "preprocessing": {"modality": "meg"}}, "modality"),
    ],
)
def test_bad_plans_fail_before_training(data, fit_log, options, message):
    with pytest.raises(ValueError, match=message):
        _evaluate(data, **options)
    assert not fit_log


def test_foundation_cli_options_and_shared_predictions(data, fit_log, tmp_path, monkeypatch):
    monkeypatch.setattr(neural_decode, "load_epoch_dataset_from_config", lambda *a, **kw: data)
    cfg = tmp_path / "data.json"
    config = {
        "decoding": {"label_column": "label", "group_column": "subject"},
        "neural": {
            "protocol": "p3",
            "shots": 1,
            "trial_id_column": "trial",
            "mode": "nonlinear",
            "models": ["eegnet", "cbramod"],
            "backbones": {"cbramod": {"modality": "eeg", "units": "V"}},
        },
    }
    cfg.write_text(json.dumps(config))
    assert neural_decode.main([str(cfg), "--output-dir", str(tmp_path), "--mode", "linear"]) == 0
    summary = pd.read_csv(tmp_path / "summary.csv")
    obs = pd.read_csv(tmp_path / "observations.csv")
    assert set(obs["mode"]) == {"supervised", "linear"}
    assert summary.groupby("subject").evaluation_hash.nunique().eq(1).all()
    assert summary.n_target_labeled.eq(2).all() and summary.n_source_labeled.eq(24).all()
    assert json.loads(summary.query("decoder == 'cbramod'").model_kwargs.iloc[0])["checkpoint"] == "example"
    assert obs.groupby("sample_index").decoder.nunique().eq(2).all()


def test_mne_layout_must_match_every_file(tmp_path):
    import mne

    files = []
    for idx in range(3):
        info = mne.create_info(["A", "B"], 50, "mag")
        info["chs"][0]["loc"][:3] = [0.02, 0.01, 0.01 if idx < 2 else 0.04]
        path = tmp_path / f"part{idx}-epo.fif"
        mne.EpochsArray(np.ones((2, 2, 24)), info, verbose=False).save(path, verbose=False)
        files.append(path.name)

    def load(paths):
        return load_epoch_dataset_from_config({"dataset": {"type": "mne_epochs", "epochs_files": paths}}, base_dir=tmp_path)

    assert [ch["ch_name"] for ch in load(files[:2]).sensor_geometry] == ["A", "B"]
    assert load(files).sensor_geometry is None
    subset = load(files[:2]).with_channels(["B"])
    assert [ch["ch_name"] for ch in subset.sensor_geometry] == ["B"]
