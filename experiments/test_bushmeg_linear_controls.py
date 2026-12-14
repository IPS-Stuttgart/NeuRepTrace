"""Training-only selection and representation checks for the linear controls."""

from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from scipy.fft import dct
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler

import bushmeg_linear_controls as control
from neureptrace.bushmeg_protocol_features import SubjectFeatures, fit_whitener


def _data():
    rng = np.random.default_rng(42)
    signals = rng.normal(size=(48, 3, 9)).astype(np.float32)
    signals[32:] = 4 * signals[32:] + 3
    blocks = [dct(signals[:, :, s].astype(float), type=2, norm="ortho", axis=2)[:, :, :3].transpose(0, 2, 1) for s in (slice(0, 5), slice(4, 9))]
    coefficients = np.concatenate(blocks, axis=1)
    scale = np.tile([np.sqrt(5), 0, 0], 2)
    return signals, coefficients, scale, rng.normal(size=(48, 3))


def test_raw_and_dct_share_raw_training_moments(monkeypatch):
    monkeypatch.setattr(control, "CHUNK_SIZE", 7)
    signals, coefficients, dc_scale, _ = _data()
    train, test = np.arange(32), np.arange(32, 48)
    scale = StandardScaler().fit(signals[train].astype(float).transpose(0, 2, 1).reshape(-1, 3))
    actual, evaluation = control._feature_pair(signals, coefficients, dc_scale, train, test, "raw")
    normalized = (signals.astype(float) - scale.mean_[None, :, None]) / scale.scale_[None, :, None]
    np.testing.assert_allclose(actual, normalized[train].reshape(32, -1), atol=1e-12)
    np.testing.assert_allclose(evaluation, normalized[test].reshape(16, -1), atol=1e-12)
    transformed = np.concatenate(
        [dct(normalized[:, :, s], type=2, norm="ortho", axis=2)[:, :, :3].transpose(0, 2, 1) for s in (slice(0, 5), slice(4, 9))], axis=1
    )
    actual, evaluation = control._feature_pair(signals, coefficients, dc_scale, train, test, "dct")
    np.testing.assert_allclose(actual, transformed[train].reshape(32, -1), atol=1e-12)
    np.testing.assert_allclose(evaluation, transformed[test].reshape(16, -1), atol=1e-12)


def test_dct_white_matches_paper_transform():
    signals, coefficients, dc_scale, baselines = _data()
    train, test = np.arange(32), np.arange(32, 48)
    subject = SubjectFeatures("1", "main", coefficients, baselines, dc_scale, np.tile(np.arange(16), 3), np.arange(48), None, None, np.arange(3), np.arange(9), "synthetic")
    whitener = fit_whitener(baselines[train])
    expected = subject.transform(whitener, train)
    rms = np.linalg.norm(expected.astype(np.float64).ravel()) / np.sqrt(expected.size)
    actual, evaluation = control._feature_pair(signals, coefficients, dc_scale, train, test, "dct-white", baselines)
    assert actual.dtype == evaluation.dtype == np.float64
    rounded = expected.copy()
    rounded /= rms
    np.testing.assert_array_equal(actual, rounded.astype(np.float64))
    np.testing.assert_allclose(actual, expected / rms, atol=1e-7)
    np.testing.assert_allclose(evaluation, subject.transform(whitener, test) / rms, atol=1e-7)


@pytest.mark.parametrize("representation", ["raw", "dct", "dct-white"])
def test_penalty_uses_inner_labels_only_and_final_fit_starts_fresh(monkeypatch, representation):
    signals, coefficients, dc_scale, baselines = _data()
    labels = np.tile(np.arange(16), 3)
    calls = []

    def fake_fit(features, y, classes, penalty, model=None):
        calls.append((len(y), penalty, model is None))
        q = {0.001: 0.2, 0.01: 0.8, 0.1: 0.5, 1.0: 0.3}[penalty]

        def probabilities(features):
            p = np.full((len(features), 16), (1 - q) / 15)
            p[np.arange(len(features)), np.arange(len(features)) % 16] = q
            return p

        return SimpleNamespace(predict_proba=probabilities, n_iter_=np.array([7]))

    monkeypatch.setattr(control, "_fit_model", fake_fit)

    def run(y):
        return control.linear_control(
            signals, coefficients, dc_scale, y, None, np.arange(32), np.arange(16), np.arange(16, 32), np.arange(32, 48), representation, baseline_means=baselines
        )

    first = run(labels)
    labels[32:] = np.roll(labels[32:], 1)
    second = run(labels)
    assert first["selected_C"] == second["selected_C"] == 0.01
    assert first["selection_loss"] == second["selection_loss"] == pytest.approx(-np.log(0.8))
    assert first["hits"] == 16 and second["hits"] == 0
    assert calls[:5] == [(16, c, i == 0) for i, c in enumerate(control.C_GRID)] + [(32, 0.01, True)]
    assert first["n_iter"] == 7


def test_sample_weights_and_final_optimizer_settings(monkeypatch):
    seen = {}

    class Probe:
        def __init__(self, **options):
            seen.update(options)

        def fit(self, x, y, sample_weight):
            self.classes_, inverse = np.unique(y, return_inverse=True)
            self.n_iter_ = np.array([3])
            seen["class_mass"] = np.bincount(inverse, weights=sample_weight)
            return self

    monkeypatch.setattr(control, "LogisticRegression", Probe)
    classes = np.arange(16)
    labels = np.r_[classes, [0, 0, 2]]
    control._fit_model(np.ones((len(labels), 2)), labels, classes, 0.01)
    np.testing.assert_allclose(seen.pop("class_mass"), np.full(16, 8))
    assert seen == {"C": 0.01, "solver": "lbfgs", "tol": 1e-6, "max_iter": 20_000, "warm_start": True}


def test_unconverged_fit_remains_an_error(monkeypatch):
    class Unconverged:
        def __init__(self, **options):
            pass

        def fit(self, x, y, sample_weight):
            warnings.warn("Iteration limit reached", ConvergenceWarning)

    monkeypatch.setattr(control, "LogisticRegression", Unconverged)
    with pytest.raises(ConvergenceWarning, match="Iteration limit reached"):
        control._fit_model(np.ones((16, 2)), np.arange(16), np.arange(16), 0.01)


def test_real_linear_fit_produces_finite_held_out_scores():
    signals, coefficients, dc_scale, baselines = _data()
    result = control.linear_control(
        signals, coefficients, dc_scale, np.tile(np.arange(16), 3), None,
        np.arange(32), np.arange(16), np.arange(16, 32), np.arange(32, 48),
        "dct-white", baseline_means=baselines,
    )
    assert 0 <= result["hits"] <= 16
    assert result["selected_C"] in control.C_GRID
    assert np.isfinite(result["log_loss"]) and np.isfinite(result["selection_loss"])
    assert 0 < result["n_iter"] < 20_000


@pytest.mark.parametrize("field,rows", [("test_rows", np.arange(20, 36)), ("inner_validation_rows", np.arange(8, 24)), ("inner_train_rows", np.arange(16, 48))])
def test_overlapping_folds_fail_before_fitting(monkeypatch, field, rows):
    signals, coefficients, dc_scale, baselines = _data()
    settings = dict(fit_rows=np.arange(32), inner_train_rows=np.arange(16), inner_validation_rows=np.arange(16, 32), test_rows=np.arange(32, 48), representation="raw")
    settings[field] = rows
    monkeypatch.setattr(control, "_fit_model", lambda *a, **kw: pytest.fail("Unsafe fold reached training"))
    with pytest.raises(ValueError, match="disjoint"):
        control.linear_control(signals, coefficients, dc_scale, np.tile(np.arange(16), 3), None, **settings, baseline_means=baselines)
