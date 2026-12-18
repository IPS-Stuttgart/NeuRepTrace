import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from neureptrace._decoding_adaptive_calibration import AdaptiveCalibratedClassifierCV


class SampleWeightRequiredClassifier(ClassifierMixin, BaseEstimator):
    """Tiny test estimator that proves sample weights reached the final step."""

    def fit(self, features, labels, sample_weight=None):
        if sample_weight is None:
            raise ValueError("sample_weight required")
        features = np.asarray(features, dtype=float)
        self.classes_ = np.unique(labels)
        self.sample_weight_ = np.asarray(sample_weight, dtype=float)
        self.n_features_in_ = features.shape[1]
        return self

    def predict(self, features):
        features = np.asarray(features, dtype=float)
        return np.repeat(self.classes_[0], features.shape[0])

    def predict_proba(self, features):
        predictions = self.predict(features)
        probabilities = np.zeros((predictions.shape[0], self.classes_.shape[0]), dtype=float)
        probabilities[:, 0] = 1.0
        return probabilities


def _tiny_fallback_data():
    return (
        np.array([[0.0, 0.0], [1.0, 0.5], [2.0, 1.0]], dtype=float),
        np.array([0, 0, 1]),
        np.array([1.0, 2.0, 3.0], dtype=float),
    )


def _composite_label_data():
    features = np.array(
        [
            [-2.0, -1.0],
            [-1.5, -0.8],
            [-1.0, -1.2],
            [-0.8, -0.7],
            [0.8, 0.7],
            [1.0, 1.2],
            [1.5, 0.8],
            [2.0, 1.0],
        ],
        dtype=float,
    )
    labels = np.asarray(
        [
            ["face", "left"],
            ["face", "left"],
            ["face", "left"],
            ["face", "left"],
            ["house", "right"],
            ["house", "right"],
            ["house", "right"],
            ["house", "right"],
        ],
        dtype=object,
    )
    return features, labels


def test_adaptive_calibration_routes_sample_weight_through_pipeline_fallback() -> None:
    features, labels, sample_weight = _tiny_fallback_data()
    estimator = make_pipeline(StandardScaler(), SampleWeightRequiredClassifier())
    model = AdaptiveCalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=3)

    model.fit(features, labels, sample_weight=sample_weight)

    assert model.used_uncalibrated_fallback_ is True
    assert model.calibration_cv_ == 0
    final_estimator = model.model_.named_steps["sampleweightrequiredclassifier"]
    assert np.array_equal(final_estimator.sample_weight_, sample_weight)
    assert model.predict_proba(features[:2]).shape == (2, 2)


def test_adaptive_calibration_preserves_composite_labels() -> None:
    features, labels = _composite_label_data()
    estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model = AdaptiveCalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=2)

    model.fit(features, labels)

    assert model.used_uncalibrated_fallback_ is False
    assert model.classes_.shape == (2,)
    assert model.classes_.tolist() == [("face", "left"), ("house", "right")]
    probabilities = model.predict_proba(features)
    assert probabilities.shape == (features.shape[0], 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    predictions = model.predict(features)
    assert predictions.shape == (features.shape[0],)
    assert all(isinstance(label, tuple) for label in predictions.tolist())


def test_adaptive_calibration_restores_composite_labels_after_fallback() -> None:
    features, labels = _composite_label_data()
    model = AdaptiveCalibratedClassifierCV(
        estimator=make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        method="sigmoid",
        cv=3,
    )

    model.fit(features[[0, 1, 4]], labels[[0, 1, 4]])

    assert model.used_uncalibrated_fallback_ is True
    assert model.predict(features[[0, 4]]).tolist() == [("face", "left"), ("house", "right")]


def test_adaptive_calibration_rejects_malformed_sample_weight() -> None:
    features, labels, _sample_weight = _tiny_fallback_data()
    estimator = make_pipeline(StandardScaler(), SampleWeightRequiredClassifier())
    model = AdaptiveCalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=3)

    with pytest.raises(ValueError, match="one weight per label"):
        model.fit(features, labels, sample_weight=[1.0, 2.0])


@pytest.mark.parametrize(
    "bad_sample_weight",
    ([True, False, True], np.array([True, False, True]), [1.0, np.bool_(False), 3.0]),
)
def test_adaptive_calibration_rejects_boolean_sample_weight(bad_sample_weight) -> None:
    features, labels, _sample_weight = _tiny_fallback_data()
    estimator = make_pipeline(StandardScaler(), SampleWeightRequiredClassifier())
    model = AdaptiveCalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=3)

    with pytest.raises(ValueError, match="not booleans"):
        model.fit(features, labels, sample_weight=bad_sample_weight)


@pytest.mark.parametrize("bad_cv", [True, False, 1, 2.5, np.nan, np.inf, "3.5", object()])
def test_adaptive_calibration_rejects_invalid_cv_values(bad_cv) -> None:
    features, labels, _sample_weight = _tiny_fallback_data()
    estimator = make_pipeline(StandardScaler(), SampleWeightRequiredClassifier())
    model = AdaptiveCalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=bad_cv)

    with pytest.raises(ValueError, match="Calibration cv must be an integer at least 2"):
        model.fit(features, labels)


def test_adaptive_calibration_rejects_bad_probability_shape_instead_of_using_predictions():
    class Malformed(SampleWeightRequiredClassifier):
        def predict_proba(self, features):
            return np.zeros(len(features))

    features, labels, weights = _tiny_fallback_data()
    model = AdaptiveCalibratedClassifierCV(Malformed()).fit(features, labels, sample_weight=weights)

    with pytest.raises(ValueError, match="two-dimensional"):
        model.predict_proba(features)
