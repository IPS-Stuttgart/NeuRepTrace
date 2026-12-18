"""Regression tests for the forecast boundary shared by all decoder workflows."""

import numpy as np
import pytest

from neureptrace import bushmeg_source_loso, continuous_stimulus_scan, loso_time_decode, mne_time_decode
from neureptrace.decoding import few_shot, parse_c_grid, predict_emission_probabilities


class FixedOutputs:
    classes_ = np.arange(2)

    def __init__(self, rows):
        self.rows = rows

    def predict_proba(self, features):
        return self.rows

    def predict(self, features):
        pytest.fail("A failed probability estimate cannot be repaired using a hard prediction.")


@pytest.mark.parametrize("module", [few_shot, loso_time_decode, mne_time_decode, bushmeg_source_loso, continuous_stimulus_scan])
def test_decoder_imports_use_the_same_strict_forecast_boundary(module):
    assert module.predict_emission_probabilities is predict_emission_probabilities
    estimator = FixedOutputs([[0.3, 0.7], [np.nan, 0.3]])
    with pytest.raises(ValueError, match="finite"):
        module.predict_emission_probabilities(estimator, np.zeros((2, 1)))


@pytest.mark.parametrize("invalid", [
    [0, 0], [1, 1], [np.nan, np.nan], [np.inf, 0], [-0.01, 1.01],
    [-1, 2], [0.55, 0.35], [True, False], [1j, 1-1j], [0.3, 0.3, 0.4],
])
def test_invalid_probabilities_raise_instead_of_imputing_confidence(invalid):
    with pytest.raises(ValueError, match="predict_proba"):
        predict_emission_probabilities(FixedOutputs([invalid]), np.zeros((1, 1)))


def test_probability_shape_and_roundoff():
    features = np.zeros((2, 1))
    for invalid in ([[0.3, 0.7]], [0.3, 0.7], [[], []]):
        with pytest.raises(ValueError, match="predict_proba"):
            predict_emission_probabilities(FixedOutputs(invalid), features)
    rows = np.array([[-1e-10, 1 + 1e-10], [0.1, 0.9 + 1e-8]])
    actual = predict_emission_probabilities(FixedOutputs(rows), features)
    np.testing.assert_allclose(actual, [[0, 1], [0.1, 0.9]])
    np.testing.assert_allclose(actual.sum(axis=1), 1)
    assert rows[0, 0] < 0


def test_decision_scores_are_checked_before_clipping():
    class Scores:
        classes_ = np.array([0, 1])

        def decision_function(self, features):
            return features

    with pytest.raises(ValueError, match="finite"):
        predict_emission_probabilities(Scores(), np.array([np.inf]))
    actual = predict_emission_probabilities(Scores(), np.array([[np.log(3)]]))
    np.testing.assert_allclose(actual, [[0.25, 0.75]])


def test_parse_c_grid_rejects_nonfinite_values():
    with pytest.raises(ValueError, match="positive finite"):
        parse_c_grid("0.1,nan,1.0")

    with pytest.raises(ValueError, match="positive finite"):
        parse_c_grid([0.1, np.inf])
