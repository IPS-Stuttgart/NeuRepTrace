"""Regression tests for IDs that default CSV inference merges or treats as missing."""

import numpy as np
import pandas as pd
import pytest

from neureptrace import observation_ensemble, observation_schema, results, temporal_model
from neureptrace._csv import read_identifier_csv, read_metadata_csv
from neureptrace.evidence import _read_csv, analyze_evidence
from neureptrace.observations import ProbabilityObservationTable
from neureptrace.response_window_ensemble import run_response_window_ensemble


@pytest.fixture
def forecast_path(tmp_path):
    rows = []
    for subject in ("001", "1", "NA"):
        table = ProbabilityObservationTable.from_decoded_fold(
            probabilities=np.array([[0.7, 0.3], [0.2, 0.8]]),
            predictions=[0, 1], test_labels=[0, 1], class_names=["0002", "NA"],
            test_indices=[0, 1], original_indices=["07", "7"], subject=subject, fold="0003",
            decoder="logistic", backend="sklearn", emission_mode="calibrated",
            split_id="within", seed=1, time=0.1, model_hash="0001", preprocessing_hash="NA",
        )
        rows.append(table.frame)
    path = tmp_path / "predictions.csv"
    pd.concat(rows, ignore_index=True).to_csv(path, index=False)
    return path


def test_observation_readers_agree_on_ids_classes_and_scores(forecast_path):
    canonical = observation_schema.read_validated_probability_observations([forecast_path], profile="canonical")
    reference = _read_csv(forecast_path)
    for frame in (canonical, temporal_model.read_probability_observations([forecast_path]), results.read_probability_observations([forecast_path])):
        for column in ["subject", "sequence_id", "sample_index", "fold", "class_0", "class_1", "true_class", "model_hash", "preprocessing_hash"]:
            assert frame[column].tolist() == reference[column].tolist()
        assert pd.api.types.is_numeric_dtype(frame["prob_class_0"])
        assert pd.api.types.is_numeric_dtype(frame["time"])
    result = analyze_evidence(canonical, reference=reference)
    assert result.manifest["design"]["trials_per_subject"] == {"001": 2, "1": 2, "NA": 2}
    np.testing.assert_allclose(result.endpoints.mean_effect, 0, atol=1e-14)


def test_ensemble_cli_keeps_subjects_distinct(forecast_path, tmp_path):
    other = tmp_path / "other.csv"
    _read_csv(forecast_path).assign(decoder="linear_svm").to_csv(other, index=False)
    output = tmp_path / "ensemble.csv"
    assert observation_ensemble.main([str(forecast_path), str(other), "--no-baseline-debiasing", "--out", str(output)]) == 0
    ensemble = read_identifier_csv(output)
    assert ensemble.groupby("subject").size().to_dict() == {"001": 2, "1": 2, "NA": 2}
    assert set(ensemble.sample_index) == {"07", "7"}


def test_explicit_group_columns_and_numeric_metadata(tmp_path):
    path = tmp_path / "metadata.csv"
    path.write_text("person,run,site_id,amplitude\n001,1,NA,0.2\n1,2,,NA\n", encoding="utf-8")
    frame = read_metadata_csv(path, identifier_columns=("person",))
    assert frame.person.tolist() == ["001", "1"]
    assert frame.run.tolist() == [1, 2]
    assert frame.site_id[0] == "NA" and pd.isna(frame.site_id[1])
    assert frame.amplitude[0] == 0.2 and pd.isna(frame.amplitude[1])


@pytest.mark.parametrize("column", ["run", "session"])
def test_response_window_aligns_repeated_trial_ids_within_each_recording(tmp_path, column):
    path = tmp_path / "observations.csv"
    rows = [
        {
            "subject": "NA", "group": "other", column: recording, "sample_index": "001", "time": time,
            "true_label": int(probability < 0.5), "prob_class_0": probability, "prob_class_1": 1 - probability,
        }
        for recording, probability in (("001", 0.8), ("1", 0.2))
        for time in (0.1, 0.2)
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    observations, _ = run_response_window_ensemble([path], response_times=(0.1, 0.2), combine="probability_mean")
    assert observations["subject"].tolist() == ["NA", "NA"]
    assert observations["sample_index"].tolist() == ["001", "001"]
    assert observations.set_index(column)["prob_class_0"].to_dict() == pytest.approx({"001": 0.8, "1": 0.2})
