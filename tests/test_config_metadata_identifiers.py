"""Configuration readers must retain custom IDs before CSV type inference."""

import json

import mne
import numpy as np
import pandas as pd
import pytest

from neureptrace import config_workflow, dataset_config, neural_decode
from neureptrace.observations import ProbabilityObservationTable


@pytest.fixture
def metadata_config(tmp_path, monkeypatch):
    (tmp_path / "epochs.fif").touch()
    (tmp_path / "metadata.csv").write_text(
        "person,condition,recording,stimulus,amplitude\n"
        "001,NA,04,007,0.2\n"
        "1,002,4,7,NA\n"
        "NA,2,NA,NA,0.6\n",
        encoding="utf-8",
    )
    epochs = mne.EpochsArray(np.zeros((3, 1, 4)), mne.create_info(["Cz"], sfreq=100.0, ch_types="eeg"), verbose="error")
    monkeypatch.setattr(mne, "read_epochs", lambda *args, **kwargs: epochs)
    return {
        "dataset": {"type": "mne_epochs", "epochs": "epochs.fif", "metadata_csv": "metadata.csv"},
        "decoding": {"label_column": "condition", "group_column": "person"},
        "neural": {"run_column": "recording", "trial_id_column": "stimulus"},
    }


def _check_identifiers(frame):
    assert frame["person"].tolist() == ["001", "1", "NA"]
    assert frame["condition"].tolist() == ["NA", "002", "2"]
    assert frame["recording"].tolist() == ["04", "4", "NA"]
    assert frame["stimulus"].tolist() == ["007", "7", "NA"]
    assert frame["amplitude"].iloc[0] == 0.2
    assert pd.isna(frame["amplitude"].iloc[1])


def test_dataset_config_reads_custom_ids(metadata_config, tmp_path):
    dataset = dataset_config.load_epoch_dataset_from_config(metadata_config, base_dir=tmp_path)
    _check_identifiers(dataset.metadata)


def test_multiple_metadata_files_keep_consistent_id_types(metadata_config, tmp_path):
    (tmp_path / "numeric.csv").write_text("person,condition\n1,2\n2,3\n3,4\n", encoding="utf-8")
    metadata_config["dataset"] = {
        "type": "mne_epochs",
        "epochs_files": [
            {"path": "epochs.fif", "metadata_csv": filename} for filename in ("metadata.csv", "numeric.csv")
        ],
    }
    dataset = dataset_config.load_epoch_dataset_from_config(metadata_config, base_dir=tmp_path)
    assert dataset.metadata["person"].tolist() == ["001", "1", "NA", "1", "2", "3"]
    assert dataset.metadata["condition"].tolist() == ["NA", "002", "2", "2", "3", "4"]


def test_legacy_config_validation_preserves_declared_ids(metadata_config, tmp_path, monkeypatch):
    metadata_config["outputs"] = {"metrics_csv": "metrics.csv"}
    path = tmp_path / "workflow.json"
    path.write_text(json.dumps(metadata_config), encoding="utf-8")
    read_csv = config_workflow.read_metadata_csv
    frames = []

    def capture(*args, **kwargs):
        frames.append(read_csv(*args, **kwargs))
        return frames[-1]

    monkeypatch.setattr(config_workflow, "read_metadata_csv", capture)
    assert config_workflow.validate_dataset_config(path) == []
    assert frames[0]["person"].tolist() == ["001", "1", "NA"]
    assert frames[0]["condition"].tolist() == ["NA", "002", "2"]


def test_neural_cli_uses_overrides_when_loading_metadata(metadata_config, tmp_path, monkeypatch):
    for section in ("decoding", "neural"):
        metadata_config[section] = dict.fromkeys(metadata_config[section], "overridden")
    path = tmp_path / "study.json"
    path.write_text(json.dumps(metadata_config), encoding="utf-8")

    def capture(dataset, **kwargs):
        _check_identifiers(dataset.metadata)
        assert kwargs["label_column"] == "condition"
        assert kwargs["group_column"] == "person"
        assert kwargs["run_column"] == "recording"
        assert kwargs["trial_id_column"] == "stimulus"
        return pd.DataFrame(), ProbabilityObservationTable.empty()

    monkeypatch.setattr(neural_decode, "evaluate_neural_decoders", capture)
    assert neural_decode.main([
        str(path), "--output-dir", str(tmp_path / "results"),
        "--label-column", "condition", "--group-column", "person",
        "--run-column", "recording", "--trial-id-column", "stimulus",
    ]) == 0
