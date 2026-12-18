"""Exercise custom CSV names through the same metadata paths as decoding."""

import mne
import numpy as np
import pandas as pd
import pytest

from neureptrace import mne_time_decode, mne_time_decode_foldlocal, time_transfer_decode
from neureptrace._csv import read_identifier_csv


@pytest.fixture
def epochs_path(tmp_path):
    path = tmp_path / "synthetic-epo.fif"
    data = np.random.default_rng(42).normal(size=(9, 2, 8))
    info = mne.create_info(["Cz", "Pz"], sfreq=100.0, ch_types="eeg")
    mne.EpochsArray(data, info, verbose="error").save(path, verbose="error")
    return path


@pytest.mark.parametrize("module", [mne_time_decode, mne_time_decode_foldlocal])
def test_decode_selects_exact_participant_and_retains_all_classes(module, tmp_path, epochs_path):
    path = tmp_path / "metadata.csv"
    pd.DataFrame({
        "person": np.repeat(["001", "1", "NA"], 3),
        "category": ["01", "1", "NA"] * 3,
    }).to_csv(path, index=False)
    observations = tmp_path / "predictions.csv"
    module.run_time_resolved_decode(
        epochs_path, "category", tmp_path / "metrics.csv",
        metadata_csv=path, group_column="person", n_splits=3,
        outer_test_groups=["001"], window_ms=40, step_ms=40,
        emission_mode="uncalibrated", observation_out_path=observations,
    )
    frame = read_identifier_csv(observations)
    assert set(frame["group"]) == {"001"}
    assert set(frame["true_class"]) == {"01", "1", "NA"}
    assert frame["fold"].nunique() == 1


def test_ambiguous_outer_group_alias_fails():
    groups = np.array(["001", "1"])
    splits = [(0, (np.array([0]), np.array([1]))), (1, (np.array([1]), np.array([0])))]
    with pytest.raises(ValueError, match="Ambiguous"):
        mne_time_decode._filter_splits_for_outer_test_groups(splits, groups, "sub-01")


def test_custom_anchor_and_label_preserved_even_if_name_is_numeric_in_observations(tmp_path, epochs_path):
    path = tmp_path / "metadata.csv"
    pd.DataFrame({"anchor": ["001", "1", "NA"] * 3, "true_label": ["000", "0", "NA"] * 3}).to_csv(path, index=False)
    _, metadata = mne_time_decode._load_epochs_and_metadata(
        epochs_path, path, label_column="true_label", alignment_anchor_column="anchor",
    )
    assert metadata["anchor"].tolist()[:3] == ["001", "1", "NA"]
    assert metadata["true_label"].tolist()[:3] == ["000", "0", "NA"]


def test_transfer_decodes_validation_subset_with_different_inferred_type(tmp_path, epochs_path):
    train = tmp_path / "train.csv"
    validation = tmp_path / "validation.csv"
    pd.DataFrame({"category": ["001", "1", "2"] * 3}).to_csv(train, index=False)
    pd.DataFrame({"category": [1, 2, 2] * 3}).to_csv(validation, index=False)
    inputs = time_transfer_decode._load_transfer_inputs(
        train_epochs_path=epochs_path, validation_epochs_path=epochs_path,
        train_metadata_csv=train, validation_metadata_csv=validation,
        label_column="category", picks="data", tmin=None, tmax=None,
    )
    _, _, _, _, _, labels, _, encoder = inputs
    assert list(encoder.classes_) == ["001", "1", "2"]
    assert list(encoder.inverse_transform(labels)) == ["1", "2", "2"] * 3
