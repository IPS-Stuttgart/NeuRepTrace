from __future__ import annotations

import os
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
import pytest
from scipy.io import loadmat, savemat


def _env_path(*names: str) -> Path | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return Path(value)
    return None


def _env_int(name: str) -> int | None:
    value = os.environ.get(name)
    return None if value in (None, "") else int(value)


def _env_bool(name: str, *, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _require_file(path: Path | None, *, env_names: str) -> Path:
    if path is None:
        pytest.skip(f"Set {env_names} to enable this PyMEGDec phase-out parity test.")
    if not path.is_file():
        pytest.skip(f"Parity input file does not exist: {path}")
    return path


def _fieldtrip_loader():
    module = pytest.importorskip(
        "neureptrace.fieldtrip_mat",
        reason="FieldTrip MAT parity tests require the NeuRepTrace FieldTrip loader from the PyMEGDec phase-out migration.",
    )
    for name in (
        "load_fieldtrip_raw_mat_epochs",
        "read_fieldtrip_raw_mat_epochs",
        "read_fieldtrip_raw_mat_as_epochs",
    ):
        loader = getattr(module, name, None)
        if loader is not None:
            return loader
    pytest.skip("neureptrace.fieldtrip_mat does not expose a supported FieldTrip MAT epochs loader.")


def _coerce_epochs_and_metadata(result: Any) -> tuple[mne.BaseEpochs, pd.DataFrame]:
    if isinstance(result, tuple) and len(result) == 2:
        epochs, metadata = result
    else:
        epochs = result
        metadata = getattr(epochs, "metadata", None)
    if metadata is None:
        raise AssertionError("FieldTrip MAT loader must provide metadata, either returned explicitly or attached to epochs.metadata.")
    if not isinstance(metadata, pd.DataFrame):
        metadata = pd.DataFrame(metadata)
    return epochs, metadata.reset_index(drop=True)


def _load_fieldtrip(path: Path, **kwargs: Any) -> tuple[mne.BaseEpochs, pd.DataFrame, list[warnings.WarningMessage]]:
    loader = _fieldtrip_loader()
    with warnings.catch_warnings(record=True) as warning_record:
        warnings.simplefilter("always")
        result = loader(path, **kwargs)
    epochs, metadata = _coerce_epochs_and_metadata(result)
    return epochs, metadata, list(warning_record)


def _condition_column(metadata: pd.DataFrame) -> str:
    for column in ("condition", "label", "trialinfo", "trialinfo_0"):
        if column in metadata.columns:
            return column
    raise AssertionError(f"No condition-like label column found in metadata columns: {list(metadata.columns)}")


def _data_array(epochs: mne.BaseEpochs) -> np.ndarray:
    try:
        return epochs.get_data(copy=False)
    except TypeError:
        return epochs.get_data()


def _assert_basic_epochs_invariants(path: Path, epochs: mne.BaseEpochs, metadata: pd.DataFrame) -> None:
    data = _data_array(epochs)
    assert data.ndim == 3
    assert data.shape[0] == len(epochs)
    assert data.shape[0] == len(metadata)
    assert data.shape[1] == len(epochs.ch_names)
    assert data.shape[2] == len(epochs.times)
    assert np.all(np.isfinite(data))
    assert np.all(np.diff(epochs.times) > 0)
    assert len(set(epochs.ch_names)) == len(epochs.ch_names)

    condition = metadata[_condition_column(metadata)]
    assert condition.notna().all()
    assert condition.nunique() >= 2

    # FieldTrip sample counters can restart between runs. Check each original
    # interval and trial in file order, including both sides of any reset.
    raw = loadmat(path, variable_names=["data"], struct_as_record=False)["data"].item()
    bounds = metadata[["sample_start", "sample_stop"]].to_numpy()
    assert np.all(bounds[:, 1] >= bounds[:, 0])
    np.testing.assert_array_equal(bounds, raw.sampleinfo)
    np.testing.assert_array_equal(metadata["trial"], np.arange(len(epochs)))
    np.testing.assert_array_equal(condition, raw.trialinfo.ravel() - 1)
    np.testing.assert_allclose(epochs.times, raw.time.flat[0].ravel(), rtol=0, atol=1e-10)
    for trial, original in zip(data, raw.trial.flat, strict=True):
        np.testing.assert_array_equal(trial, original)


def _assert_expected_shape(epochs: mne.BaseEpochs) -> None:
    expected_trials = _env_int("NEUREPTRACE_PARITY_EXPECT_N_TRIALS")
    expected_channels = _env_int("NEUREPTRACE_PARITY_EXPECT_N_CHANNELS")
    expected_times = _env_int("NEUREPTRACE_PARITY_EXPECT_N_TIMES")
    data = _data_array(epochs)
    if expected_trials is not None:
        assert data.shape[0] == expected_trials
    if expected_channels is not None:
        assert data.shape[1] == expected_channels
    if expected_times is not None:
        assert data.shape[2] == expected_times


def _assert_expected_class_balance(metadata: pd.DataFrame) -> None:
    expected_classes = _env_int("NEUREPTRACE_PARITY_EXPECT_N_CLASSES")
    expected_trials_per_class = _env_int("NEUREPTRACE_PARITY_EXPECT_TRIALS_PER_CLASS")
    condition = metadata[_condition_column(metadata)]
    counts = condition.value_counts(dropna=False)
    if expected_classes is not None:
        assert len(counts) == expected_classes
    if expected_trials_per_class is not None:
        assert set(counts.astype(int).tolist()) == {expected_trials_per_class}


def _assert_expected_trim_warnings(warning_record: list[warnings.WarningMessage]) -> None:
    if not _env_bool("NEUREPTRACE_PARITY_EXPECT_TRIM_WARNING"):
        return
    warning_text = "\n".join(str(item.message) for item in warning_record)
    assert "Trimming FieldTrip" in warning_text
    assert "label" in warning_text


def _metadata_values(metadata: pd.DataFrame) -> Mapping[str, np.ndarray]:
    condition_column = _condition_column(metadata)
    values: dict[str, np.ndarray] = {"condition": metadata[condition_column].to_numpy()}
    for column in ("sample_start", "sample_stop", "trial", "trial_index"):
        if column in metadata.columns:
            values[column] = metadata[column].to_numpy()
    return values


def test_fieldtrip_preserves_trials_across_sample_clock_resets(tmp_path: Path) -> None:
    path = tmp_path / "clock-resets.mat"
    trials = np.empty((1, 4), dtype=object)
    times = np.empty_like(trials)
    for index in range(4):
        trials[0, index] = np.full((2, 5), float(index))
        times[0, index] = np.arange(5) / 100
    raw = {
        "trial": trials,
        "time": times,
        "label": np.array(["MEG001", "MEG002"], dtype=object),
        "sampleinfo": np.array([[10, 14], [20, 24], [2, 6], [12, 16]]),
        "trialinfo": np.array([[1, 2, 1, 2]]),
    }
    savemat(path, {"data": raw})
    epochs, metadata, _ = _load_fieldtrip(path)
    _assert_basic_epochs_invariants(path, epochs, metadata)
    with pytest.raises(AssertionError):
        _assert_basic_epochs_invariants(path, epochs, metadata.sort_values("sample_start"))


@pytest.fixture(scope="module")
def main_recording():
    mat_path = _require_file(
        _env_path("NEUREPTRACE_PARITY_MAIN_MAT", "PYMEGDEC_PARITY_MAIN_MAT"),
        env_names="NEUREPTRACE_PARITY_MAIN_MAT or PYMEGDEC_PARITY_MAIN_MAT",
    )

    epochs, metadata, warning_record = _load_fieldtrip(mat_path)
    _assert_basic_epochs_invariants(mat_path, epochs, metadata)
    return epochs, metadata, warning_record


@pytest.mark.parity
def test_fieldtrip_mat_loader_preserves_bush_trial_geometry_and_labels(main_recording) -> None:
    """Check trial order, bounds, signals and class labels against the original MAT file."""
    epochs, metadata, warning_record = main_recording
    _assert_expected_shape(epochs)
    _assert_expected_class_balance(metadata)
    _assert_expected_trim_warnings(warning_record)


@pytest.mark.parity
def test_fieldtrip_main_and_cue_files_are_transfer_compatible(main_recording) -> None:
    """Check that migrated main/cue inputs can feed a NeuRepTrace transfer workflow."""

    cue_path = _require_file(
        _env_path("NEUREPTRACE_PARITY_CUE_MAT", "PYMEGDEC_PARITY_CUE_MAT"),
        env_names="NEUREPTRACE_PARITY_CUE_MAT or PYMEGDEC_PARITY_CUE_MAT",
    )

    main_epochs, main_metadata, _ = main_recording
    cue_epochs, cue_metadata, _ = _load_fieldtrip(cue_path)

    _assert_basic_epochs_invariants(cue_path, cue_epochs, cue_metadata)

    assert main_epochs.ch_names == cue_epochs.ch_names
    # Cue recordings can extend beyond the main epochs. Require the entire
    # main time grid to be present at the same sampling rate, without resampling.
    assert cue_epochs.info["sfreq"] == pytest.approx(main_epochs.info["sfreq"])
    first, last = cue_epochs.time_as_index(main_epochs.times[[0, -1]], use_rounding=True)
    assert 0 <= first < last < len(cue_epochs.times)
    cue_window = slice(first, last + 1)
    np.testing.assert_allclose(main_epochs.times, cue_epochs.times[cue_window], rtol=0, atol=1e-10)
    assert _data_array(main_epochs).shape[1:] == _data_array(cue_epochs)[:, :, cue_window].shape[1:]
    assert set(main_metadata[_condition_column(main_metadata)]) == set(cue_metadata[_condition_column(cue_metadata)])


@pytest.mark.parity
def test_fieldtrip_mat_loader_matches_reference_mne_epochs_artifact(main_recording) -> None:
    """Compare migrated FieldTrip loading against a pre-staged reference FIF artifact.

    Create the reference once with the legacy PyMEGDec/MNE staging path, then run
    this test with ``NEUREPTRACE_PARITY_REFERENCE_EPOCHS=/path/to/reference-epo.fif``.
    """

    reference_path = _require_file(
        _env_path("NEUREPTRACE_PARITY_REFERENCE_EPOCHS", "PYMEGDEC_PARITY_REFERENCE_EPOCHS"),
        env_names="NEUREPTRACE_PARITY_REFERENCE_EPOCHS or PYMEGDEC_PARITY_REFERENCE_EPOCHS",
    )

    migrated_epochs, migrated_metadata, _ = main_recording
    reference_epochs = mne.read_epochs(reference_path, preload=True, verbose="error")
    reference_metadata = reference_epochs.metadata
    if reference_metadata is None:
        pytest.skip("Reference MNE epochs artifact has no metadata to compare.")
    reference_metadata = reference_metadata.reset_index(drop=True)

    migrated_data = _data_array(migrated_epochs)
    reference_data = _data_array(reference_epochs)
    assert migrated_data.shape == reference_data.shape
    assert migrated_epochs.ch_names == reference_epochs.ch_names
    assert np.allclose(migrated_epochs.times, reference_epochs.times)
    assert np.allclose(migrated_data, reference_data, rtol=1e-7, atol=1e-10)

    migrated_values = _metadata_values(migrated_metadata)
    reference_values = _metadata_values(reference_metadata)
    assert migrated_values.keys() <= reference_values.keys() or reference_values.keys() <= migrated_values.keys()
    for key in sorted(set(migrated_values) & set(reference_values)):
        assert np.array_equal(migrated_values[key], reference_values[key]), key
