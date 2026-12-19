"""Real MAT loading, feature correspondence and private raw-cache integrity."""

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

import bushmeg_localiser_data as data


def _recording(tmp_path, task="main", seed=13):
    rng = np.random.default_rng(seed)
    times = np.arange(-300, 301, dtype=float) / 600
    signals = rng.normal(size=(8, 3, len(times))) * 1e-12
    labels = np.tile([2, 4, 7, 9], 2)
    trial_cells = np.empty((1, len(signals)), dtype=object)
    time_cells = np.empty_like(trial_cells)
    for row in range(len(signals)):
        trial_cells[0, row] = signals[row]
        time_cells[0, row] = times
    starts = np.tile(np.arange(4) * 900 + 1, 2)
    suffix = "Data" if task == "main" else "CueData"
    path = tmp_path / f"Part1{suffix}.mat"
    savemat(path, {"data": {
        "trial": trial_cells, "time": time_cells, "label": np.array(["M1", "M2", "M3"], dtype=object),
        "trialinfo": labels[:, None], "sampleinfo": np.column_stack((starts, starts + len(times) - 1)),
    }})
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    subject = data.features.extract_subject(path, 1, task, digest)
    return subject, signals, times


@pytest.mark.parametrize("task", ["main", "cue"])
def test_real_mat_windows_preserve_values_order_units_and_match_feature_support(tmp_path, task):
    subject, signals, times = _recording(tmp_path, task)
    response, sfreq, metadata = data.load_raw_subject(tmp_path, 1, task, subject, tmp_path / "private-cache")
    expected = signals[:, :, (times >= 0.038 - 1e-12) & (times <= 0.330 + 1e-12)].astype(np.float32)
    assert isinstance(response, np.memmap) and not response.flags.writeable
    assert response.shape == (8, 3, 176) and sfreq == pytest.approx(600)
    np.testing.assert_array_equal(response, expected)
    assert metadata["first_response_time_s"] == pytest.approx(23 / 600)
    assert metadata["last_response_time_s"] == pytest.approx(0.330)
    assert metadata["fitted_preprocessing"] is False
    assert metadata["identity"]["feature_mat_digest_verified"] is True
    assert Path(response.filename).stat().st_mode & 0o077 == 0
    assert Path(response.filename).with_name("manifest.json").stat().st_mode & 0o077 == 0


def test_one_subject_is_parsed_once_then_the_valid_cache_is_reused(monkeypatch, tmp_path):
    subject, _, _ = _recording(tmp_path)
    original = data.fieldtrip._loadmat
    opened = []

    def tracked(path):
        opened.append(Path(path).name)
        return original(path)

    monkeypatch.setattr(data.fieldtrip, "_loadmat", tracked)
    first, _, first_meta = data.load_raw_subject(tmp_path, 1, "main", subject, tmp_path / "raw")
    assert opened == ["Part1Data.mat"]
    monkeypatch.setattr(data.fieldtrip, "_loadmat", lambda *a, **k: pytest.fail("A valid raw cache reparsed the MAT file"))
    second, _, second_meta = data.load_raw_subject(tmp_path, 1, "main", subject, tmp_path / "raw")
    assert first.filename == second.filename and first_meta == second_meta


@pytest.mark.parametrize("change", ["labels", "channels", "times", "intervals", "trial_ids"])
def test_raw_feature_correspondence_is_checked_before_a_new_cache_is_committed(tmp_path, change):
    subject, _, _ = _recording(tmp_path)
    subject = replace(subject, sha256="transient")
    if change == "labels":
        subject = replace(subject, labels=np.roll(subject.labels, 1))
    elif change == "channels":
        subject = replace(subject, channels=subject.channels[::-1])
    elif change == "times":
        subject = replace(subject, times=subject.times + 1e-6)
    elif change == "intervals":
        subject = replace(subject, sampleinfo=subject.sampleinfo + 1)
    else:
        subject = replace(subject, trial_ids=subject.trial_ids[::-1])
    with pytest.raises(ValueError):
        data.load_raw_subject(tmp_path, 1, "main", subject, tmp_path / "raw")
    assert not list((tmp_path / "raw").glob("**/response.npy"))


def test_stale_features_and_tampered_raw_cache_are_rejected(tmp_path):
    subject, _, _ = _recording(tmp_path)
    response, _, _ = data.load_raw_subject(tmp_path, 1, "main", subject, tmp_path / "raw")
    writable = np.load(response.filename, mmap_mode="r+")
    writable[0, 0, 0] += 1
    writable.flush()
    del writable
    with pytest.raises(ValueError, match="checksum"):
        data.load_raw_subject(tmp_path, 1, "main", subject, tmp_path / "raw")
    replacement, _, _ = _recording(tmp_path, seed=29)
    with pytest.raises(ValueError, match="MAT digest"):
        data.load_raw_subject(tmp_path, 1, "main", subject, tmp_path / "raw")
    changed, _, _ = data.load_raw_subject(tmp_path, 1, "main", replacement, tmp_path / "raw")
    assert response.filename != changed.filename


def test_discovery_uses_complete_dataset_and_never_ignores_invalid_explicit_path(monkeypatch, tmp_path):
    incomplete, complete = tmp_path / "incomplete", tmp_path / "complete"
    incomplete.mkdir()
    complete.mkdir()
    (incomplete / "Part1Data.mat").touch()
    for pid in data.PARTICIPANTS:
        (complete / f"Part{pid}Data.mat").touch()
    monkeypatch.delenv("BUSH_MEG_DATA_DIR", raising=False)
    monkeypatch.setattr(data, "DATA_SEARCH_ROOTS", (tmp_path,))
    assert data.discover_data_dir() == complete
    assert data.discover_data_dir(complete) == complete
    with pytest.raises(FileNotFoundError):
        data.discover_data_dir(incomplete)
    monkeypatch.setenv("BUSH_MEG_DATA_DIR", str(incomplete))
    with pytest.raises(FileNotFoundError):
        data.discover_data_dir()
