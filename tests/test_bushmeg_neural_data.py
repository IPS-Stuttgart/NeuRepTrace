"""Real-loader contracts and information matching on synthetic FieldTrip MATs."""

import hashlib
from dataclasses import replace

import numpy as np
import pytest
from scipy.io import savemat

from neureptrace import bushmeg_neural_data as data
from neureptrace.bushmeg_protocol_features import BASELINE, CENTERS, WIDTH, extract_subject, fit_whitener
from neureptrace.bushmeg_source_loso import WindowSpec, _sample_indices_for_window


def _write_mat(path, epochs, times, *, sampleinfo=True, channels=None, labels=None, time_vectors=None):
    n_trials, n_channels, n_times = epochs.shape
    trials = np.empty(n_trials, dtype=object)
    clocks = np.empty(n_trials, dtype=object)
    for row in range(n_trials):
        trials[row] = epochs[row]
        clocks[row] = times if time_vectors is None else time_vectors[row]
    struct = {
        "trial": trials,
        "time": clocks,
        "label": np.asarray(channels if channels is not None else [f"MEG{i}" for i in range(n_channels)], dtype=object),
        "trialinfo": np.column_stack((np.tile([1, 2], n_trials // 2) if labels is None else labels, np.ones(n_trials))),
    }
    if sampleinfo is not None:
        starts = np.tile(np.arange(n_trials // 2) * 1000 + 10, 2)
        struct["sampleinfo"] = np.column_stack((starts, starts + n_times - 1)) if sampleinfo is True else sampleinfo
    savemat(path, {"data": struct}, do_compression=True)


@pytest.fixture
def recording(tmp_path):
    times = np.arange(-60, 161, dtype=np.float64) / 100
    epochs = np.random.default_rng(42).normal(size=(8, 3, len(times))) * 1e-13
    path = tmp_path / "Part7Data.mat"
    _write_mat(path, epochs, times)
    return tmp_path, path, epochs, times


def test_preparation_preserves_rows_clock_segments_and_exact_evoked_samples(recording):
    root, raw, epochs, times = recording
    cache = root / "cache"
    subject = data.prepare_subject(root, cache, 7, "evoked")
    expected = np.unique(np.concatenate([_sample_indices_for_window(times, WindowSpec(c, WIDTH)) for c in CENTERS]))
    baseline = (times >= BASELINE[0] - 1e-12) & (times <= BASELINE[1] + 1e-12)
    assert isinstance(subject.data, np.memmap) and not subject.data.flags.writeable
    assert subject.data.dtype == np.float32 and subject.baseline.dtype == np.float64
    np.testing.assert_array_equal(subject.data, epochs[:, :, expected].astype(np.float32))
    np.testing.assert_array_equal(subject.times, times[expected])
    np.testing.assert_array_equal(subject.baseline, epochs[:, :, baseline].mean(axis=-1))
    np.testing.assert_array_equal(subject.trial_ids, [f"7:main:{i}" for i in range(8)])
    np.testing.assert_array_equal(subject.labels, [1, 2] * 4)
    np.testing.assert_array_equal(subject.groups, [0] * 4 + [1] * 4)
    np.testing.assert_array_equal(subject.channels, ["MEG0", "MEG1", "MEG2"])
    assert subject.sha256 == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert subject.metadata["source_shape"] == list(epochs.shape)
    assert subject.metadata["shape"] == [8, 3, len(expected)]
    assert subject.metadata["selected_indices"] == expected.tolist()
    assert subject.metadata["class_counts"] == {"1": 4, "2": 4}
    assert subject.metadata["segment_counts"] == {"0": 4, "1": 4}
    assert subject.metadata["group_kind"] == "sample_clock_reset_segment"
    manifest = cache / "Part7-main-evoked-v1" / "manifest.json"
    before = manifest.read_bytes(), manifest.stat().st_mtime_ns
    repeated = data.prepare_subject(root, cache, 7, "evoked")
    assert repeated.metadata == subject.metadata
    assert (manifest.read_bytes(), manifest.stat().st_mtime_ns) == before


def test_spectral_half_open_crop_uses_two_measured_seconds(recording):
    root, _, epochs, times = recording
    subject = data.prepare_subject(root, root / "cache", 7, "spectral")
    rows = (times >= -0.5) & (times < 1.5)
    np.testing.assert_array_equal(subject.data, epochs[:, :, rows].astype(np.float32))
    assert subject.data.shape == (8, 3, 200)
    assert subject.data.shape[-1] / subject.sfreq == pytest.approx(2)
    assert subject.times[0] == -0.5 and subject.times[-1] == 1.49
    assert 1.5 not in subject.times


@pytest.mark.parametrize("stop", [0.35, 1.48])
def test_short_spectral_inputs_fail_without_padding(recording, stop):
    root, raw, epochs, times = recording
    keep = times <= stop
    _write_mat(raw, epochs[:, :, keep], times[keep])
    with pytest.raises(ValueError, match="complete interval|two seconds"):
        data.prepare_subject(root, root / "cache", 7, "spectral")
    assert not (root / "cache" / "Part7-main-spectral-v1" / "manifest.json").exists()


def test_stale_source_and_corrupt_array_rebuild_from_mat(recording):
    root, raw, epochs, times = recording
    cache = root / "cache"
    first = data.prepare_subject(root, cache, 7, "evoked")
    file = cache / "Part7-main-evoked-v1" / first.metadata["generation"] / "data.npy"
    corrupt = np.load(file, mmap_mode="r+")
    corrupt[0, 0, 0] = 100
    corrupt.flush()
    del corrupt
    with pytest.raises(ValueError, match="array digest"):
        data.load_prepared(cache, 7, "evoked")
    repaired = data.prepare_subject(root, cache, 7, "evoked")
    assert repaired.metadata["generation"] != first.metadata["generation"]
    assert repaired.data[0, 0, 0] != 100
    _write_mat(raw, epochs * 2, times)
    updated = data.prepare_subject(root, cache, 7, "evoked")
    assert updated.sha256 != repaired.sha256
    assert updated.temporal_sha256 == repaired.temporal_sha256
    np.testing.assert_array_equal(updated.data, repaired.data * 2)
    # Loading a prepared cache does not require the private source file.
    raw.unlink()
    assert data.load_prepared(cache, 7, "evoked").sha256 == updated.sha256


@pytest.mark.parametrize("missing", [True, False])
def test_no_stratified_fallback_when_recording_segments_are_unavailable(recording, missing):
    root, raw, epochs, times = recording
    starts = np.arange(len(epochs)) * 1000
    intervals = None if missing else np.column_stack((starts, starts + epochs.shape[-1] - 1))
    _write_mat(raw, epochs, times, sampleinfo=intervals)
    with pytest.raises(ValueError, match="reset segments.*fallback is disabled"):
        data.prepare_subject(root, root / "cache", 7, "evoked")


def test_dct_features_match_the_established_cache(recording):
    root, raw, _, _ = recording
    subject = data.prepare_subject(root, root / "cache", 7, "evoked")
    reference = extract_subject(raw, 7, "main", subject.sha256)
    actual = data.dct_features(subject.data, subject.times)
    assert actual.shape == (8, 5 * 4 * 3)
    np.testing.assert_allclose(actual, reference.dct.reshape(8, -1), rtol=3e-6, atol=1e-20)
    whitened = data.whiten_epochs(subject.data, reference.fit_whitener([0, 1, 2, 3]))
    np.testing.assert_allclose(data.dct_features(whitened, subject.times), reference.transform(reference.fit_whitener([0, 1, 2, 3])), rtol=3e-6, atol=1e-14)


def test_fitted_whitener_uses_only_permitted_rows_and_each_prediction_trial(recording):
    root, _, _, _ = recording
    subject = data.prepare_subject(root, root / "cache", 7, "evoked")
    train, test = np.arange(4), np.arange(4, 8)
    whitener = fit_whitener(subject.baseline[train])
    original = data.whiten_epochs(subject.data[test], whitener)
    altered_baseline = subject.baseline.copy()
    altered_baseline[test] += 1e5
    after = fit_whitener(altered_baseline[train])
    np.testing.assert_array_equal(whitener.mean, after.mean)
    np.testing.assert_array_equal(whitener.matrix, after.matrix)
    altered_test = subject.data[test].copy()
    altered_test[1:] *= 100
    np.testing.assert_array_equal(original[0], data.whiten_epochs(altered_test, whitener)[0])
    expected = whitener.matrix @ (subject.data[test].astype(np.float64) - whitener.mean[:, None])
    np.testing.assert_array_equal(original, expected.astype(np.float32))


def test_common_grid_checks_order_and_baseline_even_when_shapes_match(recording):
    root, _, epochs, times = recording
    _write_mat(root / "Part8Data.mat", epochs * 4, times)
    first = data.prepare_subject(root, root / "cache", 7, "evoked")
    second = data.prepare_subject(root, root / "cache", 8, "evoked")
    assert first.temporal_sha256 == second.temporal_sha256
    data.validate_common_grid([first, second])
    for altered in [replace(second, channels=second.channels[::-1]), replace(second, times=second.times + 1e-12), replace(second, temporal_sha256="different-baseline")]:
        with pytest.raises(ValueError, match="sensor order, time grid or baseline"):
            data.validate_common_grid([first, altered])


@pytest.mark.parametrize("problem", ["nonfinite", "labels", "channels", "time", "baseline"])
def test_malformed_recordings_fail_before_cache_publication(recording, problem):
    root, raw, epochs, times = recording
    options = {}
    if problem == "nonfinite":
        epochs[0, 0, 0] = np.nan
    elif problem == "labels":
        options["labels"] = np.arange(len(epochs)) + 0.5
    elif problem == "channels":
        options["channels"] = ["duplicate"] * 3
    elif problem == "time":
        options["time_vectors"] = [times.copy() for _ in epochs]
        options["time_vectors"][1] += 1e-11
    else:
        keep = times > -0.35
        epochs, times = epochs[:, :, keep], times[keep]
    _write_mat(raw, epochs, times, **options)
    with pytest.raises(ValueError):
        data.prepare_subject(root, root / "cache", 7, "evoked")
    assert not (root / "cache" / "Part7-main-evoked-v1" / "manifest.json").exists()


def test_spectral_features_recover_known_bands_without_cross_trial_statistics():
    times = np.arange(200) / 100
    signals = np.stack([np.sin(2 * np.pi * 10 * times), np.sin(2 * np.pi * 30 * times)]) * 1e-13
    epochs = np.stack([signals, signals * 3])
    result = data.bandpower_features(epochs, 100).reshape(2, 9, 2)
    np.testing.assert_array_equal(result[0].argmax(axis=0), [1, 6])
    np.testing.assert_allclose(result[1, [1, 6], [0, 1]] - result[0, [1, 6], [0, 1]], 2 * np.log(3), atol=5e-6)
    epochs[1] *= 100
    np.testing.assert_array_equal(result[0].ravel(), data.bandpower_features(epochs, 100)[0])
    assert np.isfinite(data.bandpower_features(np.zeros((2, 2, 200)), 100)).all()
    with pytest.raises(ValueError, match="two seconds"):
        data.bandpower_features(epochs[:, :, :100], 100)
    with pytest.raises(ValueError, match="84 Hz"):
        data.bandpower_features(epochs, 80)


def test_spectral_band_edges_are_stable_under_inferred_rate_roundoff():
    times = np.arange(200) / 100
    signals = np.stack([np.sin(2 * np.pi * 8 * times), np.sin(2 * np.pi * 36 * times)])[None]
    exact = data.bandpower_features(signals, 100)
    rounded = data.bandpower_features(signals, 100 * (1 - 2e-15))
    np.testing.assert_array_equal(exact.reshape(1, 9, 2).argmax(axis=1), [[1, 8]])
    np.testing.assert_array_equal(rounded.reshape(1, 9, 2).argmax(axis=1), [[1, 8]])
    # Compare power: logs amplify harmless FFT roundoff in empty bands.
    np.testing.assert_allclose(np.exp(rounded), np.exp(exact), rtol=1e-6, atol=1e-20)
