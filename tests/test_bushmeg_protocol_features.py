import hashlib

import numpy as np
import pytest
from scipy.io import savemat

from neureptrace import bushmeg_protocol_features as features
from neureptrace import mne_time_decode as base
from neureptrace.bushmeg_source_loso import WindowSpec, _window_evoked_dct_features
from neureptrace.decoding import source_alignment


def _write_mat(path, data, times):
    n_trials = len(data)
    trial_cells = np.empty(n_trials, dtype=object)
    time_cells = np.empty(n_trials, dtype=object)
    for i, trial in enumerate(data):
        trial_cells[i], time_cells[i] = trial, times
    starts = np.tile([5, 65, 125, 185], 2)
    savemat(
        path,
        {
            "data": {
                "trial": trial_cells,
                "time": time_cells,
                "label": np.array(["MEG1", "MEG2", "MEG3"], dtype=object),
                "trialinfo": np.tile([1, 2], 4),
                "sampleinfo": np.column_stack((starts, starts + 90)),
            }
        },
        do_compression=True,
    )


def test_cache_preserves_trial_identity_and_window_features(tmp_path):
    rng = np.random.default_rng(42)
    times = np.arange(-50, 51) / 100
    data = rng.normal(size=(8, 3, len(times)))
    raw = tmp_path / "Part7Data.mat"
    _write_mat(raw, data, times)
    cached = features.cache_subject(tmp_path, tmp_path, 7)
    subject = features.load_subject(tmp_path, 7)
    assert subject.sha256 == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert subject.group_kind == "sample_clock_reset_segment"
    np.testing.assert_array_equal(subject.groups, [0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(subject.labels, [1, 2] * 4)
    np.testing.assert_array_equal(subject.trial_ids, [f"7:main:{i}" for i in range(8)])
    np.testing.assert_array_equal(subject.channels, ["MEG1", "MEG2", "MEG3"])
    calibration, evaluation = [0, 1, 2, 3], [4, 5, 6, 7]
    means = data[calibration][:, :, base._baseline_time_mask(times, features.BASELINE)].mean(axis=2)
    whitening = base._baseline_channel_whitening_matrix(data[calibration], times, features.BASELINE)
    direct = whitening @ (data[evaluation] - means.mean(axis=0)[:, None])
    expected = np.hstack([_window_evoked_dct_features(direct, times, WindowSpec(c, features.WIDTH), temporal_bins=4) for c in features.CENTERS])
    computed = subject.transform(subject.fit_whitener(calibration), evaluation)
    np.testing.assert_allclose(computed, expected, rtol=2e-6, atol=1e-6)
    trimmed = subject.select_channels(["MEG3", "MEG1"])
    np.testing.assert_array_equal(trimmed.dct, subject.dct[..., [2, 0]])
    first_write = cached.stat().st_mtime_ns
    assert features.cache_subject(tmp_path, tmp_path, 7).stat().st_mtime_ns == first_write
    cached.write_bytes(b"interrupted cache")
    features.cache_subject(tmp_path, tmp_path, 7)
    np.testing.assert_array_equal(features.load_subject(tmp_path, 7).dct, subject.dct)
    _write_mat(raw, data * 2, times)
    features.cache_subject(tmp_path, tmp_path, 7)
    reloaded = features.load_subject(tmp_path, 7)
    assert reloaded.sha256 != subject.sha256
    np.testing.assert_allclose(reloaded.dct, 2 * subject.dct)


def test_incomplete_windows_and_uncertain_clock_groups():
    with pytest.raises(ValueError, match="cover"):
        features._validate_time_axis(np.arange(-10, 34) / 100)
    with pytest.raises(ValueError, match="uniformly sampled"):
        features._validate_time_axis(np.array([-0.5, 0.1, 0.2, 0.4]))
    with pytest.raises(ValueError, match="finite"):
        features._validate_time_axis(np.array([-0.5, np.nan, 0.5]))
    for starts in ([5, 30, 55], [5, 30, 12]):
        samples = np.column_stack((starts, np.asarray(starts) + 60))
        intervals, groups = features._sample_clock_groups(samples, 3)
        np.testing.assert_array_equal(intervals, samples)
        assert groups is None


def test_anchor_subset_matches_native_fit_and_transforms_unseen_source_images():
    rng = np.random.default_rng(13)
    labels = {s: np.tile([1, 2, 3, 10], 5) for s in ["a", "b", "c"]}
    matrices = {s: rng.normal(size=(len(y), 20)) for s, y in labels.items()}
    classes = [1, 3, 10]
    reference = source_alignment._fit_source_alignment_model(
        {s: x[np.isin(labels[s], classes)] for s, x in matrices.items()},
        {s: y[np.isin(y, classes)] for s, y in labels.items()},
        config=source_alignment.source_alignment_config(method="procrustes", components=2),
        sample_mode="class_mean",
        external_anchor_mode=False,
    )
    result = features.fit_source_template(matrices, labels, classes)
    np.testing.assert_allclose(result.template, reference.model.template)
    assert result.classes.dtype.kind in "iu"
    changed = {s: x.copy() for s, x in matrices.items()}
    for s, x in changed.items():
        np.testing.assert_allclose(result.aligned_by_subject[s], reference.model.transform(s, matrices[s]))
        x[labels[s] == 2] += 5
    second = features.fit_source_template(changed, labels, classes)
    np.testing.assert_array_equal(result.template, second.template)
