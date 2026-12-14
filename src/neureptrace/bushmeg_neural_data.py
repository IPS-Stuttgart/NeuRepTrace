"""Raw, explicitly cropped BUSH-MEG inputs for a matched neural benchmark.

Caches contain cropped epochs and per-trial baseline means, never full recordings.
No fitted preprocessing, filtering, resampling, or trial selection happens here.
Sample-clock reset segments are retained as such; they are not certified run IDs.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

import numpy as np
from scipy.fft import dct
from scipy.signal import welch

from neureptrace.bushmeg_protocol_features import BASELINE, CENTERS, N_COEFFICIENTS, WIDTH, Whitener, _sample_clock_groups
from neureptrace.bushmeg_protocol_splits import _digest
from neureptrace.bushmeg_source_loso import WindowSpec, _sample_indices_for_window
from neureptrace.io import fieldtrip_mat as fieldtrip

CACHE_VERSION = 1
TRACKS = ("evoked", "spectral")
SPECTRAL_INTERVAL = (-0.5, 1.5)
SPECTRAL_BANDS = tuple((low, low + 4) for low in range(4, 40, 4))
_ARRAYS = ("data", "baseline", "labels", "trial_ids", "groups", "sampleinfo", "channels", "times")


@dataclass(frozen=True)
class EpochSubject:
    """One participant on one fixed input grid, with original trial identities."""

    participant: int
    data: np.ndarray
    baseline: np.ndarray
    labels: np.ndarray
    trial_ids: np.ndarray
    groups: np.ndarray
    sampleinfo: np.ndarray
    channels: np.ndarray
    times: np.ndarray
    sfreq: float
    sha256: str
    temporal_sha256: str
    metadata: dict


def _cache_path(cache_dir, participant, track):
    if isinstance(participant, bool) or not isinstance(participant, Integral) or participant < 1:
        raise ValueError("participant must be a positive integer")
    if track not in TRACKS:
        raise ValueError(f"track must be one of {TRACKS}")
    return Path(cache_dir) / f"Part{int(participant)}-main-{track}-v{CACHE_VERSION}"


def _file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _unchanged(path, before):
    after = path.stat()
    return (after.st_mtime_ns, after.st_size, after.st_ino) == (before.st_mtime_ns, before.st_size, before.st_ino)


def _time_axis(times):
    values = np.asarray(times)
    if values.ndim != 1 or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("Expected a finite one-dimensional time grid")
    return fieldtrip._sampling_frequency(values)


def _complete_indices(times, start, stop, *, half_open=False):
    """Select a complete grid interval, allowing only floating-point roundoff."""
    sfreq = _time_axis(times)
    tolerance = 1e-12
    first = math.ceil((start - times[0] - tolerance) * sfreq)
    end = (stop - times[0] + (-tolerance if half_open else tolerance)) * sfreq
    last = math.ceil(end) - 1 if half_open else math.floor(end)
    if first < 0 or last >= len(times) or first > last:
        raise ValueError(f"Epochs do not cover the complete interval [{start}, {stop}{')' if half_open else ']'}")
    mask = (times >= start - tolerance) & ((times < stop - tolerance) if half_open else (times <= stop + tolerance))
    indices = np.flatnonzero(mask)
    expected = np.arange(first, last + 1)
    if not np.array_equal(indices, expected):
        raise ValueError("Time-grid selection disagrees with the complete requested interval")
    return indices


def _evoked_indices(times):
    windows = []
    for center in CENTERS:
        window = WindowSpec(center, WIDTH)
        expected = _complete_indices(times, window.start, window.stop)
        indices = _sample_indices_for_window(times, window)
        if not np.array_equal(expected, indices) or len(indices) < N_COEFFICIENTS:
            raise ValueError("Each complete evoked window must contain at least four samples")
        windows.append(indices)
    union = np.unique(np.concatenate(windows))
    if np.any(np.diff(union) != 1):
        raise ValueError("The evoked window union must be contiguous, with no gaps")
    return union, windows


def _spectral_frequency(sfreq, n_times):
    if isinstance(sfreq, bool) or not isinstance(sfreq, Real) or not np.isfinite(sfreq) or sfreq < 84 - 1e-9:
        raise ValueError("The spectral track requires sfreq >= 84 Hz")
    if n_times / sfreq < 2 - 1e-9:
        raise ValueError("The spectral track requires at least two seconds of measured samples; no padding is permitted")


def _temporal_digest(track, channels, times, baseline_times):
    return _digest({"track": track, "channels": list(channels), "times": list(times), "baseline_window": BASELINE, "baseline_times": list(baseline_times)})


def _finite_epochs(data):
    values = np.asanyarray(data)
    if values.ndim != 3 or not all(values.shape) or values.dtype.kind not in "iuf":
        raise ValueError("Expected nonempty numeric epochs shaped (trials, channels, samples)")
    # Bound temporary allocations even for a memory-mapped full source cohort.
    for start in range(0, len(values), 16):
        if not np.isfinite(values[start : start + 16]).all():
            raise ValueError("Epochs must contain finite values")
    return values


def _counts(values):
    labels, counts = np.unique(values, return_counts=True)
    return {str(int(label)): int(count) for label, count in zip(labels, counts, strict=True)}


def _validate_subject(subject, track):
    data = _finite_epochs(subject.data)
    n_trials, n_channels, n_times = data.shape
    if data.dtype != np.dtype("float32") or subject.baseline.dtype != np.dtype("float64"):
        raise ValueError("Cached epochs and baseline means must be float32 and float64 respectively")
    if subject.baseline.shape != (n_trials, n_channels) or not np.isfinite(subject.baseline).all():
        raise ValueError("Invalid cached baseline means")
    if subject.labels.shape != (n_trials,) or subject.labels.dtype.kind not in "iu" or len(np.unique(subject.labels)) < 2:
        raise ValueError("Expected one integer class per trial and at least two classes")
    expected_ids = [f"{subject.participant}:main:{i}" for i in range(n_trials)]
    if not np.array_equal(subject.trial_ids, expected_ids):
        raise ValueError("Cached trial IDs disagree with the original participant-local row order")
    if (
        subject.channels.shape != (n_channels,)
        or subject.channels.dtype.kind != "U"
        or len(set(subject.channels)) != n_channels
        or any(not name.strip() for name in subject.channels)
    ):
        raise ValueError("Cached channel labels must be unique nonempty strings in data order")
    if subject.times.shape != (n_times,) or subject.times.dtype != np.dtype("float64"):
        raise ValueError("Invalid cached time grid")
    if not np.isclose(_time_axis(subject.times), subject.sfreq, rtol=1e-10, atol=0):
        raise ValueError("Cached sampling frequency disagrees with its time grid")
    intervals, expected_groups = _sample_clock_groups(subject.sampleinfo, n_trials)
    if expected_groups is None or subject.groups.shape != (n_trials,) or subject.groups.dtype.kind not in "iu" or not np.array_equal(subject.groups, expected_groups):
        raise ValueError("Require established sample-clock reset segments; stratified trial fallback is disabled")
    if subject.sampleinfo.dtype.kind not in "iu" or not np.array_equal(intervals, subject.sampleinfo):
        raise ValueError("Cached sample intervals have changed")
    metadata = subject.metadata
    if metadata["shape"] != list(data.shape) or metadata["class_counts"] != _counts(subject.labels) or metadata["segment_counts"] != _counts(subject.groups):
        raise ValueError("Cached shape, class counts or segment counts disagree with the manifest")
    baseline_times = np.asarray(metadata["baseline_times"], dtype=np.float64)
    if not len(baseline_times) or metadata["baseline_window"] != list(BASELINE):
        raise ValueError("Invalid cached baseline interval")
    if not np.array_equal(_complete_indices(baseline_times, *BASELINE), np.arange(len(baseline_times))):
        raise ValueError("Cached baseline samples disagree with the specified interval")
    if _temporal_digest(track, subject.channels.tolist(), subject.times.tolist(), baseline_times.tolist()) != subject.temporal_sha256:
        raise ValueError("Cached temporal information hash disagrees with its metadata")
    if track == "evoked":
        union, _ = _evoked_indices(subject.times)
        if not np.array_equal(union, np.arange(n_times)):
            raise ValueError("Cached evoked inputs are not the exact five-window union")
    else:
        _spectral_frequency(subject.sfreq, n_times)
        if not np.array_equal(_complete_indices(subject.times, *SPECTRAL_INTERVAL, half_open=True), np.arange(n_times)):
            raise ValueError("Cached spectral inputs are not the exact two-second interval")


def load_prepared(cache_dir, participant, track) -> EpochSubject:
    """Read and validate a prepared cache without needing its private MAT file."""
    directory = _cache_path(cache_dir, participant, track)
    metadata = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    content = {key: value for key, value in metadata.items() if key != "manifest_sha256"}
    if metadata.get("manifest_sha256") != _digest(content):
        raise ValueError("Prepared cache manifest digest does not match its content")
    if metadata["version"] != CACHE_VERSION or metadata["participant"] != int(participant) or metadata["track"] != track:
        raise ValueError("Prepared cache belongs to another version, participant or track")
    generation = metadata["generation"]
    if not isinstance(generation, str) or re.fullmatch(r"generation-[0-9a-f]{32}", generation) is None:
        raise ValueError("Invalid cache generation name")
    if set(metadata["files"]) != set(_ARRAYS):
        raise ValueError("Prepared cache has missing or unexpected arrays")
    arrays = {}
    for name in _ARRAYS:
        path = directory / generation / f"{name}.npy"
        if _file_digest(path) != metadata["files"][name]:
            raise ValueError(f"Prepared {name} array digest does not match its content")
        arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    subject = EpochSubject(int(participant), **arrays, sfreq=metadata["sfreq"], sha256=metadata["source_sha256"], temporal_sha256=metadata["temporal_sha256"], metadata=metadata)
    _validate_subject(subject, track)
    return subject


def prepare_subject(data_dir, cache_dir, participant, track) -> EpochSubject:
    """Hash the private MAT input, reuse a valid cache, or atomically prepare one.

    The small manifest is replaced only after every array in a new generation
    is complete. Older generations remain valid for processes holding memmaps.
    """
    directory = _cache_path(cache_dir, participant, track)
    participant = int(participant)
    source = Path(data_dir) / f"Part{participant}Data.mat"
    stat = source.stat()
    digest = _file_digest(source)
    try:
        cached = load_prepared(cache_dir, participant, track)
        if cached.sha256 == digest:
            if not _unchanged(source, stat):
                raise ValueError("MAT input changed while validating its cache")
            return cached
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        pass  # Rebuild an incomplete, stale or corrupt cache from its verified input.

    struct = fieldtrip._select_mat_variable(fieldtrip._loadmat(source), "data")
    trials = fieldtrip._normalize_trials(fieldtrip._get_field(struct, "trial"))
    time_vectors = fieldtrip._normalize_times(fieldtrip._get_field(struct, "time"), len(trials))
    fieldtrip._validate_trials_and_times(trials, time_vectors, require_equal_lengths=True)
    times = np.asarray(time_vectors[0], dtype=np.float64)
    sfreq = _time_axis(times)
    if any(not np.array_equal(time, times) for time in time_vectors):
        raise ValueError("Every trial must have exactly the same measured time grid")
    n_trials, n_channels = len(trials), trials[0].shape[0]
    if n_channels == 0:
        raise ValueError("At least one recorded channel is required")
    channels = fieldtrip._labels_for_data(fieldtrip._normalize_labels(fieldtrip._get_field(struct, "label")), n_channels, trim=True)
    if len(set(channels)) != n_channels or any(not name.strip() for name in channels):
        raise ValueError("Channel labels must be unique and nonempty")
    frame = fieldtrip._trialinfo_to_frame(
        fieldtrip._get_field(struct, "trialinfo"), n_trials=n_trials, columns=[fieldtrip.MetadataColumnSpec("image", 0)], require_rows_equal_trials=True
    )
    labels = frame["image"].to_numpy()
    if labels.dtype.kind not in "iuf" or not np.isfinite(labels).all() or np.any(labels != np.floor(labels)) or np.any(np.abs(labels.astype(np.float64)) >= 2**63):
        raise ValueError("Expected finite integer image labels in the first trialinfo column")
    labels = labels.astype(np.int64)
    if len(np.unique(labels)) < 2:
        raise ValueError("At least two image classes are required")
    intervals, groups = _sample_clock_groups(fieldtrip._get_field(struct, "sampleinfo", required=False), n_trials)
    if groups is None:
        raise ValueError("Require established sample-clock reset segments; stratified trial fallback is disabled")
    baseline_indices = _complete_indices(times, *BASELINE)
    if track == "evoked":
        indices, _ = _evoked_indices(times)
    else:
        indices = _complete_indices(times, *SPECTRAL_INTERVAL, half_open=True)
        _spectral_frequency(sfreq, len(indices))

    directory.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".preparing-", dir=directory))
    generation = f"generation-{uuid.uuid4().hex}"
    try:
        output = np.lib.format.open_memmap(temporary / "data.npy", mode="w+", dtype=np.float32, shape=(n_trials, n_channels, len(indices)))
        baseline = np.empty((n_trials, n_channels), dtype=np.float64)
        for row, trial in enumerate(trials):
            if not np.isfinite(trial).all():
                raise ValueError(f"Nonfinite values in participant {participant}, trial {row}")
            baseline[row] = trial[:, baseline_indices].mean(axis=-1)
            if not np.isfinite(baseline[row]).all():
                raise ValueError("Nonfinite baseline means")
            with np.errstate(over="raise", invalid="raise"):
                output[row] = trial[:, indices].astype(np.float32)
        output.flush()
        shape = list(output.shape)
        del output
        arrays = dict(
            baseline=baseline,
            labels=labels,
            trial_ids=np.array([f"{participant}:main:{i}" for i in range(n_trials)]),
            groups=np.asarray(groups, dtype=np.int64),
            sampleinfo=intervals,
            channels=np.asarray(channels),
            times=times[indices],
        )
        for name, value in arrays.items():
            np.save(temporary / f"{name}.npy", value, allow_pickle=False)
        metadata = {
            "version": CACHE_VERSION,
            "participant": participant,
            "task": "main",
            "track": track,
            "generation": generation,
            "source_name": source.name,
            "source_sha256": digest,
            "source_shape": [n_trials, n_channels, len(times)],
            "source_times_sha256": _digest(times.tolist()),
            "shape": shape,
            "sfreq": sfreq,
            "selected_indices": indices.tolist(),
            "baseline_window": list(BASELINE),
            "baseline_times": times[baseline_indices].tolist(),
            "baseline_indices": baseline_indices.tolist(),
            "class_counts": _counts(labels),
            "segment_counts": _counts(groups),
            "group_kind": "sample_clock_reset_segment",
            "temporal_sha256": _temporal_digest(track, channels, times[indices].tolist(), times[baseline_indices].tolist()),
            "preprocessing": "none; raw selected samples, with separate trial baseline means",
            "files": {name: _file_digest(temporary / f"{name}.npy") for name in _ARRAYS},
        }
        metadata["manifest_sha256"] = _digest(metadata)
        if not _unchanged(source, stat):
            raise ValueError("MAT input changed during epoch preparation")
        os.replace(temporary, directory / generation)
        with tempfile.NamedTemporaryFile("w", dir=directory, encoding="utf-8", delete=False) as handle:
            manifest_path = Path(handle.name)
            try:
                json.dump(metadata, handle, indent=2, allow_nan=False)
                handle.write("\n")
            except BaseException:
                manifest_path.unlink(missing_ok=True)
                raise
        try:
            os.replace(manifest_path, directory / "manifest.json")
        finally:
            manifest_path.unlink(missing_ok=True)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return load_prepared(cache_dir, participant, track)


def validate_common_grid(subjects: Sequence[EpochSubject]) -> None:
    """Reject any sensor-order, measured-time or baseline-information mismatch."""
    subjects = list(subjects)
    if not subjects:
        raise ValueError("At least one prepared subject is required")
    first = subjects[0]
    for subject in subjects[1:]:
        if not np.array_equal(subject.channels, first.channels) or not np.array_equal(subject.times, first.times) or subject.temporal_sha256 != first.temporal_sha256:
            raise ValueError(f"Participant {subject.participant} has a different sensor order, time grid or baseline interval")


def whiten_epochs(data, whitener: Whitener) -> np.ndarray:
    """Apply an already fitted mean and channel whitener; never estimate on X."""
    data = _finite_epochs(data)
    mean, matrix = np.asarray(whitener.mean), np.asarray(whitener.matrix)
    channels = data.shape[1]
    if mean.shape != (channels,) or matrix.shape != (channels, channels) or not np.isfinite(mean).all() or not np.isfinite(matrix).all():
        raise ValueError("Whitener dimensions and finite values must match the epoch channels")
    output = np.empty(data.shape, dtype=np.float32)
    for start in range(0, len(data), 16):
        block = np.asarray(data[start : start + 16], dtype=np.float64) - mean[:, None]
        with np.errstate(over="raise", invalid="raise"):
            output[start : start + 16] = (matrix @ block).astype(np.float32)
    return output


def dct_features(data, times) -> np.ndarray:
    """Return the original five-window DCT features, in window/order/channel order."""
    data = _finite_epochs(data)
    times = np.asarray(times)
    if data.shape[-1] != len(times):
        raise ValueError("Epoch samples and supplied time grid disagree")
    union, windows = _evoked_indices(times)
    if not np.array_equal(union, np.arange(len(times))):
        raise ValueError("DCT features require the exact evoked union crop")
    features = [dct(np.asarray(data[:, :, rows], dtype=np.float64), type=2, norm="ortho", axis=-1)[..., :N_COEFFICIENTS].transpose(0, 2, 1) for rows in windows]
    return np.concatenate(features, axis=1).reshape(len(data), -1).astype(np.float32)


def bandpower_features(data, sfreq) -> np.ndarray:
    """Log integrated Welch PSD for nine 4-Hz bands, in band/channel order.

    Welch uses one-second Hann segments, 50% overlap, constant detrending and
    mean density spectra. Band bins are half-open [low, high). All signal
    samples come from the supplied measured two-second crop.
    """
    data = _finite_epochs(data)
    _spectral_frequency(sfreq, data.shape[-1])
    nperseg = int(round(sfreq))
    output = np.empty((len(data), len(SPECTRAL_BANDS), data.shape[1]), dtype=np.float32)
    for start in range(0, len(data), 16):
        frequencies, density = welch(
            np.asarray(data[start : start + 16], dtype=np.float64),
            fs=sfreq,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            nfft=nperseg,
            detrend="constant",
            return_onesided=True,
            scaling="density",
            axis=-1,
            average="mean",
        )
        step = frequencies[1] - frequencies[0]
        for band, (low, high) in enumerate(SPECTRAL_BANDS):
            # Inferred rates can differ from integer Hz by machine roundoff.
            # Keep a bin on an exact 4-Hz edge in the same half-open band.
            tolerance = min(1e-9, step * 1e-6)
            selected = (frequencies >= low - tolerance) & (frequencies < high - tolerance)
            power = density[..., selected].sum(axis=-1) * step
            output[start : start + 16, band] = np.log(np.maximum(power, np.finfo(np.float64).tiny))
    return output.reshape(len(data), -1)
