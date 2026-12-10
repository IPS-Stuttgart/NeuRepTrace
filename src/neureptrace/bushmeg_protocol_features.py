"""Fold-independent FieldTrip features and fold-local transforms for BUSH-MEG."""

from __future__ import annotations

import argparse
import hashlib
import os
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
from scipy.fft import dct

from neureptrace import mne_time_decode as base
from neureptrace.bushmeg_source_loso import WindowSpec, _sample_indices_for_window
from neureptrace.decoding import source_alignment
from neureptrace.io import fieldtrip_mat as fieldtrip

CENTERS = (0.088, 0.136, 0.184, 0.232, 0.280)
WIDTH = 0.100
N_COEFFICIENTS = 4
BASELINE = (-0.350, -0.050)
CACHE_VERSION = 1


@dataclass(frozen=True)
class Whitener:
    mean: np.ndarray
    matrix: np.ndarray


def fit_whitener(baselines):
    """Fit the repo's baseline-mean covariance rule to permitted rows only."""
    data = np.asarray(baselines, dtype=np.float64)
    if data.ndim != 2 or not data.size or not np.isfinite(data).all():
        raise ValueError("Expected finite trial-by-channel baseline means.")
    covariance = base._covariance_matrix(data)
    shrunk = base._shrink_covariance(covariance, shrinkage=base.BASELINE_WHITENING_SHRINKAGE)
    return Whitener(data.mean(axis=0), base._whitening_matrix(shrunk))


@dataclass(frozen=True)
class SubjectFeatures:
    participant: str
    task: str
    dct: np.ndarray
    baseline: np.ndarray
    dc_scale: np.ndarray
    labels: np.ndarray
    trial_ids: np.ndarray
    groups: np.ndarray | None
    sampleinfo: np.ndarray | None
    channels: np.ndarray
    times: np.ndarray
    sha256: str

    @property
    def group_kind(self):
        return "sample_clock_reset_segment" if self.groups is not None else "unavailable"

    def fit_whitener(self, rows):
        return fit_whitener(self.baseline[rows])

    def transform(self, whitener, rows=None):
        """Flatten window × DCT order × sensor, applying only the supplied fit."""
        features = self.dct if rows is None else self.dct[rows]
        centered = features - self.dc_scale[:, None] * whitener.mean
        return (centered @ whitener.matrix.T).reshape(len(features), -1).astype(np.float32)

    def select_channels(self, channels):
        names = {name: index for index, name in enumerate(self.channels)}
        channels = np.asarray(channels)
        if np.array_equal(self.channels, channels):
            return self
        if len(set(channels)) != len(channels) or not len(channels):
            raise ValueError("Channel selection must be nonempty and unique.")
        indices = [names[name] for name in channels]
        return replace(self, channels=channels, dct=self.dct[..., indices], baseline=self.baseline[:, indices])


def _sample_clock_groups(sampleinfo, n_trials):
    """Return monotone segments only for clear resets; they are not certified run IDs."""
    if sampleinfo is None:
        return None, None
    intervals = np.asarray(sampleinfo)
    if intervals.shape != (n_trials, 2) or not np.isfinite(intervals).all():
        raise ValueError("Invalid FieldTrip sampleinfo.")
    if np.any(intervals != np.floor(intervals)) or np.any(intervals[:, 1] < intervals[:, 0]):
        raise ValueError("Expected integer inclusive sample intervals.")
    intervals = intervals.astype(np.int64)
    steps = np.diff(intervals[:, 0])
    backwards = steps < 0
    if not backwards.any() or np.any(-steps[backwards] <= (intervals[:, 1] - intervals[:, 0]).max()):
        return intervals, None
    return intervals, np.r_[0, np.cumsum(backwards)].astype(int)


def _source_path(data_dir, participant, task):
    suffix = {"main": "Data", "cue": "CueData"}[task]
    return Path(data_dir) / f"Part{int(participant)}{suffix}.mat"


def _cache_path(cache_dir, participant, task):
    if task not in ("main", "cue"):
        raise ValueError(f"Unknown task: {task}")
    return Path(cache_dir) / f"Part{int(participant)}-{task}-v{CACHE_VERSION}.npz"


def _validate_time_axis(times):
    if times.ndim != 1 or not np.isfinite(times).all():
        raise ValueError("Expected a finite one-dimensional time axis.")
    frequency = fieldtrip._sampling_frequency(times)
    tolerance = 0.5 / frequency
    if times[0] > BASELINE[0] + tolerance or times[-1] < CENTERS[-1] + WIDTH / 2 - tolerance:
        raise ValueError("Epochs do not cover the planned baseline and response windows.")


def extract_subject(path, participant, task, digest):
    """Load one MAT struct once; retain the before-whitening features and original row order."""
    struct = fieldtrip._select_mat_variable(fieldtrip._loadmat(path), "data")
    trials = fieldtrip._normalize_trials(fieldtrip._get_field(struct, "trial"))
    times_by_trial = fieldtrip._normalize_times(fieldtrip._get_field(struct, "time"), len(trials))
    fieldtrip._validate_trials_and_times(trials, times_by_trial, require_equal_lengths=True)
    times = times_by_trial[0]
    _validate_time_axis(times)
    n_trials = len(trials)
    n_channels = trials[0].shape[0]
    channels = fieldtrip._labels_for_data(fieldtrip._normalize_labels(fieldtrip._get_field(struct, "label")), n_channels, trim=True)
    if len(set(channels)) != n_channels:
        raise ValueError(f"Duplicate channel labels in {path.name}.")
    metadata = fieldtrip._trialinfo_to_frame(
        fieldtrip._get_field(struct, "trialinfo"),
        n_trials=n_trials,
        columns=[fieldtrip.MetadataColumnSpec("image", 0)],
        require_rows_equal_trials=True,
    )
    labels = metadata["image"].to_numpy()
    if not np.isfinite(labels).all() or np.any(labels != np.floor(labels)):
        raise ValueError(f"Missing or non-integer image IDs in {path.name}.")
    intervals, groups = _sample_clock_groups(fieldtrip._get_field(struct, "sampleinfo", required=False), n_trials)
    baseline_mask = base._baseline_time_mask(times, BASELINE)
    windows = [_sample_indices_for_window(times, WindowSpec(c, WIDTH)) for c in CENTERS]
    scales = np.zeros((len(windows), N_COEFFICIENTS))
    response = np.empty((n_trials, len(windows), N_COEFFICIENTS, n_channels), dtype=np.float64)
    baseline = np.empty((n_trials, n_channels))
    for window, indices in enumerate(windows):
        if indices.size < N_COEFFICIENTS:
            raise ValueError(f"Too few samples for DCT window {window}.")
        scales[window, 0] = np.sqrt(indices.size)
    for trial_index, trial in enumerate(trials):
        baseline[trial_index] = trial[:, baseline_mask].mean(axis=1)
        for window, indices in enumerate(windows):
            values = dct(trial[:, indices], type=2, norm="ortho", axis=1)
            response[trial_index, window] = values[:, :N_COEFFICIENTS].T
    if not np.isfinite(response).all() or not np.isfinite(baseline).all():
        raise ValueError(f"Nonfinite extracted data in {path.name}.")
    return SubjectFeatures(
        str(participant),
        task,
        response.reshape(n_trials, -1, n_channels),
        baseline,
        scales.ravel(),
        labels.astype(int),
        np.array([f"{participant}:{task}:{i}" for i in range(n_trials)]),
        groups,
        intervals,
        np.array(channels),
        times,
        digest,
    )


def load_subject(cache_dir, participant, task="main"):
    with np.load(_cache_path(cache_dir, participant, task), allow_pickle=False) as cache:
        if int(cache["version"]) != CACHE_VERSION:
            raise ValueError("Unsupported BUSH-MEG feature cache version.")
        fields = {k: cache[k] for k in ("dct", "baseline", "dc_scale", "labels", "trial_ids", "channels", "times")}
        groups = cache["groups"]
        intervals = cache["sampleinfo"]
        subject = SubjectFeatures(
            str(participant), task, **fields, groups=groups if groups.size else None, sampleinfo=intervals if intervals.size else None, sha256=str(cache["sha256"])
        )
    _validate_time_axis(subject.times)
    n_trials = len(subject.labels)
    n_channels = len(subject.channels)
    n_terms = len(CENTERS) * N_COEFFICIENTS
    if not n_trials or not n_channels or n_channels != len(set(subject.channels)):
        raise ValueError("Empty cache or duplicate channel names.")
    if subject.dct.shape != (n_trials, n_terms, n_channels) or subject.baseline.shape != (n_trials, n_channels):
        raise ValueError("Invalid cached response or baseline dimensions.")
    if not np.isfinite(subject.dct).all() or not np.isfinite(subject.baseline).all():
        raise ValueError("Nonfinite response or baseline in cache.")
    if subject.labels.shape != (n_trials,) or subject.labels.dtype.kind not in "iu":
        raise ValueError("Expected one integer image ID per cached trial.")
    expected_ids = [f"{participant}:{task}:{i}" for i in range(n_trials)]
    if not np.array_equal(subject.trial_ids, expected_ids):
        raise ValueError("Cache trial IDs differ from the requested participant/task.")
    _, expected_groups = _sample_clock_groups(subject.sampleinfo, n_trials)
    if not np.array_equal(subject.groups, expected_groups):
        raise ValueError("Cached sample-clock segments disagree with sampleinfo.")
    scales = np.zeros((len(CENTERS), N_COEFFICIENTS))
    for i, center in enumerate(CENTERS):
        indices = _sample_indices_for_window(subject.times, WindowSpec(center, WIDTH))
        scales[i, 0] = np.sqrt(indices.size)
    if not np.array_equal(subject.dc_scale, scales.ravel()):
        raise ValueError("Cached DCT scaling differs from the planned time windows.")
    return subject


def cache_subject(data_dir, cache_dir, participant, task="main"):
    """Revalidate the MAT digest before cache reuse, then atomically replace stale caches."""
    source = _source_path(data_dir, participant, task)
    destination = _cache_path(cache_dir, participant, task)
    stat = source.stat()
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if destination.exists():
        try:
            if load_subject(cache_dir, participant, task).sha256 == digest:
                return destination
        except (BadZipFile, ValueError, KeyError, EOFError):
            pass  # Rebuild incomplete or invalid files from the verified input.
    subject = extract_subject(source, participant, task, digest)
    if source.stat().st_mtime_ns != stat.st_mtime_ns or source.stat().st_size != stat.st_size:
        raise ValueError(f"Input changed during extraction: {source}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / destination.name
        np.savez(
            temporary,
            version=CACHE_VERSION,
            sha256=digest,
            dct=subject.dct,
            baseline=subject.baseline,
            dc_scale=subject.dc_scale,
            labels=subject.labels,
            trial_ids=subject.trial_ids,
            channels=subject.channels,
            times=subject.times,
            sampleinfo=subject.sampleinfo if subject.sampleinfo is not None else [],
            groups=subject.groups if subject.groups is not None else [],
        )
        os.replace(temporary, destination)
    return destination


@dataclass(frozen=True)
class SourceTemplate:
    template: np.ndarray
    classes: np.ndarray
    aligned_by_subject: dict
    model: object


def fit_source_template(features_by_subject, labels_by_subject, anchor_classes=None):
    """Fit the existing Procrustes template on source anchors and transform all source trials."""
    if set(features_by_subject) != set(labels_by_subject) or len(features_by_subject) < 2:
        raise ValueError("Provide features and labels for at least two matching source subjects.")
    first = next(iter(features_by_subject))
    classes = np.unique(labels_by_subject[first]) if anchor_classes is None else np.sort(anchor_classes)
    if len(classes) < 2 or len(classes) != len(np.unique(classes)):
        raise ValueError("At least two distinct anchor classes are required.")
    anchors = {}
    for subject, matrix in features_by_subject.items():
        labels = np.asarray(labels_by_subject[subject])
        if len(matrix) != len(labels) or not np.isin(classes, labels).all():
            raise ValueError(f"Missing source labels or anchor classes for {subject}.")
        anchors[subject] = np.stack([matrix[labels == c].mean(axis=0, dtype=np.float64) for c in classes])
    config = source_alignment.source_alignment_config(method="procrustes", anchor_mode="class_mean", components=len(classes) - 1)
    fitted = source_alignment._fit_source_alignment_model(anchors, {s: classes for s in anchors}, config=config, sample_mode="class_mean", external_anchor_mode=False)
    aligned = {s: fitted.model.transform(s, matrix) for s, matrix in features_by_subject.items()}
    class_order = np.asarray(fitted.alignment.classes, dtype=classes.dtype)
    return SourceTemplate(fitted.model.template, class_order, aligned, fitted.model)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--task", choices=["main", "cue"], default="main")
    parser.add_argument("--participants", help="Comma-separated participant IDs (default: all main files)")
    args = parser.parse_args(argv)
    files = fieldtrip.discover_participant_mat_files(args.data_dir, participants=args.participants.split(",") if args.participants else None)
    for record in sorted(files, key=lambda x: int(x.participant)):
        out = cache_subject(args.data_dir, args.cache_dir, record.participant, args.task)
        print(f"Cached {out.name}", flush=True)


if __name__ == "__main__":
    main()
