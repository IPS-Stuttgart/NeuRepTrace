"""Private, bounded-memory raw windows for the fixed-donor BUSH-MEG study.

Each call opens at most one participant's MAT file and returns a read-only
memory-mapped response array. Raw inputs and the cache stay on the trusted
research host; the workflow must never upload this directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

from neureptrace import bushmeg_protocol_features as features
from neureptrace import bushmeg_source_loso as loso
from neureptrace.bushmeg_paired_protocols import PARTICIPANTS
from neureptrace.io import fieldtrip_mat as fieldtrip

DATA_SEARCH_ROOTS = (Path("/home/github-runner/.cache/datasets"), Path("/mnt/lexar4tb/datasets"))


def _complete_main_directory(path):
    return path.is_dir() and all((path / f"Part{pid}Data.mat").is_file() for pid in PARTICIPANTS)


def discover_data_dir(explicit=None):
    """Resolve an explicit directory or a complete trusted-host main dataset."""
    supplied = explicit if explicit is not None else os.environ.get("BUSH_MEG_DATA_DIR")
    if supplied is not None:
        candidate = Path(supplied).expanduser().resolve()
        if not _complete_main_directory(candidate):
            raise FileNotFoundError("The specified BUSH-MEG directory lacks one or more required main MAT files")
        return candidate
    for root in DATA_SEARCH_ROOTS:
        if not root.is_dir():
            continue
        for path in sorted(root.glob("**/Part1Data.mat")):
            if _complete_main_directory(path.parent):
                return path.parent.resolve()
    raise FileNotFoundError("A complete private BUSH-MEG main dataset is required; set BUSH_MEG_DATA_DIR")


def _array_digest(values):
    values = np.asarray(values)
    digest = hashlib.sha256(json.dumps([values.dtype.str, list(values.shape)]).encode())
    for start in range(0, len(values), 64):
        digest.update(np.ascontiguousarray(values[start : start + 64]).view(np.uint8))
    return digest.hexdigest()


def _string_digest(values):
    return hashlib.sha256(json.dumps([str(value) for value in values], ensure_ascii=True).encode()).hexdigest()


def _source_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _private_json(path, value):
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _response_indices(times):
    indices = np.unique(np.concatenate([
        loso._sample_indices_for_window(times, loso.WindowSpec(center, features.WIDTH))
        for center in features.CENTERS
    ]))
    if len(indices) < 11 or np.any(np.diff(indices) != 1):
        raise ValueError("The fixed DCT response supports must form one contiguous neural window")
    return indices


def _feature_metadata(subject, participant, task):
    if str(subject.participant) != str(participant) or subject.task != task:
        raise ValueError("Feature participant/task does not match the requested MAT file")
    labels = np.asarray(subject.labels)
    channels = np.asarray(subject.channels)
    times = np.asarray(subject.times)
    n = len(labels)
    if labels.shape != (n,) or not n or labels.dtype.kind not in "iu":
        raise ValueError("Features require one integer stimulus code per trial")
    if channels.ndim != 1 or not len(channels) or len(set(channels)) != len(channels):
        raise ValueError("Feature channels must be nonempty and unique")
    if subject.dct.shape != (n, len(features.CENTERS) * features.N_COEFFICIENTS, len(channels)) or subject.baseline.shape != (n, len(channels)):
        raise ValueError("Feature arrays disagree with their trial and channel metadata")
    if not np.array_equal(subject.trial_ids, [f"{participant}:{task}:{i}" for i in range(n)]):
        raise ValueError("Feature trial identifiers have an unexpected order")
    features._validate_time_axis(times)
    indices = _response_indices(times)
    return labels, channels, times, indices, float(fieldtrip._sampling_frequency(times))


def _cache_identity(path, subject, participant, task, labels, channels, times, indices):
    mat_sha = _source_digest(path)
    declared = str(subject.sha256)
    digest_verified = len(declared) == 64 and all(char in "0123456789abcdef" for char in declared.lower())
    if digest_verified and declared.lower() != mat_sha:
        raise ValueError("Raw MAT digest differs from the feature cache; rebuild the features")
    return {
        "schema": 1, "participant": participant, "task": task, "mat_sha256": mat_sha,
        "feature_mat_digest_verified": digest_verified,
        "n_trials": len(labels), "channels_sha256": _string_digest(channels),
        "codes_sha256": _array_digest(labels), "times_sha256": _array_digest(times),
        "sampleinfo_sha256": None if subject.sampleinfo is None else _array_digest(subject.sampleinfo),
        "response_indices": indices.tolist(), "response_shape": [len(labels), len(channels), len(indices)],
        "response_dtype": "float32", "window_centers_s": list(features.CENTERS), "window_width_s": features.WIDTH,
        "code_sha256": {
            "loader": _source_digest(Path(__file__)),
            "fieldtrip_mat": _source_digest(Path(fieldtrip.__file__)),
            "protocol_features": _source_digest(Path(features.__file__)),
            "window_selection": _source_digest(Path(loso.__file__)),
        },
        "versions": {"python": platform.python_version(), "numpy": version("numpy"), "scipy": version("scipy")},
    }


def _read_cache(directory, identity):
    manifest_path = directory / "manifest.json"
    response_path = directory / "response.npy"
    if not manifest_path.is_file() or not response_path.is_file():
        raise ValueError("Incomplete private raw cache")
    metadata = json.loads(manifest_path.read_text())
    if metadata.get("identity") != identity:
        raise ValueError("Private raw cache identity does not match the requested recording")
    response = np.load(response_path, mmap_mode="r", allow_pickle=False)
    if list(response.shape) != identity["response_shape"] or response.dtype != np.dtype("float32"):
        raise ValueError("Private raw cache has unexpected dimensions or dtype")
    if metadata.get("response_sha256") != _array_digest(response):
        raise ValueError("Private raw cache response checksum mismatch")
    return response, float(metadata["sfreq"]), metadata


def load_raw_subject(data_dir, pid, task, feature_subject, cache_dir):
    """Return ``(raw_epochs, sfreq, metadata)`` in feature-cache row order.

    ``raw_epochs`` is a read-only float32 memmap shaped (trials, channels,
    samples). At the BUSH 600-Hz time grid, the fixed five DCT supports jointly
    select 176 samples from approximately 38 to 330 ms. No whitening, scaling,
    baseline subtraction, filtering, resampling or fitted transform is applied.

    The metadata include a digest of signal samples alone. Using that digest
    for recording provenance does not make evaluation labels an input to a
    fitted estimator. The cache identity separately verifies stimulus codes.
    """
    if isinstance(pid, bool) or str(pid) != str(int(pid)) or int(pid) < 1:
        raise ValueError("pid must be a positive participant identifier")
    participant = int(pid)
    if task not in ("main", "cue"):
        raise ValueError("task must be 'main' or 'cue'")
    suffix = "Data" if task == "main" else "CueData"
    path = Path(data_dir) / f"Part{participant}{suffix}.mat"
    if not path.is_file():
        raise FileNotFoundError(f"Missing private {task} recording for participant {participant}")
    labels, channels, times, indices, sfreq = _feature_metadata(feature_subject, participant, task)
    before = path.stat()
    identity = _cache_identity(path, feature_subject, participant, task, labels, channels, times, indices)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    parent = Path(cache_dir) / f"part-{participant}-{task}"
    destination = parent / key
    if destination.exists():
        return _read_cache(destination, identity)

    # scipy's MAT reader materializes one person's input; do not retain the
    # raw struct or trial cells after writing that participant's memmap.
    raw = fieldtrip._select_mat_variable(fieldtrip._loadmat(path), "data")
    trials = fieldtrip._normalize_trials(fieldtrip._get_field(raw, "trial"))
    raw_times = fieldtrip._normalize_times(fieldtrip._get_field(raw, "time"), len(trials))
    fieldtrip._validate_trials_and_times(trials, raw_times, require_equal_lengths=True)
    raw_channels = fieldtrip._labels_for_data(fieldtrip._normalize_labels(fieldtrip._get_field(raw, "label")), trials[0].shape[0], trim=True)
    raw_info = fieldtrip._trialinfo_to_frame(fieldtrip._get_field(raw, "trialinfo"), n_trials=len(trials),
                                          columns=[fieldtrip.MetadataColumnSpec("code", 0)], require_rows_equal_trials=True)
    if len(trials) != len(labels) or not np.array_equal(raw_info["code"].to_numpy(), labels):
        raise ValueError("Raw trial count or code order differs from the feature cache")
    if not np.array_equal(raw_channels, channels):
        raise ValueError("Raw channel order differs from the feature cache")
    if not np.array_equal(raw_times[0], times):
        raise ValueError("Raw time grid differs from the feature cache")
    sampleinfo = fieldtrip._get_field(raw, "sampleinfo", required=False)
    if (sampleinfo is None) != (feature_subject.sampleinfo is None) or (sampleinfo is not None and not np.array_equal(sampleinfo, feature_subject.sampleinfo)):
        raise ValueError("Raw sample intervals differ from the feature cache")

    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = Path(tempfile.mkdtemp(dir=parent, prefix=".raw-"))
    try:
        response_path = temporary / "response.npy"
        response = np.lib.format.open_memmap(response_path, mode="w+", dtype=np.float32, shape=tuple(identity["response_shape"]))
        os.chmod(response_path, 0o600)
        for row, trial in enumerate(trials):
            cropped = trial[:, indices[0] : indices[-1] + 1]
            if not np.isfinite(cropped).all():
                raise ValueError("Non-finite signal in the planned neural response window")
            response[row] = cropped
            if not np.isfinite(response[row]).all():
                raise ValueError("Neural response cannot be represented as finite float32 values")
        response.flush()
        metadata = {"identity": identity, "sfreq": sfreq, "response_sha256": _array_digest(response),
                    "first_response_time_s": float(times[indices[0]]), "last_response_time_s": float(times[indices[-1]]),
                    "private_cache": True, "fitted_preprocessing": False}
        del response
        after = path.stat()
        if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
            raise ValueError("MAT input changed while extracting raw responses")
        _private_json(temporary / "manifest.json", metadata)
        if destination.exists():
            # Another worker may have atomically completed this same cache.
            return _read_cache(destination, identity)
        try:
            os.replace(temporary, destination)
        except OSError:
            if destination.exists():
                return _read_cache(destination, identity)
            raise
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return _read_cache(destination, identity)
