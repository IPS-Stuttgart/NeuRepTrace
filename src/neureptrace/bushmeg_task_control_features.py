"""Cache the strictly prestimulus analogue of the five-window main-task response."""

from __future__ import annotations

import argparse
import hashlib
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.fft import dct

from neureptrace import bushmeg_protocol_features as response
from neureptrace.bushmeg_paired_protocols import PARTICIPANTS
from neureptrace.io import fieldtrip_mat as fieldtrip

# Mirror the evoked windows about image onset while retaining chronological order.
PRE_CENTERS = tuple(-c for c in reversed(response.CENTERS))


def _pre_path(directory, participant):
    return Path(directory) / f"Part{int(participant)}-prestim-v1.npz"


def extract_pre(data_dir, cache_dir, participant):
    post = response.load_subject(cache_dir, participant)
    source = response._source_path(data_dir, participant, "main")
    destination = _pre_path(cache_dir, participant)
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != post.sha256:
        raise ValueError(f"{source.name} differs from the frozen primary cache")
    if destination.exists():
        load_pre(post, cache_dir)
        return
    data = fieldtrip._select_mat_variable(fieldtrip._loadmat(source), "data")
    trials = fieldtrip._normalize_trials(fieldtrip._get_field(data, "trial"))
    times = fieldtrip._normalize_times(fieldtrip._get_field(data, "time"), len(trials))
    fieldtrip._validate_trials_and_times(trials, times, require_equal_lengths=True)
    if len(trials) != len(post.labels) or not np.array_equal(times[0], post.times):
        raise ValueError("Primary and prestimulus input rows or times differ")
    windows = [response._sample_indices_for_window(post.times, response.WindowSpec(c, response.WIDTH)) for c in PRE_CENTERS]
    if any(len(w) < response.N_COEFFICIENTS or post.times[w].max() >= 0 for w in windows):
        raise ValueError("Negative-control window is partial or reaches image onset")
    result = np.empty_like(post.dct)
    scales = np.zeros((len(windows), response.N_COEFFICIENTS))
    for window, ix in enumerate(windows):
        scales[window, 0] = np.sqrt(len(ix))
        column = window * response.N_COEFFICIENTS
        for i, trial in enumerate(trials):
            term = dct(trial[:, ix], type=2, norm="ortho", axis=1)[:, : response.N_COEFFICIENTS]
            result[i, column : column + response.N_COEFFICIENTS] = term.T
    with TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp) / destination.name
        np.savez(out, dct=result, dc_scale=scales.ravel(), sha256=digest, centers=PRE_CENTERS)
        os.replace(out, destination)


def load_pre(post, cache_dir):
    with np.load(_pre_path(cache_dir, post.participant), allow_pickle=False) as data:
        features, scale = data["dct"], data["dc_scale"]
        if (
            str(data["sha256"]) != post.sha256
            or not np.array_equal(data["centers"], PRE_CENTERS)
            or features.shape != post.dct.shape
            or scale.shape != post.dc_scale.shape
            or not np.isfinite(features).all()
        ):
            raise ValueError("Incompatible prestimulus features")
    return replace(post, dct=features, dc_scale=scale)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--participants", type=int, nargs="+", default=PARTICIPANTS)
    args = parser.parse_args(argv)
    for participant in args.participants:
        extract_pre(args.data_dir, args.cache_dir, participant)
        print(f"Cached strictly prestimulus DCT for participant {participant}", flush=True)


if __name__ == "__main__":
    main()
