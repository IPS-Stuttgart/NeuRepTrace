"""Reproduce the 16-image paired target-calibration contrast on THINGS-MEG."""

import argparse
import hashlib
import pickle
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.fft import dct
from sklearn.metrics import balanced_accuracy_score

from neureptrace.bushmeg_paired_protocols import _training_rms, _write_json
from neureptrace.bushmeg_protocol_features import CENTERS, N_COEFFICIENTS, WIDTH
from neureptrace.bushmeg_source_cohorts import fit_sources, predict_transfer, target_predictions
from neureptrace.bushmeg_source_loso import WindowSpec, _sample_indices_for_window

REVISION = "f228063851c421726fc67b31da7e3d257594e65a"
HASHES = {
    1: "34167782281e94c90fa1baa2ef4f7f26720648ed6c4bc537f4210eb75b7df6d9",
    2: "3c258087a29c89f26c133a1d97e7075696a44496eb75d3b65ab1f07c86e3fa21",
    3: "2cda417b35f136ca14e492158fb064e0aa05fad3b97d8c9a5fc15397de1cf84b",
    4: "fdcf2ba3faee02c4ef218cc72d6d38e426b7d702538b9ea6d1629491c19ebc18",
}


class ArrayReader(pickle.Unpickler):
    """Only permit the two array constructors used in this pinned release."""

    def find_class(self, module, name):
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if module in {"numpy.core.numeric", "numpy._core.numeric"} and name == "_frombuffer":
            return lambda data, dtype, shape, order: np.frombuffer(data, dtype).reshape(shape, order=order)
        raise ValueError(f"Unexpected serialized constructor {module}.{name}")


def extract(path, expected_hash):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"Input differs from pinned release: {path.name}")
    with zipfile.ZipFile(path) as archive, archive.open("test/data.pkl") as handle:
        data = ArrayReader(handle).load()
    meg = data["eeg"]
    names = list(data["img"])
    if meg.shape != (200, 12, 271, 201) or len(names) != 200 or len(set(names)) != 200:
        raise ValueError("Unexpected image registry or MEG axes")
    times = np.arange(201) / 200
    windows = [_sample_indices_for_window(times, WindowSpec(c, WIDTH)) for c in CENTERS]
    feature = np.empty((200, 12, len(windows), N_COEFFICIENTS, 271), dtype=np.float32)
    for i, image_trials in enumerate(meg):
        if not np.isfinite(image_trials).all() or len({trial.tobytes() for trial in image_trials}) != 12:
            raise ValueError(f"Image {i} must contain twelve distinct finite repetitions")
        for w, indices in enumerate(windows):
            trial = np.take(image_trials, indices, axis=-1).astype(np.float32)
            coefficients = dct(trial, type=2, norm="ortho", axis=-1)[..., :N_COEFFICIENTS]
            feature[i, :, w] = coefficients.transpose(0, 2, 1)
    return names, feature.reshape(200, 12, -1)


def run(data_dir, output):
    start = time.monotonic()
    people = {}
    names = None
    for p, digest in HASHES.items():
        keys, people[p] = extract(data_dir / f"sub-{p:02d}-test.pt", digest)
        if names is not None and names != keys:
            raise ValueError("The four participants' physical image paths differ")
        names = keys
    order = np.random.default_rng(20261210).permutation(200)
    tasks = order[:192].reshape(12, 16)
    rows = []
    for task, images in enumerate(tasks):
        x = {p: features[images].reshape(192, -1) for p, features in people.items()}
        scaled = {p: mat / _training_rms(mat) for p, mat in x.items()}
        labels = np.repeat(np.arange(16), 12)
        positions = np.tile(np.arange(12), 16)
        for p in people:
            sx = {s: mat for s, mat in scaled.items() if s != p}
            fit = fit_sources(sx, {s: labels for s in sx})
            for block in (2, 0, 1):
                e = positions // 4 == block
                cal = x[p][~e]
                scale = _training_rms(cal)
                diagnostics = {"source_gradient": fit[1].objective_gradient_, "source_warnings": fit[1].fit_warning_count_}
                target_pred, geometry = target_predictions(cal / scale, labels[~e], x[p][e] / scale, fit[0].classes, diagnostics)
                aligned_pred = predict_transfer(fit, geometry)
                rows.append(
                    {
                        "participant": p,
                        "task": task,
                        "evaluation_block": block,
                        "target_full": float(balanced_accuracy_score(labels[e], target_pred)),
                        "source_aligned": float(balanced_accuracy_score(labels[e], aligned_pred)),
                        **diagnostics,
                    }
                )
        print(f"Finished THINGS-MEG task {task + 1}/12", flush=True)
    _write_json(
        output,
        {
            "revision": REVISION,
            "input_hashes": HASHES,
            "image_tasks": [[names[i] for i in t] for t in tasks],
            "unused_images": [names[i] for i in order[192:]],
            "seconds": time.monotonic() - start,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data_dir, args.output)
