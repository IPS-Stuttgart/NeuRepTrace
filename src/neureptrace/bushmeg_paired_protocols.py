"""Fit the five paired BUSH-MEG readouts on a frozen feature cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.metrics import balanced_accuracy_score

from neureptrace.bushmeg_loso_decode import DEFAULT_BUSHMEG_PARTICIPANTS
from neureptrace.bushmeg_protocol_features import fit_source_template, load_subject
from neureptrace.bushmeg_protocol_splits import build_protocol_splits, write_protocol_manifest
from neureptrace.dataset_config import parse_participant_ids
from neureptrace.decoding.target_subspace import fit_target_subspace_readouts

PARTICIPANTS = tuple(int(value) for value in parse_participant_ids(DEFAULT_BUSHMEG_PARTICIPANTS))


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _training_rms(x):
    scale = np.linalg.norm(np.asarray(x, dtype=np.float64).ravel()) / np.sqrt(x.size)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training feature RMS must be finite and positive")
    return float(scale)


def fit_normalization(subject, rows):
    """Fit whitening and response scale on exactly the supplied rows."""
    whitener = subject.fit_whitener(rows)
    train = subject.transform(whitener, rows)
    scale = _training_rms(train)
    return whitener, scale, train / scale


def source_features(subjects):
    """Cache all-trial features for use only in folds where the person is a source."""
    sources = {}
    for pid, subject in subjects.items():
        whitened = subject.transform(subject.fit_whitener(np.arange(len(subject.labels))))
        sources[pid] = whitened / _training_rms(whitened)
    return sources


def source_fold(subjects, sources, target_id):
    """Exclude the target from both inputs before fitting the source model."""
    features = {pid: x for pid, x in sources.items() if pid != target_id}
    return features, {pid: subjects[pid].labels for pid in features}


def freeze_target_split(subject, budgets, seeds):
    """Reserve a complete sample-clock segment when the export identifies resets."""
    return build_protocol_splits(
        int(subject.participant),
        subject.trial_ids,
        subject.labels,
        groups=subject.groups,
        sample_intervals=subject.sampleinfo,
        sample_clock_ids=subject.groups if subject.sampleinfo is not None else None,
        budgets=budgets,
        seeds=seeds,
    )


def _fit_cell(target, template, aligned, source_labels, cell, evaluation, source_classes):
    rows = np.asarray(cell["calibration_indices"], dtype=int)
    whitener, scale, x_train = fit_normalization(target, rows)
    x_eval = target.transform(whitener, rows=evaluation) / scale
    fit = fit_target_subspace_readouts(
        aligned,
        source_labels,
        template,
        x_train,
        target.labels[rows],
        x_eval,
        classes=source_classes,
    )
    if not all(fit.diagnostics["converged"].values()):
        raise RuntimeError(f"Unconverged fit: {fit.diagnostics['converged']}")
    if fit.diagnostics["rotation_probability_error"] > 1e-6:
        raise RuntimeError("Equivalent target subspace bases produced discrepant probabilities")
    if (fit.diagnostics["one_shot_probability_error"] or 0) > 1e-6:
        raise RuntimeError("One-shot full-space and subspace probabilities disagreed")
    # Evaluation labels first enter the modelling path here, after all fits and predictions.
    class_ids = np.asarray(fit.classes, dtype=target.labels.dtype)
    scores = {name: float(balanced_accuracy_score(target.labels[evaluation], class_ids[prob.argmax(1)])) for name, prob in fit.probabilities.items()}
    return {"balanced_accuracy": scores, "diagnostics": fit.diagnostics, "target_rms": scale}


def run(cache_dir, output_dir, targets, budgets, seeds):
    subjects = {p: load_subject(cache_dir, p) for p in PARTICIPANTS}
    first = subjects[PARTICIPANTS[0]]
    for pid, subject in subjects.items():
        if tuple(subject.channels) != tuple(first.channels) or not np.array_equal(subject.times, first.times):
            raise ValueError(f"Participant {pid} has an incompatible sensor order or time grid")
        labels, counts = np.unique(subject.labels, return_counts=True)
        if len(labels) != 16 or not np.array_equal(labels, np.unique(first.labels)):
            raise ValueError(f"Unexpected class coverage for participant {pid}: {dict(zip(labels, counts))}")

    manifests = {}
    for pid in targets:
        subject = subjects[pid]
        manifest = freeze_target_split(subject, budgets, seeds)
        manifests[pid] = manifest
        write_protocol_manifest(output_dir / "manifests" / f"part-{pid}.json", manifest)

    sources = source_features(subjects)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}
    modules = [
        Path(__file__),
        Path(__file__).with_name("bushmeg_protocol_features.py"),
        Path(__file__).with_name("bushmeg_protocol_splits.py"),
        Path(__file__).parent / "decoding" / "target_subspace.py",
    ]
    provenance = {
        "versions": versions,
        "input_sha256": {str(p): s.sha256 for p, s in subjects.items()},
        "module_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in modules},
        "budgets": list(budgets),
        "seeds": list(seeds),
        "targets": list(targets),
        "calibration": "per-image",
        "total_weight": 128,
        "C": 1.0,
    }
    _write_json(output_dir / "provenance.json", provenance)
    for pid in targets:
        print(f"Fitting target {pid} against {len(sources) - 1} sources", flush=True)
        source_x, source_y = source_fold(subjects, sources, pid)
        model = fit_source_template(source_x, source_y)
        aligned = np.vstack([model.aligned_by_subject[p] for p in source_x])
        y = np.concatenate(list(source_y.values()))
        manifest = manifests[pid]
        evaluation = np.asarray(manifest["evaluation_indices"])
        cells = []
        for cell in manifest["cells"]:
            record = {"seed": cell["seed"], "k": cell["k"], "n_test": len(evaluation)}
            if cell["calibration_indices"] is None:
                record.update(status="infeasible", shortfall_classes=cell["calibration_shortfall_classes"])
            else:
                record.update(_fit_cell(subjects[pid], model.template, aligned, y, cell, evaluation, model.classes), status="ok")
            cells.append(record)
        _write_json(
            output_dir / f"fold-{pid}.json",
            {
                "target": pid,
                "n_sources": len(source_x),
                "split_unit": manifest["split_unit"],
                "evaluation_sha256": manifest["evaluation_sha256"],
                "manifest_sha256": manifest["manifest_sha256"],
                "cells": cells,
            },
        )
        print(f"Saved {len(cells)} cells for target {pid}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--targets", type=int, nargs="+", choices=PARTICIPANTS, default=PARTICIPANTS)
    parser.add_argument("--budgets", type=int, nargs="+", default=[8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    if len(set(args.targets)) != len(args.targets):
        parser.error("--targets must be unique")
    run(args.cache_dir, args.output_dir, args.targets, args.budgets, args.seeds)


if __name__ == "__main__":
    main()
