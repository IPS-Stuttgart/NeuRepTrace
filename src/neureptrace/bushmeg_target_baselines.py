"""Fit two target-only baselines on frozen BUSH-MEG calibration and evaluation trials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from sklearn.metrics import balanced_accuracy_score

from neureptrace.bushmeg_paired_protocols import PARTICIPANTS, _training_rms, _write_json, freeze_target_split
from neureptrace.bushmeg_protocol_features import load_subject


def _oas_directions(residuals, means):
    """Apply the inverse of the pooled within-class OAS covariance to the means.

    The covariance is (1-s) * R.T @ R / n + s * mu * I. The trial Gram matrix
    gives the same OAS shrinkage as sklearn.covariance.oas(assume_centered=True)
    without allocating a dense feature covariance. Under equal class priors the
    common positive scale of the discriminants can be dropped.
    """
    n, p = residuals.shape
    gram = residuals @ residuals.T
    trace = np.trace(gram)
    if trace == 0:
        # One example per class, or identical within-class measurements.
        return means.T
    t = np.sum((gram / trace) ** 2)
    numerator = t + 1
    denominator = (n + 1) * (t - 1 / p)
    if denominator <= numerator:
        return means.T
    shrinkage = numerator / denominator
    ridge = (shrinkage / (1 - shrinkage)) * (trace / p)
    gram.flat[:: n + 1] += ridge
    correction = solve(gram, residuals @ means.T, assume_a="pos")
    return means.T - residuals.T @ correction


def predict_target_baselines(calibration, labels, evaluation):
    """Equal-prior nearest-centroid and pooled OAS LDA using training rows only."""
    cal = np.asarray(calibration, dtype=np.float64)
    test = np.asarray(evaluation, dtype=np.float64)
    labels = np.asarray(labels)
    if cal.ndim != 2 or not all(cal.shape) or test.ndim != 2 or test.shape[1] != cal.shape[1]:
        raise ValueError("Calibration and evaluation must have the same nonempty feature axis")
    if labels.shape != (len(cal),) or not np.isfinite(cal).all() or not np.isfinite(test).all():
        raise ValueError("Provide finite feature matrices and one label per calibration row")
    classes, group = np.unique(labels, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("At least two calibration classes are required")
    origin = cal.mean(axis=0)
    train = cal - origin
    test = test - origin
    means = np.stack([train[group == j].mean(axis=0) for j in range(len(classes))])
    residuals = train - means[group]
    predictions = {}
    for name, directions in (("target_centroid", means.T), ("target_shrinkage_lda", _oas_directions(residuals, means))):
        scores = test @ directions - 0.5 * np.einsum("cp,pc->c", means, directions)
        predictions[name] = classes[scores.argmax(axis=1)]
    return predictions


def run_target_baselines(cache_dir, manifest_dir, output_dir, targets):
    for pid in targets:
        manifest = json.loads((manifest_dir / f"part-{pid}.json").read_text(encoding="utf-8"))
        target = load_subject(cache_dir, pid)
        budgets = sorted({cell["k"] for cell in manifest["cells"]})
        seeds = sorted({cell["seed"] for cell in manifest["cells"]})
        if manifest != freeze_target_split(target, budgets, seeds):
            raise ValueError(f"Frozen split disagrees with participant {pid}'s feature registry")
        evaluation = manifest["evaluation_indices"]
        rows = []
        for cell in manifest["cells"]:
            record = {"seed": cell["seed"], "k": cell["k"], "n_test": len(evaluation)}
            calibration = cell["calibration_indices"]
            if calibration is None:
                record.update(status="infeasible", shortfall_classes=cell["calibration_shortfall_classes"])
            else:
                transform = target.fit_whitener(calibration)
                train = target.transform(transform, rows=calibration)
                rms = _training_rms(train)
                test = target.transform(transform, rows=evaluation) / rms
                preds = predict_target_baselines(train / rms, target.labels[calibration], test)
                scores = {name: float(balanced_accuracy_score(target.labels[evaluation], pred)) for name, pred in preds.items()}
                record.update(status="ok", balanced_accuracy=scores)
            rows.append(record)
        _write_json(
            output_dir / f"fold-{pid}.json",
            {
                "target": pid,
                "manifest_sha256": manifest["manifest_sha256"],
                "evaluation_sha256": manifest["evaluation_sha256"],
                "cells": rows,
            },
        )
        print(f"Saved target-only scores for participant {pid} ({len(rows)} cells)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--targets", type=int, nargs="+", choices=PARTICIPANTS, default=PARTICIPANTS)
    args = parser.parse_args()
    run_target_baselines(args.cache_dir, args.manifest_dir, args.output_dir, args.targets)


if __name__ == "__main__":
    main()
