"""Vary source cohort size at a fixed target budget across recording segments."""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from neureptrace.bushmeg_image_transfer import anchor_span, class_means, rotations, whitened_training_records
from neureptrace.bushmeg_paired_protocols import PARTICIPANTS, _training_rms, _write_json
from neureptrace.bushmeg_protocol_features import fit_source_template, load_subject
from neureptrace.bushmeg_protocol_splits import build_protocol_splits


def decoder(x, y):
    classes, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    weights = 128.0 / (len(classes) * counts[inverse])
    model = LogisticRegression(solver="newton-cg", tol=1e-11, max_iter=2000, C=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x, y, sample_weight=weights)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise RuntimeError("The fixed logistic fit exceeded its iteration budget")
    residual = model.predict_proba(x)
    residual[np.arange(len(y)), inverse] -= 1
    residual *= weights[:, None] / weights.sum()
    gradient = residual.T @ x + model.coef_ / weights.sum()
    model.objective_gradient_ = float(max(np.abs(gradient).max(), np.abs(residual.sum(0)).max()))
    model.fit_warning_count_ = len(caught)
    if model.objective_gradient_ > 1e-6:
        raise RuntimeError(f"Fixed logistic optimum not reached: {model.objective_gradient_}")
    return model


def fit_sources(xs, ys):
    model = fit_source_template(xs, ys)
    train = np.vstack([model.aligned_by_subject[p] for p in xs])
    labels = np.concatenate([ys[p] for p in xs])
    return model, decoder(train, labels)


def target_predictions(train, labels, evaluation, classes, diagnostics=None):
    """Exact L2 logistic fit in the centered training row span and target anchors for transfer."""
    train = np.asarray(train, dtype=np.float64)
    evaluation = np.asarray(evaluation, dtype=np.float64)
    anchors = class_means(train, labels, classes)
    center, basis, coords = anchor_span(anchors)
    train = train - center
    test = evaluation - center
    # Components perpendicular to every training row have optimal coefficient zero.
    vals, vecs = eigh(train @ train.T)
    keep = vals > vals[-1] * np.finfo(float).eps * max(train.shape)
    singular = np.sqrt(vals[keep])
    axes = vecs[:, keep]
    target_model = decoder(axes * singular, labels)
    if diagnostics is not None:
        diagnostics.update(target_gradient=target_model.objective_gradient_, target_warnings=target_model.fit_warning_count_)
    target_eval = (test @ train.T) @ (axes / singular)
    return target_model.predict(target_eval), (coords, test @ basis)


def predict_transfer(fit, target_geometry):
    model, readout = fit
    coords, evaluation = target_geometry
    transform = rotations(coords, model.template[None])[0]
    return readout.predict(evaluation @ transform + model.template.mean(0))


def rotated_manifests(target):
    if target.groups is None:
        raise ValueError("Rotating holdouts requires recording group identifiers")
    options = {
        "groups": target.groups,
        "sample_intervals": target.sampleinfo,
        "sample_clock_ids": target.groups if target.sampleinfo is not None else None,
        "budgets": [8],
        "seeds": range(5),
    }
    registry = int(target.participant), target.trial_ids, target.labels
    original = build_protocol_splits(*registry, **options)
    return [original] + [build_protocol_splits(*registry, **options, held_out_group=group) for group in np.unique(target.groups) if group != original["held_out_group"]]


def run(cache_dir, output, targets):
    subjects = {p: load_subject(cache_dir, p) for p in PARTICIPANTS}
    sources = whitened_training_records(subjects)
    labels = {p: s.labels for p, s in subjects.items()}
    for pid in targets:
        start = time.monotonic()
        target = subjects[pid]
        classes = np.unique(labels[pid])
        target_cells = []
        unavailable = []
        for position, manifest in enumerate(rotated_manifests(target)):
            e = manifest["evaluation_indices"]
            for cell in manifest["cells"]:
                c = cell["calibration_indices"]
                if c is None:
                    unavailable.append({"seed": cell["seed"], "k": cell["k"], "segment": manifest["held_out_group"], "shortfall_classes": cell["calibration_shortfall_classes"]})
                    continue
                white = target.fit_whitener(c)
                train = target.transform(white, rows=c)
                scale = _training_rms(train)
                diagnostics = {}
                pred, geometry = target_predictions(train / scale, target.labels[c], target.transform(white, rows=e) / scale, classes, diagnostics)
                record = {
                    **diagnostics,
                    "original": position == 0,
                    "segment": manifest["held_out_group"],
                    "evaluation_seed": manifest["evaluation_seed"],
                    "evaluation_hash": manifest["evaluation_sha256"],
                    "manifest_hash": manifest["manifest_sha256"],
                    "seed": cell["seed"],
                    "target_full": float(balanced_accuracy_score(target.labels[e], pred)),
                }
                target_cells.append((record, geometry, target.labels[e]))
        others = [p for p in subjects if p != pid]
        records = []
        for draw in range(3):
            rng = np.random.default_rng(np.random.SeedSequence([20261210, pid, draw]))
            order = rng.permutation(others)
            for size in sorted({s for s in (2, 4, 8, 16) if s < len(others)} | {len(others)}):
                if size == len(others) and draw:
                    continue
                chosen = sorted(order[:size].tolist())
                fit = fit_sources({p: sources[p] for p in chosen}, {p: labels[p] for p in chosen})
                if not np.array_equal(fit[0].classes, classes):
                    raise ValueError("Target anchors must match the source template class order")
                for cell, geometry, truth in target_cells:
                    pred = predict_transfer(fit, geometry)
                    records.append(
                        dict(
                            cell,
                            size=size,
                            draw=draw,
                            source_ids=chosen,
                            source_aligned=float(balanced_accuracy_score(truth, pred)),
                            source_gradient=fit[1].objective_gradient_,
                            source_warnings=fit[1].fit_warning_count_,
                        )
                    )
        _write_json(
            output / f"part-{pid}.json",
            {"participant": pid, "records": records, "infeasible_cells": unavailable, "seconds": time.monotonic() - start, "inputs": {p: s.sha256 for p, s in subjects.items()}},
        )
        print(f"Completed all source subsets and segments for participant {pid}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--targets", type=int, nargs="+", choices=PARTICIPANTS, default=PARTICIPANTS)
    options = parser.parse_args()
    run(options.cache_dir, options.output, options.targets)
