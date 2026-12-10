"""Fit the planned BUSH-MEG pooling, alternative alignment and sensitivity models."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.linalg import svd
from sklearn.metrics import balanced_accuracy_score

from neureptrace.bushmeg_budget_pooling import PooledReadout
from neureptrace.bushmeg_paired_protocols import (
    PARTICIPANTS,
    _training_rms,
    _write_json,
    freeze_target_split,
)
from neureptrace.bushmeg_protocol_controls import _fit_decoder
from neureptrace.bushmeg_protocol_features import fit_source_template, load_subject
from neureptrace.decoding import source_alignment
from neureptrace.decoding.hyperalignment import (
    fit_projection_to_hyperalignment,
    transform_with_projection,
)
from neureptrace.decoding.mcca_target import fit_target_mcca_projection
from neureptrace.decoding.target_subspace import fit_target_subspace_readouts

BUDGETS = (1, 2, 4, 8, 16)
SEEDS = tuple(range(5))


def training_pca(train, evaluation=None, cap=96):
    """Use only the training matrix for the centered PCA basis and retained rank."""
    data = np.asarray(train, dtype=np.float64)
    center = data.mean(axis=0)
    centered = data - center
    _, s, axes = svd(centered, full_matrices=False, check_finite=False)
    rank = int(np.sum(s > s[0] * np.finfo(float).eps * max(data.shape)))
    size = min(rank, cap)
    if size < 1:
        raise ValueError("No nonzero training PCA direction")
    basis = axes[:size].T
    test = None if evaluation is None else (evaluation - center) @ basis
    return centered @ basis, test, size


def _auxiliary_model(features, labels, classes, method):
    means = {pid: np.stack([x[labels[pid] == c].mean(axis=0, dtype=np.float64) for c in classes]) for pid, x in features.items()}
    config = source_alignment.source_alignment_config(method=method, anchor_mode="class_mean", components=len(classes) - 1)
    fitted = source_alignment._fit_source_alignment_model(
        means,
        {p: classes for p in means},
        config=config,
        sample_mode="class_mean",
        external_anchor_mode=False,
    )
    transformed = np.concatenate([fitted.model.transform(p, x) for p, x in features.items()])
    decoder = _fit_decoder(transformed, np.concatenate(list(labels.values())), classes)
    return fitted.model, config, decoder


def _sensitivity_features(source_x, source_y):
    template = fit_source_template(source_x, source_y)
    return (
        template.template,
        np.vstack(list(template.aligned_by_subject.values())),
        np.concatenate(list(source_y.values())),
    )


def _run_fold(
    stage,
    sources,
    source_labels,
    pca_sources,
    subject,
    manifest,
    output,
    device,
    receipt,
):
    pid = int(subject.participant)
    source_x = {p: x for p, x in sources.items() if p != pid}
    source_y = {p: source_labels[p] for p in source_x}
    labels = np.concatenate(list(source_y.values()))
    classes = np.unique(labels)
    y_test = subject.labels[manifest["evaluation_indices"]]
    ev = manifest["evaluation_indices"]
    if stage == "pooling":
        pooled = PooledReadout(np.vstack(list(source_x.values())), labels, classes, device=device)
    elif stage == "alignment":
        variants = {kind: _auxiliary_model(source_x, source_y, classes, kind) for kind in ("hyperalignment", "mcca")}
    elif stage == "sensitivity":
        projected = {p: x for p, x in pca_sources.items() if p != pid}
        pca_model = _sensitivity_features(projected, source_y)
        scaled_model = _sensitivity_features(source_x, source_y)
    else:
        raise ValueError(f"Unknown stage {stage}")
    records = []
    for cell in manifest["cells"]:
        seed, k = cell["seed"], cell["k"]
        cell_path = output / "cells" / f"part-{pid}-seed-{seed}-k-{k}.json"
        if cell_path.exists():
            saved = json.loads(cell_path.read_text())
            if saved["receipt"] != receipt or saved["manifest_sha256"] != manifest["manifest_sha256"]:
                raise ValueError(f"Stale cell {cell_path}")
            if (saved["cell"]["seed"], saved["cell"]["k"]) != (seed, k):
                raise ValueError(f"Checkpoint cell does not match its calibration draw and budget: {cell_path}")
            records.append(saved["cell"])
            continue
        start = time.perf_counter()
        rows = cell["calibration_indices"]
        if rows is None:
            raise ValueError(f"Unavailable matched calibration cell: {pid}/{seed}/{k}")
        w = subject.fit_whitener(rows)
        train = subject.transform(w, rows=rows)
        scale = _training_rms(train)
        train, test = train / scale, subject.transform(w, rows=ev) / scale
        y = subject.labels[rows]
        probabilities = {}
        diagnostics = {}
        if stage == "pooling":
            for name, share in (
                ("ordinary_pool", len(rows) / (len(rows) + len(labels))),
                ("equal_pool", 0.5),
            ):
                # Each optimizer starts from zero, including after a checkpoint
                # resume. Only rows in this cell may influence the fitted model.
                coefficients, diag = pooled.fit(train, y, share)
                probabilities[name] = pooled.predict(coefficients, test)
                diagnostics[name] = diag | {"target_weight_share": share}
        elif stage == "alignment":
            anchors = np.stack([train[y == c].mean(axis=0, dtype=np.float64) for c in classes])
            for kind, (model, config, decoder) in variants.items():
                if kind == "mcca":
                    projection = fit_target_mcca_projection(anchors, model, regularization=config.mcca_regularization)
                    transformed = projection.transform(test)
                else:
                    projection = fit_projection_to_hyperalignment(anchors, template=model.template)
                    transformed = transform_with_projection(test, projection)
                probabilities[kind] = decoder.predict_proba(transformed)
                diagnostics[kind] = {
                    "components": model.n_components,
                    "source_iterations": int(max(decoder.n_iter_)),
                }
        else:
            pca_cal, pca_eval, rank = training_pca(train, test)
            for name, fit_model, cal, evaluation in (
                ("pca", pca_model, pca_cal, pca_eval),
                ("scaled", scaled_model, train, test),
            ):
                template, aligned, ys = fit_model
                fit = fit_target_subspace_readouts(
                    aligned,
                    ys,
                    template,
                    cal,
                    y,
                    evaluation,
                    classes=classes,
                    scale_coordinates=name == "scaled",
                )
                if not all(fit.diagnostics["converged"].values()):
                    raise ValueError(f"Unconverged sensitivity for {pid}/{seed}/{k}")
                if name == "pca" and (fit.diagnostics["rotation_probability_error"] > 1e-6 or (fit.diagnostics["one_shot_probability_error"] or 0) > 1e-6):
                    raise ValueError(f"PCA rotation invariance failed {pid}/{seed}/{k}")
                probabilities.update({f"{name}_{method}": prob for method, prob in fit.probabilities.items()})
                diagnostics[name] = {
                    key: fit.diagnostics[key]
                    for key in (
                        "rotation_probability_error",
                        "one_shot_probability_error",
                        "ranks",
                        "iterations",
                    )
                }
            diagnostics["target_pca_dimensions"] = rank
        scores = {name: float(balanced_accuracy_score(y_test, classes[proba.argmax(axis=1)])) for name, proba in probabilities.items()}
        record = {
            "seed": seed,
            "k": k,
            "status": "ok",
            "balanced_accuracy": scores,
            "diagnostics": diagnostics,
            "probability_sha256": {name: hashlib.sha256(proba.tobytes()).hexdigest() for name, proba in probabilities.items()},
            "seconds": time.perf_counter() - start,
        }
        records.append(record)
        _write_json(
            cell_path,
            {
                "receipt": receipt,
                "manifest_sha256": manifest["manifest_sha256"],
                "cell": record,
            },
        )
        if k == 16:
            print(f"{stage} target {pid}: completed calibration draw {seed}", flush=True)
    _write_json(
        output / f"fold-{pid}.json",
        {
            "target": pid,
            "receipt": receipt,
            "evaluation_sha256": manifest["evaluation_sha256"],
            "manifest_sha256": manifest["manifest_sha256"],
            "cells": records,
        },
    )


def run(stage, cache, manifest_dir, output, targets, device):
    subjects = {p: load_subject(cache, p) for p in PARTICIPANTS}
    modules = [
        Path(__file__),
        Path(__file__).with_name("bushmeg_paired_protocols.py"),
        Path(__file__).with_name("bushmeg_protocol_splits.py"),
        Path(__file__).with_name("bushmeg_protocol_features.py"),
        Path(__file__).parent / "decoding" / "target_subspace.py",
    ]
    if stage == "pooling":
        modules.append(Path(__file__).with_name("bushmeg_budget_pooling.py"))
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
    }
    if device == "cuda":
        import cupy

        versions.update(cupy=cupy.__version__, cuda_runtime=cupy.cuda.runtime.runtimeGetVersion())
    provenance = {
        "stage": stage,
        "device": device,
        "versions": versions,
        "data": {str(p): s.sha256 for p, s in subjects.items()},
        "modules": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in modules},
    }
    if stage == "pooling":
        provenance["initialization"] = "independent zero coefficients for every cell and weighting"
    receipt = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    provenance_path = output / "provenance.json"
    if provenance_path.exists() and json.loads(provenance_path.read_text()) != provenance:
        raise ValueError("Existing output provenance differs from the requested run")
    _write_json(provenance_path, provenance)
    sources, labels = {}, {}
    for p, s in subjects.items():
        x = s.transform(s.fit_whitener(np.arange(len(s.labels))))
        sources[p] = x / _training_rms(x)
        labels[p] = s.labels
    pca_sources = {p: training_pca(x)[0] for p, x in sources.items()} if stage == "sensitivity" else {}
    for p in targets:
        manifest = freeze_target_split(subjects[p], BUDGETS, SEEDS)
        if manifest != json.loads((manifest_dir / f"part-{p}.json").read_text()):
            raise ValueError(f"Mismatch with the primary frozen manifest for {p}")
        dest = output / f"fold-{p}.json"
        if dest.exists():
            previous = json.loads(dest.read_text())
            if previous["receipt"] != receipt or previous["manifest_sha256"] != manifest["manifest_sha256"]:
                raise ValueError(f"Stale fold {dest}")
            continue
        print(f"Starting {stage} target {p}", flush=True)
        _run_fold(
            stage,
            sources,
            labels,
            pca_sources,
            subjects[p],
            manifest,
            output,
            device,
            receipt,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pooling", "alignment", "sensitivity"])
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--targets", type=int, nargs="+", default=PARTICIPANTS, choices=PARTICIPANTS)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    run(
        args.stage,
        args.cache_dir,
        args.manifest_dir,
        args.output_dir,
        args.targets,
        args.device,
    )


if __name__ == "__main__":
    main()
