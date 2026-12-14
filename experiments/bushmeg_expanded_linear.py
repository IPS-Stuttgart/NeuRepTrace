"""Expanded, resumable training-only penalty selection for the BUSH-MEG controls.

Each caller-provided checkpoint directory belongs to one fold and representation
inside the controller's data/code-fingerprinted private cache. Only validation
losses and iteration counts are persisted here. Each C starts a fresh optimizer,
so interrupted and uninterrupted grids fit the same independent candidates.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
from numbers import Real
import os
from pathlib import Path
import tempfile

import numpy as np
from sklearn.metrics import log_loss

import bushmeg_linear_controls as base

C_GRID = (1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
SCHEMA = 1


def _context_hash(signals, dct_features, dc_scale, labels, fit, inner, validation, representation, baseline_means):
    # The controller fingerprints signal contents and implementation versions.
    # This additional check prevents accidental reuse across folds or scalers.
    # Neither held-out labels nor held-out feature values enter the selection.
    context = {
        "representation": representation,
        "signal_shape": list(signals.shape),
        "signal_dtype": str(signals.dtype),
        "dct_shape": list(dct_features.shape),
        "dct_dtype": str(dct_features.dtype),
        "baseline_shape": list(np.shape(baseline_means)) if baseline_means is not None else None,
        "dc_scale": dc_scale.tolist(),
        "fit_rows": fit.tolist(),
        "inner_train_rows": inner.tolist(),
        "inner_validation_rows": validation.tolist(),
        "training_labels": labels[fit].tolist(),
    }
    payload = json.dumps(context, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _load_checkpoint(path, context, c_grid):
    if not path.exists():
        return []
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Invalid validation checkpoint") from exc
    keys = {"schema", "context_sha256", "grid", "completed"}
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError("Invalid validation checkpoint schema")
    if type(value["schema"]) is not int or value["schema"] != SCHEMA:
        raise ValueError("Unsupported validation checkpoint schema")
    if value["context_sha256"] != context:
        raise ValueError("Validation checkpoint does not match the training context")
    grid = value["grid"]
    if not isinstance(grid, list) or not all(_number(c) for c in grid) or grid != list(c_grid):
        raise ValueError("Validation checkpoint does not match the fixed C grid")
    completed = value["completed"]
    if not isinstance(completed, list) or len(completed) > len(c_grid):
        raise ValueError("Invalid completed validation candidates")
    normalized = []
    for penalty, row in zip(c_grid, completed):
        if not isinstance(row, dict) or set(row) != {"C", "log_loss", "n_iter"}:
            raise ValueError("Invalid validation candidate schema")
        if not _number(row["C"]) or row["C"] != penalty:
            raise ValueError("Validation candidates must be a distinct ordered prefix of the C grid")
        if not _number(row["log_loss"]) or row["log_loss"] < 0:
            raise ValueError("Invalid validation loss in checkpoint")
        if type(row["n_iter"]) is not int or not 0 <= row["n_iter"] <= 20_000:
            raise ValueError("Invalid iteration count in validation checkpoint")
        normalized.append({"C": float(penalty), "log_loss": float(row["log_loss"]), "n_iter": row["n_iter"]})
    return normalized


def _save_checkpoint(path, context, c_grid, completed):
    payload = {"schema": SCHEMA, "context_sha256": context, "grid": list(c_grid), "completed": completed}
    descriptor, temporary = tempfile.mkstemp(prefix=".selection-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), 0o600)
            json.dump(payload, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _select_penalty(signals, dct_features, dc_scale, labels, classes, fit, inner, validation, representation, baseline_means, checkpoint_dir, c_grid):
    context = _context_hash(signals, dct_features, dc_scale, labels, fit, inner, validation, representation, baseline_means)
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory.chmod(0o700)
    path = directory / "selection.json"
    completed = _load_checkpoint(path, context, c_grid)
    if len(completed) < len(c_grid):
        train, held_out = base._feature_pair(signals, dct_features, dc_scale, inner, validation, representation, baseline_means)
        for penalty in c_grid[len(completed) :]:
            # Fresh starts make every candidate independent of resume history.
            model = base._fit_model(train, labels[inner], classes, penalty)
            probabilities = base._probabilities(model, held_out, classes)
            loss = float(log_loss(labels[validation], probabilities, labels=classes))
            if not np.isfinite(loss) or loss < 0:
                raise ValueError("Nonfinite or negative inner validation loss")
            completed.append({"C": float(penalty), "log_loss": loss, "n_iter": int(np.max(model.n_iter_))})
            _save_checkpoint(path, context, c_grid, completed)
            del model, probabilities
    best = min(completed, key=lambda row: (row["log_loss"], row["C"]))
    return best["C"], best["log_loss"], completed


def expanded_linear_control(
    signals,
    dct_features,
    dc_scale,
    labels,
    groups,
    fit_rows,
    inner_train_rows,
    inner_validation_rows,
    test_rows,
    representation,
    *,
    baseline_means=None,
    checkpoint_dir,
    c_grid=C_GRID,
):
    """Select over the fixed expanded grid, refit on fit_rows, and score test_rows.

    The controller must isolate ``checkpoint_dir`` by its data/code fingerprint,
    fold and representation, with one writer per directory. The small context
    digest here checks fold membership and training labels without rereading
    gigabytes of already-fingerprinted signal data. A complete grid skips inner
    feature allocation and fitting on resume. The final model always starts
    fresh, and its test result is left to the controller's outer checkpoint.
    A protocol-specific ``c_grid`` must be fixed by the caller before execution.
    """
    del groups
    c_grid = tuple(c_grid)
    if len(c_grid) < 2 or not all(_number(c) and c > 0 for c in c_grid) or any(b <= a for a, b in zip(c_grid, c_grid[1:])):
        raise ValueError("The fixed C grid must contain distinct ascending positive finite values")
    c_grid = tuple(float(c) for c in c_grid)
    if representation not in ("raw", "dct", "dct-white"):
        raise ValueError("Unknown linear representation")
    if signals.ndim != 3 or not all(signals.shape) or dct_features.ndim != 3 or dct_features.shape[0] != len(signals) or dct_features.shape[2] != signals.shape[1]:
        raise ValueError("Signal and DCT arrays must have matching trials and channels")
    dc_scale = np.asarray(dc_scale)
    labels = np.asarray(labels)
    if labels.shape != (len(signals),) or dc_scale.shape != (dct_features.shape[1],) or not np.isfinite(dc_scale).all():
        raise ValueError("Label or DCT centering dimensions are inconsistent")
    fit = base._indices(fit_rows, len(signals), "fit_rows")
    inner = base._indices(inner_train_rows, len(signals), "inner_train_rows")
    validation = base._indices(inner_validation_rows, len(signals), "inner_validation_rows")
    test = base._indices(test_rows, len(signals), "test_rows")
    if np.intersect1d(fit, test).size or np.intersect1d(inner, validation).size or not np.isin(np.r_[inner, validation], fit).all():
        raise ValueError("Inner and outer evaluation rows must be disjoint from their training rows")
    classes = np.unique(labels[fit])
    if len(classes) != 16 or not np.array_equal(np.unique(labels[inner]), classes) or not np.isin(labels[validation], classes).all():
        raise ValueError("Expected the same 16 classes in each training split")
    selected, validation_loss, validation_grid = _select_penalty(
        signals, dct_features, dc_scale, labels, classes, fit, inner, validation, representation, baseline_means, checkpoint_dir, c_grid
    )
    gc.collect()
    train, held_out = base._feature_pair(signals, dct_features, dc_scale, fit, test, representation, baseline_means)
    model = base._fit_model(train, labels[fit], classes, selected)
    probabilities = base._probabilities(model, held_out, classes)
    loss = float(log_loss(labels[test], probabilities, labels=classes))
    if not np.isfinite(loss) or loss < 0:
        raise ValueError("Nonfinite or negative test loss")
    return {
        "hits": int(np.count_nonzero(classes[probabilities.argmax(axis=1)] == labels[test])),
        "log_loss": loss,
        "selected_C": float(selected),
        "selection_loss": validation_loss,
        "n_iter": int(np.max(model.n_iter_)),
        "selection_boundary": "low" if selected == c_grid[0] else "high" if selected == c_grid[-1] else "interior",
        "c_grid": list(c_grid),
        "validation_grid": validation_grid,
    }
