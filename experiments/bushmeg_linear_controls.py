"""Linear input and preprocessing controls with training-only penalty selection."""

from __future__ import annotations

import gc
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from neureptrace.bushmeg_protocol_features import fit_whitener

C_GRID = (0.001, 0.01, 0.1, 1.0)
CHUNK_SIZE = 128


def _indices(values, n, name):
    rows = np.asarray(values)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows) or len(np.unique(rows)) != len(rows) or rows.min() < 0 or rows.max() >= n:
        raise ValueError(f"{name} must contain distinct valid trial indices")
    return rows


def _fit_scaler(signals, rows):
    """Use exactly the channel moments that MNE estimates across trials and time."""
    scaler = StandardScaler()
    for start in range(0, len(rows), CHUNK_SIZE):
        block = np.asarray(signals[rows[start : start + CHUNK_SIZE]], dtype=np.float64)
        if not np.isfinite(block).all():
            raise ValueError("Training signals must be finite")
        scaler.partial_fit(block.transpose(0, 2, 1).reshape(-1, block.shape[1]))
    return scaler


def _channel_features(signals, dct_features, dc_scale, rows, representation, scaler):
    shape = signals.shape[1:] if representation == "raw" else dct_features.shape[1:]
    result = np.empty((len(rows), int(np.prod(shape))), dtype=np.float64)
    for start in range(0, len(rows), CHUNK_SIZE):
        selected = rows[start : start + CHUNK_SIZE]
        if representation == "raw":
            block = np.asarray(signals[selected], dtype=np.float64)
            block -= scaler.mean_[None, :, None]
            block /= scaler.scale_[None, :, None]
        else:
            block = np.asarray(dct_features[selected], dtype=np.float64)
            block -= dc_scale[None, :, None] * scaler.mean_[None, None, :]
            block /= scaler.scale_[None, None, :]
        if not np.isfinite(block).all():
            raise ValueError("Transformed features must be finite")
        result[start : start + len(selected)] = block.reshape(len(selected), -1)
    return result


def _white_features(dct_features, dc_scale, rows, whitener):
    # SubjectFeatures.transform rounds its output to float32 before the RMS fit.
    result = np.empty((len(rows), int(np.prod(dct_features.shape[1:]))), dtype=np.float32)
    for start in range(0, len(rows), CHUNK_SIZE):
        selected = rows[start : start + CHUNK_SIZE]
        centered = dct_features[selected] - dc_scale[:, None] * whitener.mean
        block = (centered @ whitener.matrix.T).reshape(len(selected), -1)
        if not np.isfinite(block).all():
            raise ValueError("Whitened features must be finite")
        result[start : start + len(selected)] = block
    return result


def _feature_pair(signals, dct_features, dc_scale, training, evaluation, representation, baseline_means=None):
    if representation == "dct-white":
        baseline = np.asarray(baseline_means)
        if baseline.shape != (len(signals), signals.shape[1]):
            raise ValueError("DCT whitening requires trial-by-channel baseline means")
        whitener = fit_whitener(baseline[training])
        train = _white_features(dct_features, dc_scale, training, whitener)
        scale = np.sqrt(np.einsum("ij,ij->", train, train, dtype=np.float64) / train.size)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Training feature RMS must be positive and finite")
        train /= scale
        test = _white_features(dct_features, dc_scale, evaluation, whitener)
        test /= scale
        # Preserve the paper's float32 feature rounding, then optimize in float64.
        return train.astype(np.float64), test.astype(np.float64)
    scaler = _fit_scaler(signals, training)
    return (
        _channel_features(signals, dct_features, dc_scale, training, representation, scaler),
        _channel_features(signals, dct_features, dc_scale, evaluation, representation, scaler),
    )


def _fit_model(features, labels, classes, penalty, model=None):
    observed, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if not np.array_equal(observed, classes):
        raise ValueError("Every training split must contain the same classes")
    if model is None:
        model = LogisticRegression(C=penalty, solver="lbfgs", tol=1e-6, max_iter=20_000, warm_start=True)
    else:
        model.set_params(C=penalty)
    weights = 128.0 / (len(classes) * counts[inverse])
    started = time.monotonic()
    print(f"Fitting linear model with shape {features.shape}, C={penalty}, dtype={features.dtype}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(features, labels, sample_weight=weights)
    print(f"Converged linear model in {int(np.max(model.n_iter_))} iterations, {time.monotonic() - started:.1f} seconds", flush=True)
    if not np.array_equal(model.classes_, classes):
        raise ValueError("Unexpected fitted class order")
    return model


def _probabilities(model, features, classes):
    probabilities = model.predict_proba(features)
    if probabilities.shape != (len(features), len(classes)) or not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("Invalid probability output")
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    return probabilities


def _select_penalty(signals, dct_features, dc_scale, labels, classes, train_rows, validation_rows, representation, baseline_means):
    train, validation = _feature_pair(signals, dct_features, dc_scale, train_rows, validation_rows, representation, baseline_means)
    best = (float("inf"), C_GRID[0])
    model = None
    for penalty in C_GRID:
        # Every warm start remains inside this single inner training split.
        model = _fit_model(train, labels[train_rows], classes, penalty, model)
        probabilities = _probabilities(model, validation, classes)
        loss = float(log_loss(labels[validation_rows], probabilities, labels=classes))
        if not np.isfinite(loss):
            raise ValueError("Nonfinite inner validation loss")
        best = min(best, (loss, penalty))
    return best[1], best[0]


def linear_control(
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
):
    """Select C on inner validation loss, refit on fit_rows, then score test_rows.

    The caller supplies the source-person or recording-segment partition.
    ``groups`` is accepted for the common experiment interface. All input rows
    refer to the same global trial order. Test labels enter only the final score.
    """
    del groups
    if representation not in ("raw", "dct", "dct-white"):
        raise ValueError("Unknown linear representation")
    if signals.ndim != 3 or not all(signals.shape) or dct_features.ndim != 3 or dct_features.shape[0] != len(signals) or dct_features.shape[2] != signals.shape[1]:
        raise ValueError("Signal and DCT arrays must have matching trials and channels")
    dc_scale = np.asarray(dc_scale)
    labels = np.asarray(labels)
    if labels.shape != (len(signals),) or dc_scale.shape != (dct_features.shape[1],) or not np.isfinite(dc_scale).all():
        raise ValueError("Label or DCT centering dimensions are inconsistent")
    fit = _indices(fit_rows, len(signals), "fit_rows")
    inner = _indices(inner_train_rows, len(signals), "inner_train_rows")
    validation = _indices(inner_validation_rows, len(signals), "inner_validation_rows")
    test = _indices(test_rows, len(signals), "test_rows")
    if np.intersect1d(fit, test).size or np.intersect1d(inner, validation).size or not np.isin(np.r_[inner, validation], fit).all():
        raise ValueError("Inner and outer evaluation rows must be disjoint from their training rows")
    classes = np.unique(labels[fit])
    if len(classes) != 16 or not np.array_equal(np.unique(labels[inner]), classes) or not np.isin(labels[validation], classes).all():
        raise ValueError("Expected the same 16 classes in each training split")
    selected, validation_loss = _select_penalty(signals, dct_features, dc_scale, labels, classes, inner, validation, representation, baseline_means)
    # Release the large inner raw matrices before allocating the full fit.
    gc.collect()
    train, held_out = _feature_pair(signals, dct_features, dc_scale, fit, test, representation, baseline_means)
    model = _fit_model(train, labels[fit], classes, selected)
    p = _probabilities(model, held_out, classes)
    loss = float(log_loss(labels[test], p, labels=classes))
    if not np.isfinite(loss):
        raise ValueError("Nonfinite test loss")
    return {
        "hits": int(np.count_nonzero(classes[p.argmax(axis=1)] == labels[test])),
        "log_loss": loss,
        "selected_C": float(selected),
        "selection_loss": validation_loss,
        "n_iter": int(np.max(model.n_iter_)),
    }
