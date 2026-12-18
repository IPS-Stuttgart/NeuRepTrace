"""Shared estimator-output validation. Hard labels cannot repair a log score."""

from __future__ import annotations

import numpy as np


def real_scores(values) -> np.ndarray:
    """Check scores before clipping, which could conceal infinite margins."""
    array = np.asarray(values)
    if array.dtype.kind in "bc":
        raise ValueError("Decision scores must be real numbers, not booleans or complex values.")
    scores = np.asarray(array, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Decision scores must contain only finite values.")
    return scores


def binary_logits(margins) -> np.ndarray:
    """Two logits with the supplied difference, preserving the binary odds."""
    half = real_scores(margins).reshape(-1) / 2
    return np.column_stack((-half, half))


def validated_probabilities(values, features, classes=None, *, tolerance=1e-6) -> np.ndarray:
    """Accept numerical roundoff only. Never replace a failed forecast."""
    array = np.asarray(values)
    if array.dtype.kind in "bc":
        raise ValueError("predict_proba output must contain real probabilities.")
    matrix = np.asarray(array, dtype=float)
    if matrix.ndim != 2 or not matrix.shape[1]:
        raise ValueError("predict_proba output must be a two-dimensional matrix with class columns.")
    if matrix.shape[0] != (features.shape[0] if hasattr(features, "shape") else len(features)):
        raise ValueError("predict_proba output must contain one row per feature row.")
    if classes is not None and matrix.shape[1] != len(classes):
        raise ValueError("predict_proba output width must match model.classes_.")
    if not np.isfinite(matrix).all():
        raise ValueError("predict_proba output must contain only finite values.")
    if (matrix < -tolerance).any() or (matrix > 1 + tolerance).any():
        raise ValueError("predict_proba output values must lie between 0 and 1.")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=tolerance, rtol=0.0):
        raise ValueError("predict_proba output rows must sum to 1.")
    clipped = np.clip(matrix, 0.0, 1.0)
    return clipped / clipped.sum(axis=1, keepdims=True)


def decision_weights(model, features, classes):
    """Align the estimator's score columns later, before final normalization."""
    scores = real_scores(model.decision_function(features))
    model_classes = np.asarray(getattr(model, "classes_", ()), dtype=object)
    if scores.ndim == 1 or (scores.ndim == 2 and scores.shape[1] == 1):
        if not model_classes.size:
            if len(classes) != 2:
                raise ValueError("Binary decision_function alignment requires model.classes_ when the global class set is not binary.")
            model_classes = classes
        if len(model_classes) != 2:
            raise ValueError("One-dimensional decision_function output requires exactly two model classes.")
        scores = binary_logits(scores)
    elif scores.ndim == 2:
        if not model_classes.size:
            if scores.shape[1] != len(classes):
                raise ValueError("Multiclass decision_function alignment requires model.classes_ when output width differs from the global class count.")
            model_classes = classes
    else:
        raise ValueError("decision_function output must be one- or two-dimensional.")
    if scores.shape[0] != (features.shape[0] if hasattr(features, "shape") else len(features)):
        raise ValueError("decision_function output must contain one row per feature row.")
    if scores.shape[1] != len(model_classes):
        raise ValueError("decision_function output width must match model.classes_.")
    shifted = scores - scores.max(axis=1, keepdims=True)
    return np.exp(np.clip(shifted, -50.0, 50.0)), model_classes


def probabilities_or_none(model, features) -> np.ndarray | None:
    """Read probabilities or convert class scores, leaving prediction-only models explicit."""
    if hasattr(model, "predict_proba"):
        return validated_probabilities(model.predict_proba(features), features, getattr(model, "classes_", None))
    if hasattr(model, "decision_function"):
        scores = real_scores(model.decision_function(features))
        if scores.ndim == 1 or (scores.ndim == 2 and scores.shape[1] == 1):
            scores = binary_logits(scores)
        elif scores.ndim != 2:
            raise ValueError("decision_function output must be one- or two-dimensional.")
        shifted = scores - scores.max(axis=1, keepdims=True)
        weights = np.exp(np.clip(shifted, -50.0, 50.0))
        return validated_probabilities(weights / weights.sum(axis=1, keepdims=True), features, getattr(model, "classes_", None))
    return None
