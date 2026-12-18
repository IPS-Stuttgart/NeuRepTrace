"""Shared group iteration and probability metrics for ensembles and stacking."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss

from neureptrace.metrics import brier_score_multiclass, expected_calibration_error
from neureptrace.observations import _contains_kind


def _iter_metric_groups(frame: pd.DataFrame, columns: Sequence[str]) -> Iterator[tuple[dict[str, object], pd.DataFrame]]:
    if not columns:
        if not frame.empty:
            yield {}, frame
        return
    for key, group in frame.groupby(list(columns), dropna=False, sort=True):
        if len(columns) == 1 and not isinstance(key, tuple):
            key = (key,)
        yield dict(zip(columns, key, strict=True)), group


def _reject_array_scalar_control(value: object, *, name: str) -> None:
    if isinstance(value, (np.ndarray, pd.Series, pd.Index, pd.DataFrame)):
        raise ValueError(f"{name} must be a scalar, not an array.")


def _check_probabilities(values: object, *, context: str = "Probability values") -> None:
    if _contains_kind(values, "b"):
        raise ValueError(f"{context} must be numeric, not boolean.")
    if _contains_kind(values, "c"):
        raise ValueError(f"{context} must contain real-valued probabilities, not complex values.")


def _unit_weights(values: np.ndarray, *, name: str) -> np.ndarray:
    """Scale before summation so valid large weights cannot overflow."""
    if not np.isfinite(values).all() or (values < 0).any() or not (values > 0).any():
        raise ValueError(f"{name} must be finite non-negative values with positive sum.")
    scaled = values / values.max()
    return scaled / scaled.sum()


def _top_k_accuracy_from_label_values(
    probabilities: np.ndarray,
    true_labels: np.ndarray,
    label_values: Sequence[int],
    *,
    k: int,
) -> float:
    """Return top-k accuracy when probability columns use arbitrary label ids."""

    _check_probabilities(probabilities)
    if _contains_kind(true_labels, "b"):
        raise ValueError("true_labels values must be numeric, not boolean.")
    probabilities = np.asarray(probabilities, dtype=float)
    true_labels = np.asarray(true_labels, dtype=np.int64).reshape(-1)
    label_values_array = np.asarray(label_values, dtype=np.int64)
    if probabilities.ndim != 2:
        raise ValueError("probabilities must be a two-dimensional array.")
    if probabilities.shape[0] != true_labels.shape[0]:
        raise ValueError("probabilities and true_labels must contain the same number of rows.")
    if probabilities.shape[1] != label_values_array.shape[0]:
        raise ValueError("label_values must contain one label per probability column.")
    k = _validate_positive_integer(k, name="k")

    effective_k = min(k, probabilities.shape[1])
    top_positions = np.argsort(-probabilities, axis=1, kind="stable")[:, :effective_k]
    top_labels = label_values_array[top_positions]
    return float(np.mean(np.any(top_labels == true_labels[:, None], axis=1)))


def _validate_positive_integer(value: int, *, name: str) -> int:
    _reject_array_scalar_control(value, name=name)
    if isinstance(value, (bool, np.bool_, complex, np.complexfloating)):
        raise ValueError(f"{name} must be a positive integer.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if not np.isfinite(numeric) or numeric % 1.0 != 0.0 or numeric < 1.0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(numeric)


def _classification_metrics(probabilities: np.ndarray, true_positions: np.ndarray, *, ece_bins: int = 10) -> dict[str, float]:
    """Evaluate integer class positions in probability column order."""
    predictions = probabilities.argmax(axis=1)
    positions = np.arange(probabilities.shape[1])
    return {
        "accuracy": float(accuracy_score(true_positions, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(true_positions, predictions)),
        "top2_accuracy": _top_k_accuracy_from_label_values(probabilities, true_positions, positions, k=2),
        "top3_accuracy": _top_k_accuracy_from_label_values(probabilities, true_positions, positions, k=3),
        "log_loss": float(log_loss(true_positions, probabilities, labels=positions)),
        "brier": float(brier_score_multiclass(probabilities, true_positions)),
        "ece": float(expected_calibration_error(probabilities, true_positions, n_bins=ece_bins)),
    }
