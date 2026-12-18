"""Reject invalid probability numerics and preserve exact signed labels.

Pandas and NumPy treat booleans as numeric during coercion and silently discard
imaginary components when complex arrays are converted to ``float``. They also
commonly coerce integer-like values through ``float64``, which cannot distinguish
adjacent integer class identifiers above ``2**53``. Probability-observation
workflows must reject booleans and complex values without corrupting otherwise
valid signed integer labels.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from functools import wraps
from typing import Any

import numpy as np
import pandas as pd

from ._probability_labels import (
    _exact_integer_labels,
    _integer_probability_suffix,
    _label_values,
    _numeric_probability_labels,
    _probability_sort_key,
)

_PATCH_MARKER = "_neureptrace_response_window_bool_numeric_patch_installed"


def _is_bool_scalar(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _contains_boolean(values: object) -> bool:
    array = np.asarray(values)
    if array.dtype.kind == "b":
        return bool(array.size)
    if array.dtype == object:
        object_array = np.asarray(values, dtype=object)
        return any(_is_bool_scalar(value) for value in object_array.ravel())
    return False


def _contains_complex(values: object) -> bool:
    """Return whether a materialized numeric input contains complex values."""

    if isinstance(values, (complex, np.complexfloating)):
        return True
    array = np.asarray(values)
    if np.issubdtype(array.dtype, np.complexfloating):
        return bool(array.size)
    if array.dtype == object:
        object_array = np.asarray(values, dtype=object)
        return any(
            isinstance(value, (complex, np.complexfloating))
            for value in object_array.ravel()
        )
    return False


def _duplicate_probability_labels(labels: Sequence[int]) -> list[int]:
    seen: set[int] = set()
    duplicates: list[int] = []
    for label in labels:
        if label in seen and label not in duplicates:
            duplicates.append(label)
        seen.add(label)
    return duplicates


def _probability_columns(frame: pd.DataFrame) -> list[str]:
    columns = sorted(
        (
            column
            for column in frame.columns
            if isinstance(column, str) and column.startswith("prob_class_")
        ),
        key=_probability_sort_key,
    )
    if not columns:
        raise ValueError("Observation CSVs must contain probability columns named 'prob_class_*'.")
    labels = _numeric_probability_labels(columns)
    if labels is not None:
        duplicates = _duplicate_probability_labels(labels)
        if duplicates:
            raise ValueError(
                "prob_class_* columns must map to unique class labels; "
                f"duplicate label(s): {duplicates}."
            )
    return columns


def _class_names(frame: pd.DataFrame, prob_columns: Sequence[str]) -> list[str]:
    names: list[str] = []
    for index, column in enumerate(prob_columns):
        suffix = column.removeprefix("prob_class_")
        class_column = f"class_{suffix}"
        if class_column in frame.columns and frame[class_column].notna().any():
            names.append(str(frame[class_column].dropna().iloc[0]))
        else:
            names.append(suffix if _integer_probability_suffix(suffix) is not None else str(index))
    return names


def _validate_response_window_probability_frame(frame: pd.DataFrame) -> None:
    probability_values = frame.loc[:, _probability_columns(frame)].to_numpy()
    if _contains_complex(probability_values):
        raise ValueError(
            "Response-window probabilities must contain real-valued values, not complex values."
        )


def _guard_response_window_rows(original):
    @wraps(original)
    def guarded(observations: pd.DataFrame, *args, **kwargs):
        _validate_response_window_probability_frame(observations)
        return original(observations, *args, **kwargs)

    return guarded


def install() -> None:
    """Patch probability validation and exact signed label conversion."""

    temporal_model = importlib.import_module("neureptrace.temporal_model")
    temporal_smoothing = importlib.import_module("neureptrace.temporal_smoothing")
    response_window_ensemble = importlib.import_module("neureptrace.response_window_ensemble")

    if (
        getattr(temporal_model, _PATCH_MARKER, False)
        and getattr(temporal_smoothing, _PATCH_MARKER, False)
        and getattr(response_window_ensemble, _PATCH_MARKER, False)
    ):
        return

    if not getattr(temporal_model, _PATCH_MARKER, False):
        original_validate_probability_matrix = temporal_model._validate_probability_matrix

        @wraps(original_validate_probability_matrix)
        def _validate_probability_matrix(probabilities: np.ndarray) -> np.ndarray:
            if _contains_boolean(probabilities):
                raise ValueError("Probability observations must be numeric probabilities, not booleans.")
            if _contains_complex(probabilities):
                raise ValueError(
                    "Probability observations must contain real-valued probabilities, not complex values."
                )
            return original_validate_probability_matrix(probabilities)

        temporal_model._validate_probability_matrix = _validate_probability_matrix
        temporal_model.probability_columns = _probability_columns
        temporal_model._class_names = _class_names
        setattr(temporal_model, _PATCH_MARKER, True)

    if not getattr(temporal_smoothing, _PATCH_MARKER, False):
        original_numeric_label_values = temporal_smoothing._numeric_label_values

        @wraps(original_numeric_label_values)
        def _numeric_label_values(frame: pd.DataFrame, label_values: tuple[int, ...]) -> np.ndarray:
            if "true_label" not in frame.columns:
                raise ValueError("Temporal smoothing metrics require a true_label column.")
            labels = _exact_integer_labels(frame["true_label"], label_name="true_label")
            label_set = set(label_values)
            missing = sorted(set(int(label) for label in labels if int(label) not in label_set))
            if missing:
                raise ValueError(
                    f"true_label values must index prob_class_* labels {list(label_values)}; "
                    f"missing labels: {missing[:5]}."
                )
            return labels

        temporal_smoothing.probability_columns = temporal_model.probability_columns
        temporal_smoothing._class_names = temporal_model._class_names
        temporal_smoothing._label_values = _label_values
        temporal_smoothing._numeric_label_values = _numeric_label_values
        setattr(temporal_smoothing, _PATCH_MARKER, True)

    if not getattr(response_window_ensemble, _PATCH_MARKER, False):
        original_integer_label_values = response_window_ensemble._integer_label_values
        original_normalize_rows = response_window_ensemble._normalize_rows
        original_response_window_rows = response_window_ensemble._response_window_rows
        original_decoder_source_rows = (
            response_window_ensemble._decoder_source_oof_response_window_rows
        )

        @wraps(original_integer_label_values)
        def _integer_label_values(
            values: Sequence[object] | np.ndarray | pd.Series,
            *,
            n_classes: int | None = None,
        ) -> np.ndarray:
            labels = _exact_integer_labels(values, label_name="Response-window true_label")
            if n_classes is not None and bool(((labels < 0) | (labels >= int(n_classes))).any()):
                raise ValueError("Response-window true_label values must index prob_class_* columns.")
            return labels

        @wraps(original_normalize_rows)
        def _normalize_rows(probabilities: np.ndarray) -> np.ndarray:
            if _contains_complex(probabilities):
                raise ValueError(
                    "Response-window probabilities must contain real-valued values, not complex values."
                )
            return original_normalize_rows(probabilities)

        response_window_ensemble.probability_columns = temporal_model.probability_columns
        response_window_ensemble._label_values = _label_values
        response_window_ensemble._class_names = _class_names
        response_window_ensemble._integer_label_values = _integer_label_values
        response_window_ensemble._normalize_rows = _normalize_rows
        response_window_ensemble._response_window_rows = _guard_response_window_rows(
            original_response_window_rows
        )
        response_window_ensemble._decoder_source_oof_response_window_rows = (
            _guard_response_window_rows(original_decoder_source_rows)
        )
        setattr(response_window_ensemble, _PATCH_MARKER, True)


__all__ = ["install"]
