"""Canonical probability-observation tables emitted by NeuRepTrace workflows."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from neureptrace._probability_labels import _numeric_probability_labels, _probability_sort_key
from neureptrace.observation_schema import DEFAULT_PROBABILITY_TOLERANCE

STANDARD_OBSERVATION_COLUMNS: tuple[str, ...] = (
    "subject",
    "session",
    "stream_id",
    "fold",
    "split_id",
    "seed",
    "decoder",
    "backend",
    "emission_mode",
    "train_time",
    "test_time",
    "time",
    "window_start",
    "window_stop",
    "sample_index",
    "sequence_id",
    "true_label",
    "true_class",
    "predicted_label",
    "predicted_class",
    "probability_true_class",
    "confidence",
    "is_correct",
    "calibration_fold",
    "preprocessing_hash",
    "model_hash",
)


def _stable_json_default(value: object) -> object:
    """Return a deterministic JSON representation for otherwise unsupported values."""
    if isinstance(value, np.ndarray):
        array = np.asarray(value)
        payload = {"dtype": array.dtype.str, "shape": list(array.shape)}
        if array.dtype.hasobject:
            payload["values"] = array.tolist()
        else:
            payload["content_sha256"] = hashlib.sha256(array.tobytes(order="C")).hexdigest()
        return {"__numpy_array__": payload}
    if isinstance(value, Iterator):
        return list(value)
    if isinstance(value, (set, frozenset)):
        return sorted(
            value,
            key=lambda item: json.dumps(
                item,
                sort_keys=True,
                default=_stable_json_default,
                separators=(",", ":"),
            ),
        )
    return str(value)


def stable_hash(payload: object, *, length: int = 16) -> str:
    """Return a deterministic short hash for model/preprocessing provenance."""
    encoded = json.dumps(payload, sort_keys=True, default=_stable_json_default, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:length]


def _duplicate_probability_labels(labels: Sequence[int]) -> list[int]:
    seen: set[int] = set()
    duplicates: list[int] = []
    for label in labels:
        if label in seen and label not in duplicates:
            duplicates.append(label)
        seen.add(label)
    return duplicates


def probability_columns(frame: pd.DataFrame) -> tuple[str, ...]:
    """Return ``prob_class_*`` columns in class-index order."""
    columns = tuple(sorted((column for column in frame.columns if isinstance(column, str) and column.startswith("prob_class_")), key=_probability_sort_key))
    labels = _numeric_probability_labels(columns)
    if labels is not None:
        duplicates = _duplicate_probability_labels(labels)
        if duplicates:
            raise ValueError(
                "prob_class_* columns must map to unique class labels; "
                f"duplicate label(s): {duplicates}."
            )
    return columns


def _value_at(values: Sequence[object] | np.ndarray | pd.Series | None, index: int, default: object = "") -> object:
    if values is None:
        return default
    if isinstance(values, pd.Series):
        value = values.iloc[index]
    else:
        value = values[index]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _contains_kind(values: object, kind: str) -> bool:
    """Check inputs before a float conversion can discard booleans or imaginary parts."""
    if isinstance(values, (list, tuple)):
        return any(_contains_kind(value, kind) for value in values)
    array = np.asarray(values)
    if array.dtype.kind == "O" and (isinstance(values, np.ndarray) or hasattr(values, "__array__")):
        return any(_contains_kind(value, kind) for value in array.flat)
    return array.dtype.kind == kind


def _probability_array(values: object, *, name: str = "Probability observations") -> np.ndarray:
    if _contains_kind(values, "b"):
        raise ValueError(f"{name} must be numeric, not boolean.")
    if _contains_kind(values, "c"):
        raise ValueError(f"{name} must be real-valued, not complex.")
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc


def _decoded_probabilities(values: object) -> np.ndarray:
    probabilities = _probability_array(values, name="from_decoded_fold probabilities")
    if probabilities.ndim != 2:
        raise ValueError("probabilities must have shape (n_samples, n_classes).")
    if not np.isfinite(probabilities).all():
        raise ValueError("from_decoded_fold probabilities must be finite.")
    if np.any(probabilities < 0.0):
        raise ValueError("from_decoded_fold probabilities must be non-negative.")
    if np.any(probabilities > 1.0):
        raise ValueError("from_decoded_fold probabilities must not exceed 1.0.")
    sums = probabilities.sum(axis=1)
    bad = np.flatnonzero(np.abs(sums - 1.0) > DEFAULT_PROBABILITY_TOLERANCE)
    if bad.size:
        raise ValueError(
            "from_decoded_fold probability rows must sum to 1.0 within tolerance "
            f"{DEFAULT_PROBABILITY_TOLERANCE:g}, example row sums: {sums[bad[:5]].tolist()}"
        )
    return probabilities


def _coerce_integer_vector(values: object, *, name: str) -> np.ndarray:
    """Validate labels and indices before conversion, including mixed Python lists."""
    prefix = f"from_decoded_fold {name}"
    if _contains_kind(values, "b"):
        raise ValueError(f"{prefix} must contain integer values, not boolean flags. Inputs must be integer-valued.")
    if _contains_kind(values, "c"):
        raise ValueError(f"{prefix} must contain real integer-valued values, not complex values.")
    array = np.asarray(values, dtype=object)
    shape_error = f"{prefix} must be a one-dimensional integer-valued vector."
    if array.ndim != 1:
        raise ValueError(shape_error)
    invalid = f"{prefix} must contain finite integer values. Inputs must be integer-valued."
    limits = np.iinfo(np.int_)
    result = np.empty(len(array), dtype=int)
    for index, value in enumerate(array):
        if isinstance(value, np.ndarray):
            if value.ndim != 0:
                raise ValueError(shape_error)
            value = value.item()
        try:
            integer = int(value)
            numeric = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(invalid) from exc
        if not int(limits.min) <= integer <= int(limits.max):
            raise ValueError(f"{prefix} values must fit the platform integer range.")
        if not np.isfinite(numeric) or numeric != integer:
            raise ValueError(invalid)
        result[index] = integer
    return result


def _validate_class_indices(values: np.ndarray, *, n_classes: int, name: str) -> None:
    if values.size == 0:
        return
    valid = (values >= 0) & (values < n_classes)
    if not bool(np.all(valid)):
        raise ValueError(f"{name} must contain class indices in [0, {n_classes - 1}].")


def _validate_nonnegative_indices(values: np.ndarray, *, name: str) -> None:
    if not bool(np.all(values >= 0)):
        raise ValueError(f"{name} must contain non-negative row indices.")


def _validate_lookup_bounds(indices: np.ndarray, *, lookup_length: int, index_name: str, lookup_name: str) -> None:
    if indices.size == 0:
        return
    max_index = int(indices.max(initial=-1))
    if max_index >= int(lookup_length):
        raise ValueError(f"{index_name} contains an index outside {lookup_name}: max {max_index} >= length {lookup_length}.")


def _validate_optional_lookup_bounds(indices: np.ndarray, values: Sequence[object] | np.ndarray | pd.Series | None, *, lookup_name: str) -> None:
    if values is None:
        return
    try:
        lookup_length = len(values)
    except TypeError as exc:
        raise ValueError(f"{lookup_name} must be an indexable sequence.") from exc
    _validate_lookup_bounds(indices, lookup_length=lookup_length, index_name="test_indices", lookup_name=lookup_name)


def _empty_or_missing(series: pd.Series) -> pd.Series:
    missing = series.isna()
    text = series.astype(object).astype(str).str.strip()
    missing |= text.eq("")
    return missing


@dataclass(frozen=True)
class ProbabilityObservationTable:
    """CSV-friendly table of held-out or stream-level class probabilities.

    The wrapper deliberately stays lightweight: workflows can continue to own
    their domain-specific rows, while this class supplies a shared provenance
    contract, canonical column ordering, validation, and file writing.
    """

    frame: pd.DataFrame

    @classmethod
    def empty(cls) -> "ProbabilityObservationTable":
        """Return an empty table with the canonical base columns."""
        return cls(pd.DataFrame(columns=STANDARD_OBSERVATION_COLUMNS))

    @classmethod
    def from_rows(cls, rows: Sequence[Mapping[str, object]]) -> "ProbabilityObservationTable":
        """Create a table from row dictionaries."""
        return cls(pd.DataFrame(list(rows)))

    @classmethod
    def concat(cls, tables: Sequence["ProbabilityObservationTable"]) -> "ProbabilityObservationTable":
        """Concatenate tables while preserving row order."""
        if not tables:
            return cls.empty()
        return cls(pd.concat([table.frame for table in tables], ignore_index=True))

    @classmethod
    def from_decoded_fold(
        cls,
        *,
        probabilities: np.ndarray,
        test_labels: Sequence[int] | np.ndarray,
        predictions: Sequence[int] | np.ndarray,
        class_names: Sequence[object],
        test_indices: Sequence[int] | np.ndarray,
        fold: int | str,
        decoder: str,
        backend: str,
        emission_mode: str,
        time: float,
        original_indices: Sequence[int] | np.ndarray | None = None,
        subject: str | None = None,
        session_values: Sequence[object] | np.ndarray | pd.Series | None = None,
        group_values: Sequence[object] | np.ndarray | pd.Series | None = None,
        split_id: str = "",
        seed: int | str | None = None,
        train_time: float | None = None,
        window_start: float | None = None,
        window_stop: float | None = None,
        calibration_fold: str | int | None = None,
        preprocessing_hash: str = "",
        model_hash: str = "",
    ) -> "ProbabilityObservationTable":
        """Build canonical rows from held-out fold predictions."""
        probabilities = _decoded_probabilities(probabilities)
        test_labels = _coerce_integer_vector(test_labels, name="test_labels")
        predictions = _coerce_integer_vector(predictions, name="predictions")
        test_indices = _coerce_integer_vector(test_indices, name="test_indices")
        if probabilities.shape[0] != len(test_labels) or probabilities.shape[0] != len(predictions) or probabilities.shape[0] != len(test_indices):
            raise ValueError("probabilities, labels, predictions, and test_indices must contain the same number of samples.")
        if probabilities.shape[1] != len(class_names):
            raise ValueError("class_names must match the number of probability columns.")
        n_classes = probabilities.shape[1]
        _validate_class_indices(test_labels, n_classes=n_classes, name="test_labels")
        _validate_class_indices(predictions, n_classes=n_classes, name="predictions")
        _validate_nonnegative_indices(test_indices, name="test_indices")
        if original_indices is not None:
            original_indices = np.asarray(original_indices)
            if original_indices.ndim == 0:
                raise ValueError("original_indices must be an indexable sequence.")
            _validate_lookup_bounds(test_indices, lookup_length=len(original_indices), index_name="test_indices", lookup_name="original_indices")
        _validate_optional_lookup_bounds(test_indices, session_values, lookup_name="session_values")
        _validate_optional_lookup_bounds(test_indices, group_values, lookup_name="group_values")

        rows: list[dict[str, object]] = []
        for local_position, filtered_index in enumerate(test_indices):
            true_label = int(test_labels[local_position])
            predicted_label = int(predictions[local_position])
            sample_index = _value_at(original_indices, int(filtered_index), default=int(filtered_index))
            row: dict[str, object] = {
                "subject": "" if subject is None else subject,
                "session": _value_at(session_values, int(filtered_index)),
                "fold": fold,
                "split_id": split_id,
                "seed": "" if seed is None else seed,
                "decoder": decoder,
                "backend": backend,
                "emission_mode": emission_mode,
                "train_time": float(time if train_time is None else train_time),
                "test_time": float(time),
                "time": float(time),
                "window_start": "" if window_start is None else float(window_start),
                "window_stop": "" if window_stop is None else float(window_stop),
                "sample_index": sample_index,
                "sequence_id": sample_index,
                "true_label": true_label,
                "true_class": str(class_names[true_label]),
                "predicted_label": predicted_label,
                "predicted_class": str(class_names[predicted_label]),
                "probability_true_class": float(probabilities[local_position, true_label]),
                "confidence": float(probabilities[local_position].max()),
                "is_correct": bool(predicted_label == true_label),
                "calibration_fold": "" if calibration_fold is None else calibration_fold,
                "preprocessing_hash": preprocessing_hash,
                "model_hash": model_hash,
            }
            if group_values is not None:
                row["group"] = _value_at(group_values, int(filtered_index))
            for class_index, class_name in enumerate(class_names):
                row[f"class_{class_index}"] = str(class_name)
                row[f"prob_class_{class_index}"] = float(probabilities[local_position, class_index])
            rows.append(row)
        return cls.from_rows(rows).standardized()

    @property
    def probability_columns(self) -> tuple[str, ...]:
        """Return probability columns in class-index order."""
        return probability_columns(self.frame)

    def standardized(self, *, defaults: Mapping[str, object] | None = None) -> "ProbabilityObservationTable":
        """Return a table with canonical provenance columns and ordering.

        Missing ``test_time`` and ``train_time`` are mirrored from ``time`` when
        available. Remaining missing canonical columns are filled from
        ``defaults`` or as empty strings.
        """
        result = self.frame.copy()
        defaults = dict(defaults or {})
        if "time" not in result.columns and "test_time" in result.columns:
            result["time"] = result["test_time"]
        if "test_time" not in result.columns and "time" in result.columns:
            result["test_time"] = result["time"]
        if "train_time" not in result.columns and "time" in result.columns:
            result["train_time"] = result["time"]
        for column in STANDARD_OBSERVATION_COLUMNS:
            fill_value = defaults.get(column, "")
            if column not in result.columns:
                result[column] = fill_value
                continue
            missing = _empty_or_missing(result[column])
            if bool(missing.any()):
                if fill_value == "" and result[column].dtype != object:
                    result[column] = result[column].astype(object)
                result.loc[missing, column] = fill_value
        for column, value in defaults.items():
            if column in STANDARD_OBSERVATION_COLUMNS:
                continue
            if column not in result.columns:
                result[column] = value
                continue
            missing = _empty_or_missing(result[column])
            if bool(missing.any()):
                result.loc[missing, column] = value
        ordered = [column for column in STANDARD_OBSERVATION_COLUMNS if column in result.columns]
        ordered.extend(column for column in result.columns if column not in ordered)
        return ProbabilityObservationTable(result.loc[:, ordered])

    def validate(self, **kwargs: object):
        """Validate the table with ``neureptrace.observation_schema``."""
        from neureptrace.observation_schema import validate_probability_observations

        return validate_probability_observations(self.frame, **kwargs)

    def to_csv(self, path: str | Path) -> None:
        """Write observations to CSV."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.frame.to_csv(path, index=False)
