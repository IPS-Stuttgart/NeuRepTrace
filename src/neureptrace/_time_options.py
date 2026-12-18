"""Validation shared by time-resolved decoding entry points."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

_TRUE_STRINGS = {"1", "true", "t", "yes", "y", "on"}
_FALSE_STRINGS = {"0", "false", "f", "no", "n", "off"}


def _is_bool_scalar(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _bool_error(name: str) -> ValueError:
    return ValueError(f"{name} must be a boolean value.")


def _normalize_bool(value: Any, *, name: str) -> bool:
    """Normalize YAML/CLI-style boolean tokens while rejecting ambiguous truthiness."""

    if value is None:
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _TRUE_STRINGS:
            return True
        if normalized in _FALSE_STRINGS:
            return False
        raise _bool_error(name)
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise _bool_error(name)
        return _normalize_bool(value.item(), name=name)
    if isinstance(value, (int, np.integer)):
        if int(value) in {0, 1}:
            return bool(value)
        raise _bool_error(name)
    if isinstance(value, (float, np.floating)):
        if np.isfinite(value) and float(value) in {0.0, 1.0}:
            return bool(value)
        raise _bool_error(name)
    raise _bool_error(name)


def _validation_error(name: str) -> ValueError:
    return ValueError(f"{name} must contain finite numeric time values, not booleans or NaN/inf.")


def _coerce_sequence(value: Any, default: Sequence[float]) -> list[Any]:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return list(default)
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        return [part.strip() for chunk in text.split(",") for part in chunk.split() if part.strip()]
    if isinstance(value, np.ndarray):
        return value.reshape(-1).tolist()
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return list(value)
    return [value]


def _parse_validated_float_sequence(value: Any, default: Sequence[float], *, name: str) -> tuple[float, ...]:
    values = _coerce_sequence(value, default)
    if any(_is_bool_scalar(item) for item in values):
        raise _validation_error(name)
    try:
        parsed = tuple(float(item) for item in values)
    except (TypeError, ValueError) as exc:
        raise _validation_error(name) from exc
    if not parsed:
        raise ValueError("Expected at least one time value.")
    if not all(np.isfinite(item) for item in parsed):
        raise _validation_error(name)
    return parsed


def _normalize_temporal_train_window_value(value: Any) -> tuple[float, float] | None:
    if value is None:
        return None
    values = _coerce_sequence(value, ())
    if len(values) != 2:
        raise ValueError("temporal_train_window must contain exactly two finite numeric times: start and stop.")
    if any(_is_bool_scalar(item) for item in values):
        raise _validation_error("temporal_train_window")
    try:
        start, stop = (float(values[0]), float(values[1]))
    except (TypeError, ValueError) as exc:
        raise _validation_error("temporal_train_window") from exc
    if not np.isfinite(start) or not np.isfinite(stop):
        raise _validation_error("temporal_train_window")
    if stop < start:
        raise ValueError("temporal_train_window stop must be greater than or equal to start.")
    return start, stop
