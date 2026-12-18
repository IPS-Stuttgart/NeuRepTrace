"""Exact signed class identifiers for probability observation workflows."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np
import pandas as pd

_MAX_EXACT_FLOAT_INTEGER = 2**53
_INT64_MIN = int(np.iinfo(np.int64).min)
_INT64_MAX = int(np.iinfo(np.int64).max)
_INT64_MIN_DECIMAL = Decimal(_INT64_MIN)
_INT64_MAX_DECIMAL = Decimal(_INT64_MAX)


def _exact_integer_label(value: Any, *, label_name: str) -> int:
    """Return one signed-64-bit label without a lossy float round-trip."""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"{label_name} values must be numeric integer labels, not booleans; "
            f"invalid values: [{value!r}]"
        )

    if isinstance(value, (int, np.integer)):
        integer = int(value)
        if integer < _INT64_MIN or integer > _INT64_MAX:
            raise ValueError(f"{label_name} values must fit signed 64-bit integers.")
        return integer

    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        if not np.isfinite(numeric):
            raise ValueError(f"{label_name} values must be numeric and non-missing.")
        if not numeric.is_integer():
            raise ValueError(f"{label_name} values must be integer-valued.")
        if abs(numeric) > _MAX_EXACT_FLOAT_INTEGER:
            raise ValueError(
                f"{label_name} values must be exact integer labels; values above 2**53 "
                "must be supplied as integers or decimal strings."
            )
        return int(numeric)

    text = str(value).strip()
    if not text:
        raise ValueError(f"{label_name} values must be numeric and non-missing.")
    try:
        numeric = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{label_name} values must be numeric and non-missing.") from exc
    if not numeric.is_finite():
        raise ValueError(f"{label_name} values must be numeric and non-missing.")
    integral = numeric.to_integral_value()
    if numeric != integral:
        raise ValueError(f"{label_name} values must be integer-valued.")
    if integral < _INT64_MIN_DECIMAL or integral > _INT64_MAX_DECIMAL:
        raise ValueError(f"{label_name} values must fit signed 64-bit integers.")
    return int(integral)


def _exact_integer_labels(
    values: Sequence[object] | np.ndarray | pd.Series,
    *,
    label_name: str,
) -> np.ndarray:
    return np.asarray(
        [_exact_integer_label(value, label_name=label_name) for value in pd.Series(values, dtype=object).tolist()],
        dtype=np.int64,
    )


def _integer_probability_suffix(suffix: str) -> int | None:
    """Parse a decimal integer suffix, including an optional sign."""

    text = str(suffix)
    digits = text[1:] if text[:1] in {"+", "-"} else text
    if not digits or not digits.isdigit():
        return None
    return int(text)


def _probability_sort_key(column: str) -> tuple[int, str]:
    suffix = column.removeprefix("prob_class_")
    label = _integer_probability_suffix(suffix)
    return (label, suffix) if label is not None else (10_000, suffix)


def _numeric_probability_labels(columns: Sequence[str]) -> tuple[int, ...] | None:
    labels = tuple(
        _integer_probability_suffix(column.removeprefix("prob_class_"))
        for column in columns
    )
    if any(label is None for label in labels):
        return None
    return tuple(int(label) for label in labels if label is not None)


def _label_values(prob_columns: Sequence[str]) -> tuple[int, ...]:
    labels = _numeric_probability_labels(prob_columns)
    if labels is None:
        return tuple(range(len(prob_columns)))
    return labels
