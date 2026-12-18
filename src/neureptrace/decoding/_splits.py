"""Preserve row-level class and group identifiers when splitting folds."""

from __future__ import annotations

from typing import Any

import numpy as np

from neureptrace._object_label_utils import values_equal


def _top_level_items(values: Any, *, name: str) -> list[object]:
    """Materialize one logical label or group identifier per input row."""

    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must contain one value per row, not a string scalar.")
    if isinstance(values, np.ndarray):
        array = np.asarray(values)
        if array.ndim == 0:
            return [array[()]]
        return [array[index] for index in range(array.shape[0])]
    try:
        return list(values)
    except TypeError as exc:
        raise ValueError(f"{name} must contain one value per row.") from exc


def _is_composite(value: object) -> bool:
    if isinstance(value, np.ndarray):
        return value.ndim > 0
    return isinstance(value, (tuple, list, dict))


def _stable_encode(items: list[object]) -> np.ndarray:
    """Dense-encode arbitrary row identifiers using semantic equality."""

    classes: list[object] = []
    encoded = np.empty(len(items), dtype=np.int64)
    for row_index, item in enumerate(items):
        for class_index, class_item in enumerate(classes):
            if values_equal(item, class_item):
                encoded[row_index] = class_index
                break
        else:
            encoded[row_index] = len(classes)
            classes.append(item)
    return encoded


def cv_vector(values: Any, *, name: str) -> np.ndarray:
    """Return a one-dimensional scalar vector suitable for sklearn splitters."""

    items = _top_level_items(values, name=name)
    if not items:
        return np.asarray([], dtype=np.int64)

    if not any(_is_composite(item) for item in items):
        array = np.asarray(items)
        if array.ndim == 1 and array.dtype != object:
            return array

    return _stable_encode(items)


def minimum_class_group_count(labels_array: np.ndarray, groups_array: np.ndarray) -> int:
    if labels_array.shape[0] != groups_array.shape[0]:
        raise ValueError("labels and groups must contain the same number of rows.")
    class_group_counts = [
        int(np.unique(groups_array[labels_array == label]).shape[0])
        for label in np.unique(labels_array)
    ]
    return min(class_group_counts, default=0)
