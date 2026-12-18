from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from neureptrace._object_label_utils import values_equal
from neureptrace.decoding._probabilities import binary_logits
from neureptrace.decoding.windowed import WindowedModelBundle, transform_window_features


def _object_label_vector(labels: Sequence[object]) -> np.ndarray:
    values = list(labels)
    vector = np.empty(len(values), dtype=object)
    for index, label in enumerate(values):
        vector[index] = label
    return vector


def _as_python_scalar(value: object) -> object:
    if isinstance(value, (np.datetime64, np.timedelta64)) and bool(np.isnat(value)):
        return value
    return value.item() if isinstance(value, np.generic) else value


def _is_composite_label(label: object) -> bool:
    return isinstance(label, (list, tuple, np.ndarray)) and not isinstance(label, (str, bytes))


def _coerce_composite_label(label: object) -> object:
    """Canonicalize sequence-valued labels without splitting them into classes."""

    if isinstance(label, np.generic):
        return _as_python_scalar(label)
    if isinstance(label, np.ndarray):
        array = label.astype(object, copy=False)
        if array.ndim == 0:
            return _as_python_scalar(array[()])
        flat = array.reshape(-1)
        if flat.size == 1:
            return _as_python_scalar(flat[0])
        return tuple(_coerce_composite_label(value) for value in flat.tolist())
    if isinstance(label, list):
        return tuple(_coerce_composite_label(value) for value in label)
    if isinstance(label, tuple):
        return tuple(_coerce_composite_label(value) for value in label)
    return label


def _row_label_vector(labels: np.ndarray) -> np.ndarray:
    array = labels.astype(object, copy=False)
    if array.ndim == 0:
        return _object_label_vector([_coerce_composite_label(array[()])])
    if array.ndim == 1:
        values = array.tolist()
        if any(_is_composite_label(value) for value in values):
            return _object_label_vector(_coerce_composite_label(value) for value in values)
        return labels.ravel()

    rows = array.reshape(array.shape[0], -1)
    if rows.shape[1] == 1:
        return _object_label_vector(_coerce_composite_label(row[0]) for row in rows)
    return _object_label_vector(tuple(_coerce_composite_label(value) for value in row.tolist()) for row in rows)


def _label_vector(labels: Sequence | np.ndarray) -> np.ndarray:
    """Return a one-dimensional class-label vector without splitting composite labels."""

    if isinstance(labels, np.ndarray):
        return _row_label_vector(labels)

    if isinstance(labels, (str, bytes)):
        return np.asarray([labels])

    try:
        items = list(labels)
    except TypeError:
        return np.asarray([labels])

    if any(_is_composite_label(label) for label in items):
        return _object_label_vector(_coerce_composite_label(label) for label in items)
    return np.asarray(items).ravel()


def _labels_equal(left: object, right: object) -> bool:
    return values_equal(left, right)


def _label_matches(classes: np.ndarray, target: object) -> np.ndarray:
    return np.asarray([_labels_equal(label, target) for label in _label_vector(classes)], dtype=bool)


def _unique_label_vector(labels: Sequence | np.ndarray) -> np.ndarray:
    vector = _label_vector(labels)
    if vector.dtype != object:
        return np.unique(vector)

    unique: list[object] = []
    for label in vector:
        if not any(_labels_equal(label, existing) for existing in unique):
            unique.append(label)
    return _object_label_vector(unique)


def _materialize_score_values(values: object) -> object:
    """Materialize nested iterables once so validation cannot consume generators."""

    if isinstance(values, np.ndarray) or isinstance(values, (str, bytes)):
        return values
    if hasattr(values, "__array__") or not isinstance(values, Iterable):
        return values
    return [_materialize_score_values(value) for value in values]


def _score_values_contain_boolean(values: object) -> bool:
    """Return whether score output contains Boolean flags at any nesting depth."""

    if isinstance(values, (bool, np.bool_)):
        return True
    if isinstance(values, np.ndarray):
        if np.issubdtype(values.dtype, np.bool_):
            return bool(values.size)
        if values.dtype == object:
            return any(_score_values_contain_boolean(value) for value in values.ravel(order="C"))
        return False
    if hasattr(values, "__array__"):
        try:
            return _score_values_contain_boolean(np.asarray(values, dtype=object))
        except (TypeError, ValueError):
            return False
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        return False
    return any(_score_values_contain_boolean(value) for value in values)


def _score_values_contain_complex(values: object) -> bool:
    """Return whether score output contains complex values at any nesting depth."""

    if isinstance(values, (complex, np.complexfloating)):
        return True
    if isinstance(values, np.ndarray):
        if np.issubdtype(values.dtype, np.complexfloating):
            return bool(values.size)
        if values.dtype == object:
            return any(_score_values_contain_complex(value) for value in values.ravel(order="C"))
        return False
    if hasattr(values, "__array__"):
        try:
            return _score_values_contain_complex(np.asarray(values, dtype=object))
        except (TypeError, ValueError):
            return False
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        return False
    return any(_score_values_contain_complex(value) for value in values)


def model_classes(model: Any, fallback_labels: Sequence | np.ndarray | None = None) -> np.ndarray | None:
    """Return fitted class labels from a classifier or sklearn-style pipeline."""

    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps"):
        for step in reversed(list(model.named_steps.values())):
            classes = getattr(step, "classes_", None)
            if classes is not None:
                break
    if classes is None and fallback_labels is not None:
        classes = _unique_label_vector(fallback_labels)
    if classes is None:
        return None
    return _label_vector(classes)


def _class_score_feature_matrix(features: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    materialized = _materialize_score_values(features)
    if _score_values_contain_boolean(materialized):
        raise ValueError("features must contain numeric, non-boolean values.")
    if _score_values_contain_complex(materialized):
        raise ValueError("features must contain real-valued features, not complex values.")
    try:
        matrix = np.asarray(materialized, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("features must be a two-dimensional numeric feature matrix.") from exc
    if matrix.ndim != 2:
        raise ValueError("features must be a two-dimensional feature matrix.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("features must contain only finite values.")
    return matrix


def as_class_score_matrix(
    raw_scores: Sequence[Sequence[float]] | Sequence[float] | np.ndarray,
    classes: Sequence | np.ndarray,
    *,
    n_samples: int,
) -> np.ndarray | None:
    """Normalize classifier score output to ``(n_samples, n_classes)``.

    Binary ``decision_function`` outputs are expanded so column 0 scores the
    first class and column 1 scores the second class, matching sklearn's
    ``classes_`` convention for linear binary decision scores.
    """

    classes = _label_vector(classes)
    raw_scores = _materialize_score_values(raw_scores)
    if _score_values_contain_complex(raw_scores):
        raise ValueError("raw_scores must contain real-valued scores.")
    if _score_values_contain_boolean(raw_scores):
        raise ValueError("raw_scores must contain numeric score values, not boolean flags.")
    scores = np.asarray(raw_scores, dtype=float)
    if not np.all(np.isfinite(scores)):
        raise ValueError("raw_scores must contain only finite values.")
    if scores.ndim == 1:
        if scores.shape[0] != n_samples or classes.size != 2:
            return None
        matrix = binary_logits(scores)
    elif scores.ndim != 2 or scores.shape[0] != n_samples:
        return None
    elif scores.shape[1] == classes.size:
        matrix = scores
    elif scores.shape[1] == 1 and classes.size == 2:
        column = scores[:, 0]
        matrix = binary_logits(column)
    else:
        return None
    return matrix


def _prediction_class_score_matrix(predictions: Sequence | np.ndarray, classes: np.ndarray, *, n_samples: int) -> np.ndarray | None:
    predictions = _label_vector(predictions)
    classes = _label_vector(classes)
    if predictions.shape[0] != n_samples or classes.size == 0:
        return None
    scores = np.zeros((n_samples, classes.size), dtype=float)
    for row_index, predicted in enumerate(predictions):
        matches = np.flatnonzero(_label_matches(classes, predicted))
        if matches.size != 1:
            return None
        scores[row_index, matches[0]] = 1.0
    return scores


def class_score_matrix(
    model: Any,
    features: Sequence[Sequence[float]] | np.ndarray,
    *,
    classes: Sequence | np.ndarray | None = None,
    fallback_labels: Sequence | np.ndarray | None = None,
    score_methods: Sequence[str] = ("decision_function", "predict_proba"),
    predict_fallback: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return per-class scores and the corresponding class order.

    The helper tries common classifier scoring APIs in order, normalizes binary
    decision scores to two class columns, and can optionally fall back to a
    one-hot prediction score matrix when a classifier has no scoring API.
    """

    features = _class_score_feature_matrix(features)

    class_order = _label_vector(classes) if classes is not None else model_classes(model, fallback_labels=fallback_labels)
    if class_order is None or class_order.size == 0:
        return None, None

    for method_name in score_methods:
        if not hasattr(model, method_name):
            continue
        scores = as_class_score_matrix(getattr(model, method_name)(features), class_order, n_samples=features.shape[0])
        if scores is not None:
            return scores, class_order
    if predict_fallback and hasattr(model, "predict"):
        scores = _prediction_class_score_matrix(model.predict(features), class_order, n_samples=features.shape[0])
        if scores is not None:
            return scores, class_order
    return None, None


def predict_window_class_scores(
    model_bundle: WindowedModelBundle,
    features: Sequence[Sequence[float]] | np.ndarray,
    *,
    predict_fallback: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return a windowed model's per-class score matrix and class order."""

    transformed_features = transform_window_features(model_bundle, features)
    return class_score_matrix(
        model_bundle.model,
        transformed_features,
        fallback_labels=model_bundle.train_labels,
        predict_fallback=predict_fallback,
    )
