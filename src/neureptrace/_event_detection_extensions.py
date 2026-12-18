"""Compatibility installer for onset run and threshold helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from neureptrace.observations import _probability_array

from neureptrace._onset_detection_runs import detection_runs as _enumerate_detection_runs
from neureptrace._onset_detection_runs import first_detection_run as _select_first_detection_run

_BOOL_NUMERIC_PATCH_MARKER = "_neureptrace_onset_detection_bool_numeric_patch_installed"
_OPTION_VALIDATION_PATCH_MARKER = "_neureptrace_onset_detection_option_validation_patch_installed"


def _is_boolean_numeric(value: object) -> bool:
    return isinstance(value, (bool, np.bool_))


def _boolean_numeric_mask(values: pd.Series) -> pd.Series:
    return values.map(_is_boolean_numeric).fillna(False).astype(bool)


def _validate_require_stable_prediction(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise ValueError("require_stable_prediction must be a boolean.")


def _label_values_from_probability_columns(prob_columns: Sequence[str]) -> tuple[int, ...]:
    suffixes = tuple(str(column).removeprefix("prob_class_") for column in prob_columns)
    if all(suffix.isdigit() for suffix in suffixes):
        return tuple(int(suffix) for suffix in suffixes)
    return tuple(range(len(suffixes)))


def _class_lookup_for_probability_columns(frame: pd.DataFrame, prob_columns: Sequence[str], label_values: Sequence[int]) -> dict[int, str]:
    lookup: dict[int, str] = {}
    for label_value, prob_column in zip(label_values, prob_columns, strict=True):
        suffix = str(prob_column).removeprefix("prob_class_")
        class_column = f"class_{suffix}"
        if class_column not in frame.columns:
            continue
        values = frame[class_column].dropna()
        if not values.empty:
            lookup[int(label_value)] = str(values.iloc[0])

    for column in frame.columns:
        if not column.startswith("class_"):
            continue
        try:
            class_label = int(column.removeprefix("class_"))
        except ValueError:
            continue
        values = frame[column].dropna()
        if not values.empty:
            lookup.setdefault(class_label, str(values.iloc[0]))
    return lookup


def _install_onset_detection_extensions() -> None:
    """Expose all-run onset helpers on :mod:`neureptrace.onset_detection`.

    ``neureptrace.onset_detection`` remains the public detector module. This
    installer is intentionally idempotent so importing :mod:`neureptrace` repeatedly
    never wraps or replaces an already-native implementation unnecessarily.
    """
    from neureptrace import onset_detection as onset

    existing_all_runs = getattr(onset, "_detection_runs", None)
    if existing_all_runs is not None and getattr(existing_all_runs, "__module__", "") == onset.__name__:
        return

    def _detection_runs(
        candidates,
        *,
        threshold,
        min_consecutive,
        min_duration,
        require_stable_prediction,
        merge_gap=None,
        refractory=None,
    ):
        """Return all valid above-threshold onset runs."""
        return _enumerate_detection_runs(
            candidates,
            threshold=threshold,
            min_consecutive=min_consecutive,
            min_duration=min_duration,
            require_stable_prediction=require_stable_prediction,
            merge_gap=merge_gap,
            refractory=refractory,
            segmenter=onset._candidate_segments,  # noqa: SLF001
            duration=onset._run_duration,  # noqa: SLF001
        )

    def _first_detection_run(candidates, *, threshold, min_consecutive, min_duration, require_stable_prediction):
        return _select_first_detection_run(
            candidates,
            threshold=threshold,
            min_consecutive=min_consecutive,
            min_duration=min_duration,
            require_stable_prediction=require_stable_prediction,
            segmenter=onset._candidate_segments,  # noqa: SLF001
            duration=onset._run_duration,  # noqa: SLF001
        )

    onset._detection_runs = _detection_runs  # noqa: SLF001
    onset._first_detection_run = _first_detection_run  # noqa: SLF001


def _install_probability_suffix_extensions() -> None:
    """Keep onset inference aligned with numeric ``prob_class_*`` label suffixes."""
    from neureptrace import onset_detection as onset

    if getattr(onset, "_probability_suffix_compat_patched", False):
        return

    original_score_values = onset._score_values  # noqa: SLF001
    original_ensure_prediction_columns = onset._ensure_prediction_columns  # noqa: SLF001

    def _score_values(frame: pd.DataFrame, score_column: str) -> pd.Series:
        if score_column != "probability_true_class" or "probability_true_class" in frame.columns or "true_label" not in frame.columns:
            return original_score_values(frame, score_column)

        prob_columns = onset.probability_columns(frame)
        probabilities = onset._normalize_probabilities(_probability_array(frame[prob_columns].to_numpy()))  # noqa: SLF001
        true_labels, valid_labels = onset._integer_labels(frame["true_label"])  # noqa: SLF001
        label_values = _label_values_from_probability_columns(prob_columns)
        position_by_label = {int(label): position for position, label in enumerate(label_values)}
        scores = np.full(len(frame), np.nan, dtype=float)
        for row_index in np.flatnonzero(valid_labels):
            position = position_by_label.get(int(true_labels[row_index]))
            if position is not None:
                scores[row_index] = probabilities[row_index, position]
        return pd.Series(scores, index=frame.index)

    def _ensure_prediction_columns(frame: pd.DataFrame) -> pd.DataFrame:
        if "predicted_label" in frame.columns and "predicted_class" in frame.columns:
            return original_ensure_prediction_columns(frame)

        frame = frame.copy()
        prob_columns = onset.probability_columns(frame)
        probabilities = onset._normalize_probabilities(_probability_array(frame[prob_columns].to_numpy()))  # noqa: SLF001
        label_values = _label_values_from_probability_columns(prob_columns)
        predicted_positions = probabilities.argmax(axis=1)
        predicted_labels = np.asarray([label_values[position] for position in predicted_positions], dtype=int)
        if "predicted_label" in frame.columns:
            parsed_labels, valid_labels = onset._integer_labels(frame["predicted_label"])  # noqa: SLF001
            predicted_labels[valid_labels] = parsed_labels[valid_labels]
        if "predicted_label" not in frame.columns:
            frame["predicted_label"] = predicted_labels
        if "predicted_class" not in frame.columns:
            lookup = _class_lookup_for_probability_columns(frame, prob_columns, label_values)
            frame["predicted_class"] = [lookup.get(int(label), str(int(label))) for label in predicted_labels]
        return frame

    onset._score_values = _score_values  # noqa: SLF001
    onset._ensure_prediction_columns = _ensure_prediction_columns  # noqa: SLF001
    onset._probability_suffix_compat_patched = True  # noqa: SLF001


def _install_bool_numeric_guards() -> None:
    """Reject booleans before public onset helpers coerce them as 0/1 numerics."""
    from neureptrace import onset_detection as onset

    if getattr(onset, _BOOL_NUMERIC_PATCH_MARKER, False):
        return

    def _integer_labels(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        boolean_values = _boolean_numeric_mask(values).to_numpy(dtype=bool)
        numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        valid = ~boolean_values & np.isfinite(numeric) & (numeric == np.floor(numeric))
        labels = np.zeros(len(numeric), dtype=int)
        labels[valid] = numeric[valid].astype(int)
        return labels, valid

    def _integer_label(value: object) -> int | None:
        if _is_boolean_numeric(value):
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if not np.isfinite(numeric) or not numeric.is_integer():
            return None
        return int(numeric)

    def _confidence_values(frame: pd.DataFrame) -> pd.Series:
        raw_confidence = frame["confidence"]
        if bool(_boolean_numeric_mask(raw_confidence).any()):
            raise ValueError("confidence values must be numeric probabilities, not booleans.")
        confidence = pd.to_numeric(raw_confidence, errors="coerce")
        if confidence.isna().any() or not np.isfinite(confidence.to_numpy(dtype=float)).all():
            raise ValueError("confidence values must be finite.")
        if bool(((confidence < 0.0) | (confidence > 1.0)).any()):
            raise ValueError("confidence values must lie in [0, 1].")
        return confidence

    onset._integer_labels = _integer_labels  # noqa: SLF001
    onset._integer_label = _integer_label  # noqa: SLF001
    onset._confidence_values = _confidence_values  # noqa: SLF001
    setattr(onset, _BOOL_NUMERIC_PATCH_MARKER, True)


def _metadata_text_matches(observations: pd.DataFrame, column: str, expected: object) -> bool:
    if column not in observations.columns:
        return False
    values = observations[column].dropna()
    return not values.empty and values.astype(str).eq(str(expected)).all()


def _metadata_number_matches(observations: pd.DataFrame, column: str, expected: float) -> bool:
    if column not in observations.columns:
        return False
    values = pd.to_numeric(observations[column], errors="coerce")
    return not values.empty and not values.isna().any() and np.allclose(values.to_numpy(dtype=float), float(expected))


def _metadata_optional_number_matches(observations: pd.DataFrame, column: str, expected: float | None) -> bool:
    if column not in observations.columns:
        return False
    values = pd.to_numeric(observations[column], errors="coerce")
    if values.empty:
        return False
    if expected is None:
        return values.isna().all()
    return not values.isna().any() and np.allclose(values.to_numpy(dtype=float), float(expected))


def _metadata_bool_matches(observations: pd.DataFrame, column: str, expected: bool) -> bool:
    if column not in observations.columns:
        return False
    values = observations[column].dropna().astype(str).str.lower()
    mapped = values.map({"true": True, "1": True, "false": False, "0": False})
    return not values.empty and not mapped.isna().any() and mapped.eq(bool(expected)).all()


def _install_threshold_annotation_extensions() -> None:
    """Reject cached onset-threshold annotations when result-relevant parameters differ."""
    from neureptrace import onset_detection as onset

    if getattr(onset, "_threshold_annotation_compat_patched", False):
        return

    original_annotate_group_threshold = onset._annotate_group_threshold  # noqa: SLF001

    def _annotate_group_threshold(
        frame: pd.DataFrame,
        *,
        threshold_window: tuple[float, float],
        threshold_quantile: float,
        score_column: str,
        threshold_method: str,
        min_consecutive: int,
        min_duration: float | None,
        require_stable_prediction: bool,
    ) -> pd.DataFrame:
        thresholded = original_annotate_group_threshold(
            frame,
            threshold_window=threshold_window,
            threshold_quantile=threshold_quantile,
            score_column=score_column,
            threshold_method=threshold_method,
            min_consecutive=min_consecutive,
            min_duration=min_duration,
            require_stable_prediction=require_stable_prediction,
        )
        thresholded["min_consecutive"] = min_consecutive
        thresholded["min_duration"] = min_duration if min_duration is not None else np.nan
        thresholded["require_stable_prediction"] = require_stable_prediction
        return thresholded

    def _has_matching_threshold_annotation(
        observations: pd.DataFrame,
        *,
        threshold_method: str,
        threshold_quantile: float,
        score_column: str,
        threshold_window: tuple[float, float],
        min_consecutive: int,
        min_duration: float | None,
        require_stable_prediction: bool,
    ) -> bool:
        if "score_threshold" not in observations.columns:
            return False
        if "_onset_score" not in observations.columns and "onset_score" not in observations.columns:
            return False
        return (
            _metadata_text_matches(observations, "threshold_method", threshold_method)
            and _metadata_text_matches(observations, "score_column", score_column)
            and _metadata_number_matches(observations, "threshold_quantile", threshold_quantile)
            and _metadata_number_matches(observations, "threshold_window_start", threshold_window[0])
            and _metadata_number_matches(observations, "threshold_window_stop", threshold_window[1])
            and _metadata_number_matches(observations, "min_consecutive", min_consecutive)
            and _metadata_optional_number_matches(observations, "min_duration", min_duration)
            and _metadata_bool_matches(observations, "require_stable_prediction", require_stable_prediction)
        )

    def _prepare_thresholded_observations(
        observations: pd.DataFrame,
        *,
        threshold_window: tuple[float, float],
        threshold_quantile: float,
        score_column: str,
        threshold_method: str,
        min_consecutive: int,
        min_duration: float | None,
        require_stable_prediction: bool,
    ) -> pd.DataFrame:
        if _has_matching_threshold_annotation(
            observations,
            threshold_method=threshold_method,
            threshold_quantile=threshold_quantile,
            score_column=score_column,
            threshold_window=threshold_window,
            min_consecutive=min_consecutive,
            min_duration=min_duration,
            require_stable_prediction=require_stable_prediction,
        ):
            thresholded = onset._ensure_prediction_columns(observations).copy()  # noqa: SLF001
            if "_onset_score" not in thresholded.columns:
                thresholded["_onset_score"] = pd.to_numeric(thresholded["onset_score"], errors="coerce")
            thresholded["above_threshold"] = thresholded["_onset_score"] >= pd.to_numeric(
                thresholded["score_threshold"],
                errors="coerce",
            )
            return thresholded
        return onset.annotate_threshold_crossings(
            observations,
            threshold_window=threshold_window,
            threshold_quantile=threshold_quantile,
            score_column=score_column,
            threshold_method=threshold_method,
            min_consecutive=min_consecutive,
            min_duration=min_duration,
            require_stable_prediction=require_stable_prediction,
        )

    onset._annotate_group_threshold = _annotate_group_threshold  # noqa: SLF001
    onset._has_matching_threshold_annotation = _has_matching_threshold_annotation  # noqa: SLF001
    onset._prepare_thresholded_observations = _prepare_thresholded_observations  # noqa: SLF001
    onset._threshold_annotation_compat_patched = True  # noqa: SLF001


def _install_option_validation_guards() -> None:
    """Validate public onset-detector option controls before truthiness coercion."""
    from neureptrace import onset_detection as onset
    from neureptrace._onset_utils import validate_detection_options

    if getattr(onset, _OPTION_VALIDATION_PATCH_MARKER, False):
        return

    original_annotate_threshold_crossings = onset.annotate_threshold_crossings
    original_detect_onsets = onset.detect_onsets
    original_detect_onsets_from_csvs = onset.detect_onsets_from_csvs

    def _validate_public_options(
        *,
        threshold_quantile: float,
        threshold_method: str,
        min_consecutive: int,
        min_duration: float | None,
        require_stable_prediction: bool,
    ) -> bool:
        validate_detection_options(
            threshold_quantile=threshold_quantile,
            threshold_method=threshold_method,
            threshold_methods=onset.THRESHOLD_METHODS,
            min_consecutive=min_consecutive,
            min_duration=min_duration,
        )
        return _validate_require_stable_prediction(require_stable_prediction)

    def annotate_threshold_crossings(
        observations: pd.DataFrame,
        *,
        threshold_window: tuple[float, float] = onset.DEFAULT_THRESHOLD_WINDOW,
        threshold_quantile: float = onset.DEFAULT_THRESHOLD_QUANTILE,
        score_column: str = "confidence",
        threshold_method: str = "point",
        min_consecutive: int = 1,
        min_duration: float | None = None,
        require_stable_prediction: bool = False,
    ) -> pd.DataFrame:
        require_stable_prediction = _validate_public_options(
            threshold_quantile=threshold_quantile,
            threshold_method=threshold_method,
            min_consecutive=min_consecutive,
            min_duration=min_duration,
            require_stable_prediction=require_stable_prediction,
        )
        return original_annotate_threshold_crossings(
            observations,
            threshold_window=threshold_window,
            threshold_quantile=threshold_quantile,
            score_column=score_column,
            threshold_method=threshold_method,
            min_consecutive=min_consecutive,
            min_duration=min_duration,
            require_stable_prediction=require_stable_prediction,
        )

    def detect_onsets(
        observations: pd.DataFrame,
        *,
        threshold_window: tuple[float, float] = onset.DEFAULT_THRESHOLD_WINDOW,
        threshold_quantile: float = onset.DEFAULT_THRESHOLD_QUANTILE,
        score_column: str = "confidence",
        threshold_method: str = "point",
        detection_start: float | None = None,
        detection_window: tuple[float, float] | None = None,
        min_consecutive: int = 1,
        min_duration: float | None = None,
        require_stable_prediction: bool = False,
    ) -> pd.DataFrame:
        require_stable_prediction = _validate_public_options(
            threshold_quantile=threshold_quantile,
            threshold_method=threshold_method,
            min_consecutive=min_consecutive,
            min_duration=min_duration,
            require_stable_prediction=require_stable_prediction,
        )
        return original_detect_onsets(
            observations,
            threshold_window=threshold_window,
            threshold_quantile=threshold_quantile,
            score_column=score_column,
            threshold_method=threshold_method,
            detection_start=detection_start,
            detection_window=detection_window,
            min_consecutive=min_consecutive,
            min_duration=min_duration,
            require_stable_prediction=require_stable_prediction,
        )

    def detect_onsets_from_csvs(
        observation_csvs: list,
        *,
        threshold_window: tuple[float, float] = onset.DEFAULT_THRESHOLD_WINDOW,
        threshold_quantile: float = onset.DEFAULT_THRESHOLD_QUANTILE,
        score_column: str = "confidence",
        threshold_method: str = "point",
        detection_start: float | None = None,
        event_window: tuple[float, float] | None = None,
        min_consecutive: int = 1,
        min_duration: float | None = None,
        require_stable_prediction: bool = False,
        out_events=None,
        out_summary=None,
        out_thresholded_observations=None,
        out_threshold_summary=None,
        detection_window: tuple[float, float] = onset.DEFAULT_DETECTION_WINDOW,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        require_stable_prediction = _validate_public_options(
            threshold_quantile=threshold_quantile,
            threshold_method=threshold_method,
            min_consecutive=min_consecutive,
            min_duration=min_duration,
            require_stable_prediction=require_stable_prediction,
        )
        return original_detect_onsets_from_csvs(
            observation_csvs,
            threshold_window=threshold_window,
            threshold_quantile=threshold_quantile,
            score_column=score_column,
            threshold_method=threshold_method,
            detection_start=detection_start,
            event_window=event_window,
            min_consecutive=min_consecutive,
            min_duration=min_duration,
            require_stable_prediction=require_stable_prediction,
            out_events=out_events,
            out_summary=out_summary,
            out_thresholded_observations=out_thresholded_observations,
            out_threshold_summary=out_threshold_summary,
            detection_window=detection_window,
        )

    onset.annotate_threshold_crossings = annotate_threshold_crossings
    onset.detect_onsets = detect_onsets
    onset.detect_onsets_from_csvs = detect_onsets_from_csvs
    setattr(onset, _OPTION_VALIDATION_PATCH_MARKER, True)


def install() -> None:
    _install_onset_detection_extensions()
    _install_probability_suffix_extensions()
    _install_bool_numeric_guards()
    _install_threshold_annotation_extensions()
    _install_option_validation_guards()
