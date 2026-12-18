"""Baseline-debiased probability ensembling for aligned observation tables."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from neureptrace._ensemble_metrics import (
    _check_probabilities,
    _classification_metrics,
    _iter_metric_groups,
    _top_k_accuracy_from_label_values as _top_k_accuracy_from_label_values,
    _unit_weights,
    _validate_positive_integer,
)
from neureptrace._probability_labels import _exact_integer_labels, _label_values
from neureptrace.observation_schema import read_validated_probability_observations
from neureptrace.observations import ProbabilityObservationTable, _contains_kind, probability_columns, stable_hash

DEFAULT_BASELINE_WINDOW = (-0.35, -0.05)
DEFAULT_BASELINE_GROUP_COLUMNS = ("subject", "fold")
DEFAULT_DECODERS = ("logistic", "linear_svm")
DEFAULT_WEIGHTS = (0.5, 0.5)
DEFAULT_ENSEMBLE_DECODER = "baseline_debiased_logistic_linear_svm_ensemble"
DEFAULT_ENSEMBLE_EMISSION_MODE = "baseline_debiased_ensemble"
DEFAULT_MIN_PROBABILITY = 1e-12
DEFAULT_PROBABILITY_TOLERANCE = 1e-3
DEFAULT_SCORE_MODE = "log"
ENSEMBLE_SCORE_MODE_CHOICES = ("log", "probability", "confidence_probability", "agreement_probability", "rank")

_REQUIRED_VALUE_COLUMNS = ("time", "true_label")
_BASE_ALIGNMENT_COLUMNS = (
    "subject",
    "session",
    "stream_id",
    "fold",
    "split_id",
    "seed",
    "train_time",
    "test_time",
    "time",
    "window_start",
    "window_stop",
    "sample_index",
    "sequence_id",
    "true_label",
    "true_class",
    "group",
    "class_prior_correction",
)
_METRIC_GROUP_COLUMNS = ("subject", "fold", "decoder", "emission_mode", "time", "window_start", "window_stop")
_METRIC_PROVENANCE_COLUMNS = (
    "class_prior_correction",
    "source_calibration",
    "source_time_selection",
    "source_time_selection_candidate_times",
    "source_time_selection_selected_time",
    "label_shuffle_control",
    "label_shuffle_seed",
    "alignment_method",
    "alignment_anchor_mode",
    "alignment_anchor_column",
    "alignment_repetition_cap",
    "alignment_components",
    "alignment_times",
    "alignment_window_mode",
    "alignment_same_decode_window",
    "alignment_target_projection",
    "alignment_strict_source_only",
    "alignment_uses_unlabeled_target_data",
    "alignment_uses_class_labels",
    "alignment_target_calibrated",
    "alignment_target_calibration_per_anchor",
    "alignment_target_calibration_seed",
    "alignment_oracle_target_calibrated",
    "alignment_debug_upper_bound",
    "alignment_valid_for_benchmark",
    "alignment_protocol",
    "alignment_protocol_note",
)


def normalize_source_baseline_debiasing(value: object, *, name: str = "source_baseline_debiasing") -> bool:
    """Parse explicit boolean tokens without treating nonempty strings as true."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if value is None:
        return False
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"1", "true", "t", "yes", "y", "on"}:
            return True
        if token in {"0", "false", "f", "no", "n", "off"}:
            return False
    if isinstance(value, (bool, np.bool_, int, np.integer, float, np.floating)) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{name} must be a boolean value.")


def _normalize_weights(weights: Sequence[float], n_decoders: int) -> np.ndarray:
    if len(weights) != n_decoders:
        raise ValueError(f"Expected {n_decoders} ensemble weights, got {len(weights)}.")
    if any(isinstance(weight, (bool, np.bool_)) for weight in weights):
        raise ValueError("Ensemble weights must be finite non-negative values with positive sum.")
    return _unit_weights(np.asarray(weights, dtype=float), name="Ensemble weights")


def _source_temperatures(temperatures: Sequence[float] | None, n_decoders: int) -> tuple[float, ...]:
    if temperatures is None:
        return tuple(1.0 for _ in range(n_decoders))
    if len(temperatures) != n_decoders:
        raise ValueError(f"Expected {n_decoders} source temperatures, got {len(temperatures)}.")
    if any(isinstance(temperature, (bool, np.bool_)) for temperature in temperatures):
        raise ValueError("Source temperatures must be finite positive values.")
    values = tuple(float(temperature) for temperature in temperatures)
    if any(not np.isfinite(temperature) or temperature <= 0.0 for temperature in values):
        raise ValueError("Source temperatures must be finite positive values.")
    return values


def _validate_probability_matrix(
    probabilities: np.ndarray,
    *,
    context: str,
    probability_tolerance: float = DEFAULT_PROBABILITY_TOLERANCE,
) -> None:
    if probabilities.ndim != 2:
        raise ValueError(f"{context} probabilities must be a two-dimensional array.")
    if isinstance(probability_tolerance, (bool, np.bool_)):
        raise ValueError("probability_tolerance must be finite and non-negative.")
    tolerance = float(probability_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("probability_tolerance must be finite and non-negative.")
    if not np.isfinite(probabilities).all():
        raise ValueError(f"Probability values for {context} must be finite.")
    if bool((probabilities < 0.0).any()):
        raise ValueError(f"Probability values for {context} must be non-negative.")
    if bool((probabilities > 1.0).any()):
        raise ValueError(f"Probability values for {context} must not exceed 1.0.")
    row_sums = probabilities.sum(axis=1)
    bad_rows = np.flatnonzero(np.abs(row_sums - 1.0) > tolerance)
    if len(bad_rows):
        examples = [float(row_sums[index]) for index in bad_rows[:5]]
        raise ValueError(
            f"Probability rows for {context} must sum to 1.0 within tolerance {tolerance:g}; "
            f"example row sums: {examples}"
        )


def normalize_ensemble_score_mode(score_mode: str) -> str:
    """Normalize how source probabilities are combined before baseline debiasing."""

    normalized = str(score_mode).strip().lower().replace("-", "_")
    if normalized in {"log", "log_probability", "log_prob", "geometric", "geometric_mean"}:
        return "log"
    if normalized in {"probability", "probability_mean", "probability_average", "arithmetic", "arithmetic_mean", "mean"}:
        return "probability"
    if normalized in {
        "confidence",
        "confidence_probability",
        "confidence_probability_mean",
        "entropy",
        "entropy_probability",
        "entropy_weighted_probability",
    }:
        return "confidence_probability"
    if normalized in {
        "agreement",
        "agreement_probability",
        "agreement_probability_mean",
        "consensus",
        "consensus_probability",
        "consensus_probability_mean",
    }:
        return "agreement_probability"
    if normalized in {"rank", "rank_mean", "borda", "borda_count", "borda_mean"}:
        return "rank"
    raise ValueError(f"Unknown ensemble score mode '{score_mode}'. Available modes: {', '.join(ENSEMBLE_SCORE_MODE_CHOICES)}.")


def _class_suffixes(prob_columns: Sequence[str]) -> tuple[str, ...]:
    return tuple(column.removeprefix("prob_class_") for column in prob_columns)


def _class_columns_for_probabilities(frame: pd.DataFrame, prob_columns: Sequence[str]) -> tuple[str, ...]:
    return tuple(column for column in (f"class_{suffix}" for suffix in _class_suffixes(prob_columns)) if column in frame.columns)


def _complete_partial_class_columns(frame: pd.DataFrame, prob_columns: Sequence[str]) -> pd.DataFrame:
    """Resolve missing names before comparing class metadata across sources."""
    if not _class_columns_for_probabilities(frame, prob_columns):
        return frame
    updates = {}
    for suffix in _class_suffixes(prob_columns):
        column = f"class_{suffix}"
        if column not in frame:
            updates[column] = suffix
        elif frame[column].isna().any():
            known = frame[column].dropna().map(str).unique()
            fallback = known[0] if len(known) == 1 else suffix
            updates[column] = frame[column].astype(object).where(frame[column].notna(), fallback)
    return frame.assign(**updates) if updates else frame


def _integer_label_values(
    labels: Sequence[object] | np.ndarray | pd.Series,
    *,
    column_name: str = "true_label",
) -> np.ndarray:
    """Parse signed-64-bit labels without a lossy float64 round-trip."""

    try:
        return _exact_integer_labels(labels, label_name=column_name)
    except ValueError as exc:
        # Preserve the established observation-ensemble error contract for
        # fractional class labels while using the shared exact parser for all
        # other validation and range checks.
        if "must be integer-valued." not in str(exc):
            raise
        values = pd.Series(labels).tolist()
        invalid: list[object] = []
        for value in values:
            try:
                _exact_integer_labels([value], label_name=column_name)
            except ValueError as item_exc:
                if "must be integer-valued." in str(item_exc):
                    invalid.append(value)
            if len(invalid) >= 5:
                break
        raise ValueError(
            f"{column_name} values must be integer-valued class labels; "
            f"invalid values: {invalid}"
        ) from exc


def _label_positions(labels: Sequence[object] | np.ndarray | pd.Series, label_values: Sequence[int]) -> np.ndarray:
    integer_labels = _integer_label_values(labels)
    label_to_position = {int(label): position for position, label in enumerate(label_values)}
    positions = np.full(len(integer_labels), -1, dtype=int)
    for row_index, label in enumerate(integer_labels):
        position = label_to_position.get(int(label))
        if position is not None:
            positions[row_index] = position
    if bool((positions < 0).any()):
        missing = sorted(set(int(label) for label in integer_labels if int(label) not in label_to_position))
        raise ValueError(f"true_label values must index probability labels {list(label_values)}; missing labels: {missing[:5]}")
    return positions


def _alignment_columns(frame: pd.DataFrame, prob_columns: Sequence[str]) -> list[str]:
    class_columns = _class_columns_for_probabilities(frame, prob_columns)
    ordered = [column for column in (*_BASE_ALIGNMENT_COLUMNS, *class_columns) if column in frame.columns]
    if not ordered:
        raise ValueError("Observation rows do not contain any alignment columns.")
    return ordered


def _decoder_aliases(decoder: str) -> tuple[str, ...]:
    text = str(decoder)
    return tuple(dict.fromkeys((text, text.replace("-", "_"), text.replace("_", "-"))))


def _duplicate_alias_pairs(decoders: Sequence[str]) -> tuple[str, ...]:
    alias_owner: dict[str, str] = {}
    duplicate_pairs: list[str] = []
    for decoder in decoders:
        name = str(decoder)
        aliases = _decoder_aliases(name)
        owner = next((alias_owner[alias] for alias in aliases if alias in alias_owner), None)
        if owner is not None:
            pair = f"{owner!r}/{name!r}"
            if pair not in duplicate_pairs:
                duplicate_pairs.append(pair)
        for alias in aliases:
            alias_owner.setdefault(alias, name)
    return tuple(duplicate_pairs)


def _source_frames(
    observations: pd.DataFrame,
    *,
    decoders: Sequence[str],
    source_emission_mode: str | None,
) -> dict[str, pd.DataFrame]:
    missing = [column for column in ("decoder", *_REQUIRED_VALUE_COLUMNS) if column not in observations.columns]
    if missing:
        raise ValueError(f"Observation table is missing required columns: {missing}")
    working = observations.copy()
    working["decoder"] = working["decoder"].astype(str)
    if source_emission_mode is not None:
        if "emission_mode" not in working.columns:
            raise ValueError("source_emission_mode filtering requires an 'emission_mode' column.")
        working = working.loc[working["emission_mode"].astype(str) == source_emission_mode].copy()
        if working.empty:
            raise ValueError(f"No observation rows remain after filtering emission_mode == {source_emission_mode!r}.")

    sources: dict[str, pd.DataFrame] = {}
    decoder_values = working["decoder"].astype(str)
    for decoder in decoders:
        subset = working.loc[decoder_values == decoder].copy()
        if subset.empty:
            subset = working.loc[decoder_values.isin(_decoder_aliases(str(decoder)))].copy()
        if subset.empty:
            raise ValueError(f"No observations found for decoder {decoder!r}.")
        sources[decoder] = subset
    return sources


def _check_unique_alignment(subset: pd.DataFrame, keys: Sequence[str], decoder: str) -> None:
    duplicate_count = int(subset.duplicated(list(keys), keep=False).sum())
    if duplicate_count:
        examples = subset.loc[subset.duplicated(list(keys), keep=False), list(keys)].head(5).to_dict("records")
        raise ValueError(f"Decoder {decoder!r} has {duplicate_count} rows with duplicate alignment keys. Examples: {examples}")


def _align_probability_matrices(
    sources: dict[str, pd.DataFrame],
    *,
    prob_columns: Sequence[str],
    alignment_columns: Sequence[str],
    probability_tolerance: float = DEFAULT_PROBABILITY_TOLERANCE,
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    decoders = list(sources)
    base = sources[decoders[0]].copy().reset_index(drop=True)
    _check_unique_alignment(base, alignment_columns, decoders[0])
    aligned = base.loc[:, list(alignment_columns)].copy()
    matrices: list[np.ndarray] = []

    for decoder in decoders:
        subset = sources[decoder].copy()
        _check_unique_alignment(subset, alignment_columns, decoder)
        overlap = base.loc[:, list(alignment_columns)].merge(
            subset.loc[:, list(alignment_columns)].drop_duplicates(),
            on=list(alignment_columns),
            how="outer",
            indicator=True,
        )
        if not bool(overlap["_merge"].eq("both").all()):
            examples = overlap.loc[overlap["_merge"] != "both", [*alignment_columns, "_merge"]].head(5).to_dict("records")
            raise ValueError(f"Decoder {decoder!r} does not align one-to-one with decoder {decoders[0]!r}. Examples: {examples}")

        renamed = subset.loc[:, [*alignment_columns, *prob_columns]].rename(columns={column: f"{column}__{decoder}" for column in prob_columns})
        aligned = aligned.merge(renamed, on=list(alignment_columns), how="left", validate="one_to_one")
        decoder_prob_columns = [f"{column}__{decoder}" for column in prob_columns]
        if aligned.loc[:, decoder_prob_columns].isna().any().any():
            raise ValueError(f"Missing aligned probability values for decoder {decoder!r}.")
        probabilities = aligned.loc[:, decoder_prob_columns].to_numpy(dtype=float)
        _validate_probability_matrix(probabilities, context=f"decoder {decoder!r}", probability_tolerance=probability_tolerance)
        matrices.append(probabilities)
    return base, matrices


def _baseline_offsets(
    base: pd.DataFrame,
    log_scores: np.ndarray,
    *,
    baseline_window: tuple[float, float] | None,
    baseline_group_columns: Sequence[str],
) -> tuple[np.ndarray, int]:
    if baseline_window is None:
        return np.zeros_like(log_scores), 0
    start, stop = (float(baseline_window[0]), float(baseline_window[1]))
    if stop < start:
        raise ValueError("baseline_window stop must be greater than or equal to start.")
    times = pd.to_numeric(base["time"], errors="coerce")
    if times.isna().any():
        raise ValueError("Observation column 'time' must be numeric for baseline debiasing.")
    baseline_mask = ((times >= start) & (times <= stop)).to_numpy(dtype=bool)
    n_baseline = int(baseline_mask.sum())
    if n_baseline == 0:
        raise ValueError(f"No observations fall inside baseline window [{start}, {stop}].")

    global_offset = log_scores[baseline_mask].mean(axis=0)
    offsets = np.tile(global_offset, (len(base), 1))
    group_columns = [column for column in baseline_group_columns if column in base.columns]
    if not group_columns:
        return offsets, n_baseline

    score_columns = [f"__baseline_score_{class_index}" for class_index in range(log_scores.shape[1])]
    baseline_scores = pd.concat(
        [
            base.loc[baseline_mask, group_columns].reset_index(drop=True),
            pd.DataFrame(log_scores[baseline_mask], columns=score_columns),
        ],
        axis=1,
    )
    group_offsets = baseline_scores.groupby(group_columns, dropna=False, sort=False)[score_columns].mean().reset_index()
    row_offsets = base.loc[:, group_columns].reset_index(drop=True).merge(group_offsets, on=group_columns, how="left", sort=False)
    offset_values = row_offsets.loc[:, score_columns].to_numpy(dtype=float)
    has_group_offset = np.isfinite(offset_values).all(axis=1)
    offsets[has_group_offset] = offset_values[has_group_offset]
    return offsets, n_baseline


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _rank_scores(probabilities: np.ndarray) -> np.ndarray:
    if probabilities.shape[1] <= 1:
        return np.zeros_like(probabilities, dtype=float)
    ranks = rankdata(probabilities, method="average", axis=1)
    return (ranks - 1.0) / (probabilities.shape[1] - 1)


def _posterior_certainty(probabilities: np.ndarray, *, min_probability: float) -> np.ndarray:
    if probabilities.shape[1] <= 1:
        return np.ones(probabilities.shape[0], dtype=float)
    clipped = np.clip(probabilities, min_probability, 1.0)
    entropy = -np.sum(clipped * np.log(clipped), axis=1) / np.log(probabilities.shape[1])
    return np.clip(1.0 - entropy, 0.0, 1.0)


def _temperature_scaled_probabilities(
    probabilities: np.ndarray,
    *,
    temperature: float,
    min_probability: float,
) -> np.ndarray:
    if temperature == 1.0:
        return probabilities
    return _softmax(np.log(np.clip(probabilities, min_probability, 1.0)) / float(temperature))


def _agreement_weighted_probabilities(
    source_probabilities: Sequence[np.ndarray],
    weights: np.ndarray,
) -> np.ndarray:
    source_stack = np.stack(source_probabilities, axis=0)
    consensus = source_stack.mean(axis=0)
    total_variation_distance = 0.5 * np.abs(source_stack - consensus).sum(axis=2)
    agreement = np.clip(1.0 - total_variation_distance, 0.0, 1.0) ** 2
    row_weights = weights[:, None] * agreement
    fallback = np.einsum("s,src->rc", weights, source_stack)
    return np.divide(
        np.einsum("sr,src->rc", row_weights, source_stack),
        row_weights.sum(axis=0)[:, None],
        out=fallback,
        where=row_weights.sum(axis=0)[:, None] > 0.0,
    )


def _baseline_debiased_source_probabilities(
    base: pd.DataFrame,
    probabilities: np.ndarray,
    *,
    baseline_window: tuple[float, float] | None,
    baseline_group_columns: Sequence[str],
    min_probability: float,
) -> np.ndarray:
    if baseline_window is None:
        return probabilities
    source_scores = np.log(np.clip(probabilities, min_probability, 1.0))
    offsets, _ = _baseline_offsets(
        base,
        source_scores,
        baseline_window=baseline_window,
        baseline_group_columns=baseline_group_columns,
    )
    return _softmax(source_scores - offsets)


def ensemble_probability_observations(
    observations: pd.DataFrame,
    *,
    decoders: Sequence[str] = DEFAULT_DECODERS,
    weights: Sequence[float] = DEFAULT_WEIGHTS,
    source_emission_mode: str | None = "calibrated",
    baseline_window: tuple[float, float] | None = DEFAULT_BASELINE_WINDOW,
    baseline_group_columns: Sequence[str] | str | None = DEFAULT_BASELINE_GROUP_COLUMNS,
    min_probability: float = DEFAULT_MIN_PROBABILITY,
    source_temperatures: Sequence[float] | None = None,
    score_mode: str = DEFAULT_SCORE_MODE,
    source_baseline_debiasing: bool = False,
    output_decoder: str = DEFAULT_ENSEMBLE_DECODER,
    output_emission_mode: str = DEFAULT_ENSEMBLE_EMISSION_MODE,
    probability_tolerance: float = DEFAULT_PROBABILITY_TOLERANCE,
) -> pd.DataFrame:
    """Combine calibrated decoder observation rows with baseline-debiased log-probability ensembling."""
    source_baseline_debiasing = normalize_source_baseline_debiasing(source_baseline_debiasing)
    if isinstance(baseline_group_columns, str):
        baseline_group_columns = (baseline_group_columns,)
    elif baseline_group_columns is None:
        baseline_group_columns = ()
    else:
        baseline_group_columns = tuple(dict.fromkeys(baseline_group_columns))
    for name, value in (
        ("weights", weights),
        ("source_temperatures", source_temperatures),
        ("probability_tolerance", probability_tolerance),
        ("baseline_window", baseline_window),
    ):
        if _contains_kind(value, "c"):
            raise ValueError(f"{name} must contain only real-valued numbers.")
    duplicate_pairs = _duplicate_alias_pairs(decoders)
    if duplicate_pairs:
        raise ValueError(f"Ensemble source decoders must be unique after alias normalization; duplicates: {', '.join(duplicate_pairs)}.")
    if len(decoders) < 2:
        raise ValueError("At least two source decoders are required for an ensemble.")
    if min_probability <= 0.0 or min_probability >= 1.0:
        raise ValueError("min_probability must lie in (0, 1).")
    score_mode_name = normalize_ensemble_score_mode(score_mode)

    prob_columns = probability_columns(observations)
    if not prob_columns:
        raise ValueError("Observation table must contain prob_class_* columns.")
    observations = _complete_partial_class_columns(observations, prob_columns)
    normalized_weights = _normalize_weights(weights, len(decoders))
    temperatures = _source_temperatures(source_temperatures, len(decoders))
    sources = _source_frames(observations, decoders=decoders, source_emission_mode=source_emission_mode)
    alignment_columns = _alignment_columns(observations, prob_columns)
    base, probability_matrices = _align_probability_matrices(
        sources,
        prob_columns=prob_columns,
        alignment_columns=alignment_columns,
        probability_tolerance=probability_tolerance,
    )

    log_scores = np.zeros_like(probability_matrices[0], dtype=float)
    probability_scores = np.zeros_like(probability_matrices[0], dtype=float)
    confidence_probability_scores = np.zeros_like(probability_matrices[0], dtype=float)
    confidence_weight_totals = np.zeros((probability_matrices[0].shape[0], 1), dtype=float)
    rank_scores = np.zeros_like(probability_matrices[0], dtype=float)
    source_probabilities_by_decoder: list[np.ndarray] = []
    for weight, temperature, probabilities in zip(normalized_weights, temperatures, probability_matrices):
        source_probabilities = _temperature_scaled_probabilities(
            probabilities,
            temperature=temperature,
            min_probability=min_probability,
        )
        if source_baseline_debiasing:
            source_probabilities = _baseline_debiased_source_probabilities(
                base,
                source_probabilities,
                baseline_window=baseline_window,
                baseline_group_columns=baseline_group_columns,
                min_probability=min_probability,
            )
        source_probabilities_by_decoder.append(source_probabilities)
        if score_mode_name == "log":
            log_scores += float(weight) * np.log(np.clip(source_probabilities, min_probability, 1.0))
        elif score_mode_name == "probability":
            probability_scores += float(weight) * source_probabilities
        elif score_mode_name == "confidence_probability":
            probability_scores += float(weight) * source_probabilities
            certainty = _posterior_certainty(source_probabilities, min_probability=min_probability)[:, None]
            confidence_probability_scores += float(weight) * certainty * source_probabilities
            confidence_weight_totals += float(weight) * certainty
        elif score_mode_name == "agreement_probability":
            pass
        else:
            rank_scores += float(weight) * _rank_scores(source_probabilities)

    if score_mode_name == "probability":
        log_scores = np.log(np.clip(probability_scores, min_probability, 1.0))
    elif score_mode_name == "confidence_probability":
        probabilities = np.divide(
            confidence_probability_scores,
            confidence_weight_totals,
            out=probability_scores.copy(),
            where=confidence_weight_totals > 0.0,
        )
        log_scores = np.log(np.clip(probabilities, min_probability, 1.0))
    elif score_mode_name == "agreement_probability":
        probabilities = _agreement_weighted_probabilities(source_probabilities_by_decoder, normalized_weights)
        log_scores = np.log(np.clip(probabilities, min_probability, 1.0))
    elif score_mode_name == "rank":
        log_scores = rank_scores

    offsets, n_baseline = _baseline_offsets(
        base,
        log_scores,
        baseline_window=baseline_window,
        baseline_group_columns=baseline_group_columns,
    )
    probabilities = _softmax(log_scores - offsets)

    output = base.copy()
    label_values = _label_values(prob_columns)
    predicted_positions = probabilities.argmax(axis=1)
    predicted_labels = np.asarray(label_values, dtype=np.int64)[predicted_positions]
    true_labels_array = _integer_label_values(output["true_label"])
    true_positions = _label_positions(true_labels_array, label_values)
    true_probabilities = probabilities[np.arange(len(output)), true_positions]

    class_columns = _class_columns_for_probabilities(output, prob_columns)
    predicted_classes: list[str] = []
    for row_index, predicted_label in enumerate(predicted_labels):
        class_column = f"class_{predicted_label}"
        if class_column in output.columns:
            predicted_classes.append(str(output.loc[row_index, class_column]))
        elif class_columns:
            predicted_classes.append(str(output.loc[row_index, class_columns[predicted_positions[row_index]]]))
        else:
            predicted_classes.append(str(predicted_label))

    for column_index, column in enumerate(prob_columns):
        output[column] = probabilities[:, column_index]
    output["decoder"] = output_decoder
    output["backend"] = "ensemble"
    output["emission_mode"] = output_emission_mode
    output["predicted_label"] = predicted_labels
    output["predicted_class"] = predicted_classes
    output["probability_true_class"] = true_probabilities
    output["confidence"] = probabilities.max(axis=1)
    output["is_correct"] = predicted_labels == true_labels_array
    output["calibration_fold"] = "baseline_window" if baseline_window is not None else ""
    output["source_decoders"] = "|".join(decoders)
    output["source_emission_mode"] = "" if source_emission_mode is None else source_emission_mode
    output["ensemble_weights"] = "|".join(f"{weight:.12g}" for weight in normalized_weights)
    output["ensemble_source_temperatures"] = "|".join(f"{temperature:.12g}" for temperature in temperatures)
    output["ensemble_score_mode"] = score_mode_name
    output["source_baseline_debiasing"] = bool(source_baseline_debiasing)
    output["baseline_window_start"] = "" if baseline_window is None else float(baseline_window[0])
    output["baseline_window_stop"] = "" if baseline_window is None else float(baseline_window[1])
    output["baseline_group_columns"] = "|".join(column for column in baseline_group_columns if column in output.columns)
    output["n_baseline_observations"] = n_baseline
    output["model_hash"] = stable_hash(
        {
            "backend": "ensemble",
            "decoders": list(decoders),
            "weights": [float(weight) for weight in normalized_weights],
            "source_temperatures": [float(temperature) for temperature in temperatures],
            "score_mode": score_mode_name,
            "source_baseline_debiasing": bool(source_baseline_debiasing),
            "source_emission_mode": source_emission_mode,
            "baseline_window": baseline_window,
            "baseline_group_columns": [column for column in baseline_group_columns if column in observations.columns],
            "min_probability": min_probability,
        }
    )
    return ProbabilityObservationTable(output).standardized(defaults={"backend": "ensemble", "decoder": output_decoder, "emission_mode": output_emission_mode}).frame


def summarize_ensemble_metrics(observations: pd.DataFrame, *, ece_bins: int = 10) -> pd.DataFrame:
    """Summarize ensemble observation rows as time-resolved result metrics."""
    ece_bins = _validate_positive_integer(ece_bins, name="ece_bins")
    prob_columns = probability_columns(observations)
    if "true_label" not in observations.columns or not prob_columns:
        raise ValueError("Ensemble observations must contain true_label and prob_class_* columns.")
    label_values = _label_values(prob_columns)
    group_columns = [column for column in _METRIC_GROUP_COLUMNS if column in observations.columns]
    rows: list[dict[str, object]] = []
    for row, group in _iter_metric_groups(observations, group_columns):
        values = group.loc[:, list(prob_columns)]
        _check_probabilities(values)
        probabilities = values.to_numpy(dtype=float)
        _validate_probability_matrix(
            probabilities,
            context=f"metric group {row}",
            probability_tolerance=DEFAULT_PROBABILITY_TOLERANCE,
        )
        true_positions = _label_positions(group["true_label"], label_values)
        row.update(_classification_metrics(probabilities, true_positions, ece_bins=ece_bins))
        row.update(
            {
                "n_train": "",
                "n_test": int(len(group)),
                "n_classes": int(len(prob_columns)),
                "class_names": "|".join(str(group.iloc[0].get(f"class_{label}", label)) for label in label_values),
            }
        )
        for column in _METRIC_PROVENANCE_COLUMNS:
            if column not in group.columns:
                continue
            values = group[column].drop_duplicates()
            if len(values) == 1:
                row[column] = values.iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def _parse_weights(weights: Sequence[float] | None, decoders: Sequence[str]) -> tuple[float, ...]:
    if weights is not None:
        return tuple(float(weight) for weight in weights)
    if tuple(decoders) == DEFAULT_DECODERS:
        return DEFAULT_WEIGHTS
    return tuple(1.0 for _ in decoders)


def _parse_temperatures(temperatures: Sequence[float] | None) -> tuple[float, ...] | None:
    if temperatures is None:
        return None
    return tuple(float(temperature) for temperature in temperatures)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for baseline-debiased probability ensembling."""
    parser = argparse.ArgumentParser(description="Create a baseline-debiased log-probability ensemble from NeuRepTrace observation CSVs.")
    parser.add_argument("observation_csv", nargs="+", type=Path, help="Observation CSVs or glob patterns containing source decoder probability rows.")
    parser.add_argument("--out", type=Path, required=True, help="CSV path for the ensembled probability observations.")
    parser.add_argument("--metrics-out", type=Path, help="Optional time-resolved metrics CSV computed from the ensembled observations.")
    parser.add_argument("--decoder", action="append", dest="decoders", help="Source decoder to ensemble. May be repeated; defaults to logistic and linear_svm.")
    parser.add_argument("--weight", action="append", type=float, dest="weights", help="Source decoder weight. May be repeated in the same order as --decoder.")
    parser.add_argument("--source-temperature", action="append", type=float, dest="source_temperatures", help="Per-source probability temperature before log-space averaging. Repeat in the same order as --decoder; values >1 soften, values <1 sharpen.")
    parser.add_argument("--score-mode", choices=ENSEMBLE_SCORE_MODE_CHOICES, default=DEFAULT_SCORE_MODE, help="Combine sources as weighted log probabilities, weighted probability means, confidence-weighted probabilities, agreement-weighted probabilities, or weighted rank/Borda scores before baseline debiasing.")
    parser.add_argument("--source-baseline-debiasing", action="store_true", help="Remove each source decoder's baseline log-probability offset before source fusion.")
    parser.add_argument("--source-emission-mode", default="calibrated", help="Source emission_mode to use before ensembling. Defaults to calibrated.")
    parser.add_argument("--no-source-emission-filter", action="store_true", help="Use all source emission modes instead of filtering by --source-emission-mode.")
    parser.add_argument("--baseline-window", nargs=2, type=float, metavar=("START", "STOP"), default=DEFAULT_BASELINE_WINDOW)
    parser.add_argument("--no-baseline-debiasing", action="store_true", help="Disable pre-stimulus log-probability offset removal.")
    parser.add_argument("--baseline-group-column", action="append", dest="baseline_group_columns", help="Column used for baseline-offset grouping. May be repeated; defaults to subject and fold.")
    parser.add_argument("--min-probability", type=float, default=DEFAULT_MIN_PROBABILITY, help="Lower clipping bound before taking log probabilities.")
    parser.add_argument("--output-decoder", default=DEFAULT_ENSEMBLE_DECODER)
    parser.add_argument("--output-emission-mode", default=DEFAULT_ENSEMBLE_EMISSION_MODE)
    parser.add_argument("--ece-bins", type=int, default=10, help="Number of ECE bins for --metrics-out.")
    parser.add_argument("--probability-tolerance", type=float, default=1e-3, help="Input probability row-sum tolerance.")
    args = parser.parse_args(argv)

    try:
        decoders = tuple(args.decoders or DEFAULT_DECODERS)
        weights = _parse_weights(args.weights, decoders)
        source_temperatures = _parse_temperatures(args.source_temperatures)
        source_emission_mode = None if args.no_source_emission_filter else args.source_emission_mode
        baseline_window = None if args.no_baseline_debiasing else tuple(float(value) for value in args.baseline_window)
        baseline_group_columns = tuple(args.baseline_group_columns or DEFAULT_BASELINE_GROUP_COLUMNS)

        observations = read_validated_probability_observations(
            args.observation_csv,
            profile="generic",
            probability_tolerance=args.probability_tolerance,
            require_normalized=True,
            identifier_columns=baseline_group_columns or (),
        )
        ensemble = ensemble_probability_observations(
            observations,
            decoders=decoders,
            weights=weights,
            source_emission_mode=source_emission_mode,
            baseline_window=baseline_window,
            baseline_group_columns=baseline_group_columns,
            min_probability=args.min_probability,
            source_temperatures=source_temperatures,
            score_mode=args.score_mode,
            source_baseline_debiasing=args.source_baseline_debiasing,
            probability_tolerance=args.probability_tolerance,
            output_decoder=args.output_decoder,
            output_emission_mode=args.output_emission_mode,
        )
        ProbabilityObservationTable(ensemble).to_csv(args.out)
        print(f"Wrote ensemble observations: {args.out}")
        if args.metrics_out is not None:
            metrics = summarize_ensemble_metrics(ensemble, ece_bins=args.ece_bins)
            args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
            metrics.to_csv(args.metrics_out, index=False)
            print(f"Wrote ensemble metrics: {args.metrics_out}")
    except Exception as exc:
        print(f"Observation ensembling failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
