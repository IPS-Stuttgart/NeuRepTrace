from __future__ import annotations

import csv
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder

from neureptrace import mne_time_decode as _base
from neureptrace.decoding import (
    EMISSION_MODE_CHOICES,
    make_cross_validator,
    make_decoder,
    make_tuning_cross_validator,
    normalize_anova_select_percentile,
    normalize_decoder_name,
    normalize_emission_mode,
    normalize_feature_preprocessor,
    normalize_pca_components,
    normalize_pls_components,
    normalize_tuning_scoring,
    parse_c_grid,
    predict_emission_probabilities,
    time_windows,
)
from neureptrace.observations import ProbabilityObservationTable, stable_hash


FoldNormalizationParams = dict[str, np.ndarray]


SOURCE_TIME_SELECTION_DIAGNOSTIC_COLUMNS = (
    "event",
    "split_id",
    "outer_fold",
    "emission_mode",
    "source_time_selection",
    "inner_fold",
    "window_index",
    "window_center",
    "fit_index",
    "planned_inner_window_fits",
    "estimated_sklearn_fits",
    "n_source_trials",
    "n_inner_train_trials",
    "n_inner_valid_trials",
    "n_inner_folds",
    "n_candidate_times",
    "elapsed_seconds",
    "rss_peak_mb_before",
    "rss_peak_mb_after",
    "rss_peak_mb_delta",
    "source_score",
    "selected_time",
    "time_scores",
    "weights",
    "error_type",
    "error_message",
)


def _source_time_selection_diagnostics_path(out_path: Path) -> Path:
    return out_path.with_name(f"{out_path.stem}_source_time_selection_diagnostics.csv")


def _peak_rss_mb() -> float | None:
    try:
        import resource
    except ImportError:
        return None

    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return peak / (1024.0 * 1024.0)
    return peak / 1024.0


def _format_optional_float(value: float | None) -> float | str:
    if value is None or not np.isfinite(value):
        return ""
    return float(value)


def _append_source_time_selection_diagnostic(path: Path | None, row: dict[str, object]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SOURCE_TIME_SELECTION_DIAGNOSTIC_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({column: row.get(column, "") for column in SOURCE_TIME_SELECTION_DIAGNOSTIC_COLUMNS})
        handle.flush()


def _print_source_time_progress(message: str) -> None:
    print(f"[source-time-selection] {message}", flush=True)


def _estimated_sklearn_fits(
    *,
    tune_hyperparameters: bool,
    inner_tuning_cv: int | Sequence[tuple[np.ndarray, np.ndarray]],
    tuning_c_grid: Sequence[float] | str | None,
) -> int:
    if not tune_hyperparameters:
        return 1
    if isinstance(inner_tuning_cv, int):
        n_cv_splits = inner_tuning_cv
    else:
        n_cv_splits = len(inner_tuning_cv)
    try:
        n_grid = max(1, len(parse_c_grid(tuning_c_grid)))
    except Exception:
        n_grid = 1
    return n_cv_splits * n_grid + 1


def _fit_fold_epoch_normalization(
    data: np.ndarray,
    times: np.ndarray,
    normalization: str,
    *,
    baseline_window: tuple[float, float],
    train_idx: Sequence[int] | np.ndarray,
) -> FoldNormalizationParams:
    """Fit epoch-normalization statistics from train-fold trials only."""

    normalization = _base.normalize_epoch_normalization(normalization)
    if normalization in {"none", "subject_trial_z"}:
        return {}

    train_idx = np.asarray(train_idx, dtype=int)
    if train_idx.size == 0:
        raise ValueError("Cannot fit fold-local epoch normalization without training trials.")
    train_data = np.asarray(data, dtype=float)[train_idx]

    if normalization == "subject_z":
        mean, std = _base._channel_mean_std(train_data)
        return {"mean": mean, "std": std}

    mask = _base._baseline_time_mask(times, baseline_window)
    baseline = train_data[:, :, mask]
    baseline_mean, baseline_std = _base._channel_mean_std(baseline)
    if normalization == "subject_baseline_z":
        return {"mean": baseline_mean, "std": baseline_std}

    if normalization == "subject_baseline_whiten":
        return {
            "mean": baseline_mean,
            "whitening": _base._baseline_channel_whitening_matrix(train_data, times, baseline_window),
        }

    raise ValueError(f"Unsupported normalization: {normalization}")


def _apply_fold_epoch_normalization(
    data: np.ndarray,
    normalization: str,
    params: FoldNormalizationParams,
) -> np.ndarray:
    """Apply fold-local epoch-normalization parameters to train and test trials."""

    data = np.asarray(data, dtype=float)
    normalization = _base.normalize_epoch_normalization(normalization)
    if normalization == "none":
        return data

    if normalization == "subject_trial_z":
        mean = data.mean(axis=(1, 2), keepdims=True)
        std = _base._nonzero_std(data.std(axis=(1, 2), keepdims=True))
        return (data - mean) / std

    if normalization in {"subject_z", "subject_baseline_z"}:
        return (data - params["mean"]) / params["std"]

    if normalization == "subject_baseline_whiten":
        centered = data - params["mean"]
        whitened = np.einsum("ntc,dc->ntd", np.transpose(centered, (0, 2, 1)), params["whitening"])
        return np.transpose(whitened, (0, 2, 1))

    raise ValueError(f"Unsupported normalization: {normalization}")


def _normalize_epoch_data_for_fold(
    data: np.ndarray,
    times: np.ndarray,
    normalization: str,
    *,
    baseline_window: tuple[float, float],
    train_idx: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Normalize all epochs with statistics fitted only on ``train_idx``."""

    params = _fit_fold_epoch_normalization(
        data,
        times,
        normalization,
        baseline_window=baseline_window,
        train_idx=train_idx,
    )
    return _apply_fold_epoch_normalization(data, normalization, params)


def _fit_foldlocal_source_time_selector(
    *,
    split_id: str,
    outer_fold: int,
    raw_data: np.ndarray,
    times: np.ndarray,
    normalization: str,
    baseline_window: tuple[float, float],
    candidate_windows: Sequence[_base.TimeWindow],
    train_idx: np.ndarray,
    train_labels: np.ndarray,
    train_groups: np.ndarray | None,
    decoder_name: str,
    emission_mode: str,
    max_iter: int,
    feature_preprocessor: str,
    pca_components: int | float | str | None,
    tune_hyperparameters: bool,
    tuning_cv_splits: int,
    tuning_scoring: str,
    tuning_c_grid: Sequence[float] | str | None,
    classes: np.ndarray,
    class_prior_correction: str,
    mode: str,
    diagnostics_out_path: Path | None,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, object]]:
    """Learn response-time weights with inner source-only fold-local decoding."""

    inner_splits = list(make_tuning_cross_validator(train_labels, train_groups, tuning_cv_splits))
    if not inner_splits:
        raise ValueError("Source-time selection needs at least one inner validation split.")

    train_idx = np.asarray(train_idx, dtype=int)
    planned_inner_window_fits = len(inner_splits) * len(candidate_windows)
    _print_source_time_progress(
        "start "
        f"split={split_id} outer_fold={outer_fold} mode={mode} emission_mode={emission_mode} "
        f"source_trials={len(train_idx)} inner_folds={len(inner_splits)} "
        f"candidate_times={len(candidate_windows)} planned_inner_window_fits={planned_inner_window_fits}"
    )
    _append_source_time_selection_diagnostic(
        diagnostics_out_path,
        {
            "event": "planned",
            "split_id": split_id,
            "outer_fold": outer_fold,
            "emission_mode": emission_mode,
            "source_time_selection": mode,
            "planned_inner_window_fits": planned_inner_window_fits,
            "n_source_trials": len(train_idx),
            "n_inner_folds": len(inner_splits),
            "n_candidate_times": len(candidate_windows),
        },
    )

    validation_probabilities: list[list[np.ndarray]] = [[] for _ in candidate_windows]
    validation_labels: list[np.ndarray] = []
    fit_index = 0
    for inner_fold, (inner_train_local, inner_valid_local) in enumerate(inner_splits):
        inner_train_global = train_idx[inner_train_local]
        inner_valid_global = train_idx[inner_valid_local]
        normalize_start = time.perf_counter()
        normalize_rss_before = _peak_rss_mb()
        _print_source_time_progress(
            "normalize-start "
            f"split={split_id} outer_fold={outer_fold} inner_fold={inner_fold + 1}/{len(inner_splits)} "
            f"inner_train_trials={len(inner_train_local)} inner_valid_trials={len(inner_valid_local)}"
        )
        try:
            inner_data = _normalize_epoch_data_for_fold(
                raw_data,
                times,
                normalization,
                baseline_window=baseline_window,
                train_idx=inner_train_global,
            )
        except Exception as exc:
            normalize_rss_after = _peak_rss_mb()
            elapsed = time.perf_counter() - normalize_start
            _append_source_time_selection_diagnostic(
                diagnostics_out_path,
                {
                    "event": "normalization_error",
                    "split_id": split_id,
                    "outer_fold": outer_fold,
                    "emission_mode": emission_mode,
                    "source_time_selection": mode,
                    "inner_fold": inner_fold,
                    "planned_inner_window_fits": planned_inner_window_fits,
                    "n_source_trials": len(train_idx),
                    "n_inner_train_trials": len(inner_train_local),
                    "n_inner_valid_trials": len(inner_valid_local),
                    "n_inner_folds": len(inner_splits),
                    "n_candidate_times": len(candidate_windows),
                    "elapsed_seconds": elapsed,
                    "rss_peak_mb_before": _format_optional_float(normalize_rss_before),
                    "rss_peak_mb_after": _format_optional_float(normalize_rss_after),
                    "rss_peak_mb_delta": _format_optional_float(
                        None if normalize_rss_before is None or normalize_rss_after is None else normalize_rss_after - normalize_rss_before
                    ),
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                },
            )
            _print_source_time_progress(
                "normalization-error "
                f"split={split_id} outer_fold={outer_fold} inner_fold={inner_fold + 1}/{len(inner_splits)} "
                f"elapsed={elapsed:.2f}s error={type(exc).__name__}: {exc}"
            )
            raise
        normalize_rss_after = _peak_rss_mb()
        normalize_elapsed = time.perf_counter() - normalize_start
        _append_source_time_selection_diagnostic(
            diagnostics_out_path,
            {
                "event": "inner_fold_normalized",
                "split_id": split_id,
                "outer_fold": outer_fold,
                "emission_mode": emission_mode,
                "source_time_selection": mode,
                "inner_fold": inner_fold,
                "planned_inner_window_fits": planned_inner_window_fits,
                "n_source_trials": len(train_idx),
                "n_inner_train_trials": len(inner_train_local),
                "n_inner_valid_trials": len(inner_valid_local),
                "n_inner_folds": len(inner_splits),
                "n_candidate_times": len(candidate_windows),
                "elapsed_seconds": normalize_elapsed,
                "rss_peak_mb_before": _format_optional_float(normalize_rss_before),
                "rss_peak_mb_after": _format_optional_float(normalize_rss_after),
                "rss_peak_mb_delta": _format_optional_float(
                    None if normalize_rss_before is None or normalize_rss_after is None else normalize_rss_after - normalize_rss_before
                ),
            },
        )
        _print_source_time_progress(
            "normalize-done "
            f"split={split_id} outer_fold={outer_fold} inner_fold={inner_fold + 1}/{len(inner_splits)} "
            f"elapsed={normalize_elapsed:.2f}s rss_peak_mb={_format_optional_float(normalize_rss_after)}"
        )

        validation_labels.append(train_labels[inner_valid_local])
        for window_index, window in enumerate(candidate_windows):
            fit_index += 1
            features = _base._features_for_window(inner_data, window)
            inner_tuning_cv = (
                list(
                    make_tuning_cross_validator(
                        train_labels[inner_train_local],
                        None if train_groups is None else train_groups[inner_train_local],
                        tuning_cv_splits,
                    )
                )
                if tune_hyperparameters
                else 3
            )
            estimated_fit_count = _estimated_sklearn_fits(
                tune_hyperparameters=tune_hyperparameters,
                inner_tuning_cv=inner_tuning_cv,
                tuning_c_grid=tuning_c_grid,
            )
            fit_start = time.perf_counter()
            fit_rss_before = _peak_rss_mb()
            _print_source_time_progress(
                "fit-start "
                f"split={split_id} outer_fold={outer_fold} inner_fold={inner_fold + 1}/{len(inner_splits)} "
                f"window={window_index + 1}/{len(candidate_windows)} center={window[2]:.3f}s "
                f"fit={fit_index}/{planned_inner_window_fits} "
                f"estimated_sklearn_fits={estimated_fit_count} "
                f"inner_train_trials={len(inner_train_local)} inner_valid_trials={len(inner_valid_local)}"
            )
            try:
                model = make_decoder(
                    decoder_name,
                    max_iter=max_iter,
                    emission_mode=emission_mode,
                    feature_preprocessor=feature_preprocessor,
                    pca_components=pca_components,
                    tune_hyperparameters=tune_hyperparameters,
                    tuning_cv=inner_tuning_cv,
                    tuning_scoring=tuning_scoring,
                    tuning_c_grid=tuning_c_grid,
                )
                model.fit(features[inner_train_global], train_labels[inner_train_local])
                probabilities = _base._align_probability_columns(
                    predict_emission_probabilities(
                        model,
                        features[inner_valid_global],
                        emission_mode=emission_mode,
                    ),
                    model=model,
                    classes=classes,
                )
                probabilities = _base._apply_class_prior_correction(
                    probabilities,
                    train_labels[inner_train_local],
                    classes,
                    class_prior_correction,
                )
            except Exception as exc:
                fit_rss_after = _peak_rss_mb()
                elapsed = time.perf_counter() - fit_start
                _append_source_time_selection_diagnostic(
                    diagnostics_out_path,
                    {
                        "event": "fit_error",
                        "split_id": split_id,
                        "outer_fold": outer_fold,
                        "emission_mode": emission_mode,
                        "source_time_selection": mode,
                        "inner_fold": inner_fold,
                        "window_index": window_index,
                        "window_center": float(window[2]),
                        "fit_index": fit_index,
                        "planned_inner_window_fits": planned_inner_window_fits,
                        "estimated_sklearn_fits": estimated_fit_count,
                        "n_source_trials": len(train_idx),
                        "n_inner_train_trials": len(inner_train_local),
                        "n_inner_valid_trials": len(inner_valid_local),
                        "n_inner_folds": len(inner_splits),
                        "n_candidate_times": len(candidate_windows),
                        "elapsed_seconds": elapsed,
                        "rss_peak_mb_before": _format_optional_float(fit_rss_before),
                        "rss_peak_mb_after": _format_optional_float(fit_rss_after),
                        "rss_peak_mb_delta": _format_optional_float(
                            None if fit_rss_before is None or fit_rss_after is None else fit_rss_after - fit_rss_before
                        ),
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    },
                )
                _print_source_time_progress(
                    "fit-error "
                    f"split={split_id} outer_fold={outer_fold} inner_fold={inner_fold + 1}/{len(inner_splits)} "
                    f"window={window_index + 1}/{len(candidate_windows)} center={window[2]:.3f}s "
                    f"fit={fit_index}/{planned_inner_window_fits} elapsed={elapsed:.2f}s "
                    f"error={type(exc).__name__}: {exc}"
                )
                raise
            fit_rss_after = _peak_rss_mb()
            fit_elapsed = time.perf_counter() - fit_start
            _append_source_time_selection_diagnostic(
                diagnostics_out_path,
                {
                    "event": "fit_complete",
                    "split_id": split_id,
                    "outer_fold": outer_fold,
                    "emission_mode": emission_mode,
                    "source_time_selection": mode,
                    "inner_fold": inner_fold,
                    "window_index": window_index,
                    "window_center": float(window[2]),
                    "fit_index": fit_index,
                    "planned_inner_window_fits": planned_inner_window_fits,
                    "estimated_sklearn_fits": estimated_fit_count,
                    "n_source_trials": len(train_idx),
                    "n_inner_train_trials": len(inner_train_local),
                    "n_inner_valid_trials": len(inner_valid_local),
                    "n_inner_folds": len(inner_splits),
                    "n_candidate_times": len(candidate_windows),
                    "elapsed_seconds": fit_elapsed,
                    "rss_peak_mb_before": _format_optional_float(fit_rss_before),
                    "rss_peak_mb_after": _format_optional_float(fit_rss_after),
                    "rss_peak_mb_delta": _format_optional_float(
                        None if fit_rss_before is None or fit_rss_after is None else fit_rss_after - fit_rss_before
                    ),
                },
            )
            validation_probabilities[window_index].append(probabilities)
            _print_source_time_progress(
                "fit-done "
                f"split={split_id} outer_fold={outer_fold} inner_fold={inner_fold + 1}/{len(inner_splits)} "
                f"window={window_index + 1}/{len(candidate_windows)} center={window[2]:.3f}s "
                f"fit={fit_index}/{planned_inner_window_fits} elapsed={fit_elapsed:.2f}s "
                f"rss_peak_mb={_format_optional_float(fit_rss_after)}"
            )

    labels = np.concatenate(validation_labels)
    probability_cube = np.stack([np.vstack(parts) for parts in validation_probabilities], axis=1)
    time_scores = [
        float(balanced_accuracy_score(labels, probability_cube[:, window_index, :].argmax(axis=1)))
        for window_index in range(len(candidate_windows))
    ]

    selection_start = time.perf_counter()
    selection_rss_before = _peak_rss_mb()
    try:
        if mode == "source_oof_best_time":
            best_index = int(np.argmax(time_scores))
            weights = np.zeros(len(candidate_windows), dtype=float)
            weights[best_index] = 1.0
            source_score = time_scores[best_index]
            bias = None
            objective: float | None = None
        elif mode == "source_oof_time_weighted_logits":
            best_weights = None
            source_score = -np.inf
            for weights_candidate in _base._nonnegative_weight_candidates_with_uniform(len(candidate_windows)):
                probabilities = _base._combine_probability_logits(probability_cube, weights_candidate)
                score = float(balanced_accuracy_score(labels, probabilities.argmax(axis=1)))
                if score > source_score:
                    best_weights = weights_candidate
                    source_score = score
            if best_weights is None:
                raise ValueError("No source-time-selection weights were selected.")
            weights = best_weights
            bias = None
            objective = None
        elif mode == "source_oof_classwise_time_weighted_logits":
            weights, source_score = _base._fit_classwise_nonnegative_time_weights(probability_cube, labels)
            bias = None
            objective = None
        elif mode == "source_oof_logit_stacker":
            weights, bias, source_score, objective = _base._fit_logit_stacker_time_weights_and_bias(probability_cube, labels)
        else:
            raise ValueError(f"Unknown source-time-selection mode '{mode}'.")
    except Exception as exc:
        selection_rss_after = _peak_rss_mb()
        elapsed = time.perf_counter() - selection_start
        _append_source_time_selection_diagnostic(
            diagnostics_out_path,
            {
                "event": "selection_error",
                "split_id": split_id,
                "outer_fold": outer_fold,
                "emission_mode": emission_mode,
                "source_time_selection": mode,
                "planned_inner_window_fits": planned_inner_window_fits,
                "n_source_trials": len(train_idx),
                "n_inner_folds": len(inner_splits),
                "n_candidate_times": len(candidate_windows),
                "elapsed_seconds": elapsed,
                "rss_peak_mb_before": _format_optional_float(selection_rss_before),
                "rss_peak_mb_after": _format_optional_float(selection_rss_after),
                "rss_peak_mb_delta": _format_optional_float(
                    None if selection_rss_before is None or selection_rss_after is None else selection_rss_after - selection_rss_before
                ),
                "time_scores": "|".join(f"{score:.12g}" for score in time_scores),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            },
        )
        _print_source_time_progress(
            "selection-error "
            f"split={split_id} outer_fold={outer_fold} mode={mode} elapsed={elapsed:.2f}s "
            f"error={type(exc).__name__}: {exc}"
        )
        raise

    time_mass = weights if weights.ndim == 1 else weights.sum(axis=0)
    metadata = {
        "source_time_selection": mode,
        "source_time_selection_candidate_times": "|".join(f"{window[2]:.12g}" for window in candidate_windows),
        "source_time_selection_time_scores": "|".join(f"{score:.12g}" for score in time_scores),
        "source_time_selection_weights": _base._format_source_time_weights(weights),
        "source_time_selection_selected_time": float(candidate_windows[int(np.argmax(time_mass))][2]),
        "source_time_selection_inner_score": float(source_score),
        "source_time_selection_weight_type": "classwise" if weights.ndim == 2 else ("stacker" if bias is not None else "global"),
        "source_time_selection_normalization_scope": "inner_train_fold",
    }
    if bias is not None:
        metadata.update(
            {
                "source_time_selection_stacker_type": _base.SOURCE_TIME_STACKER_TYPE,
                "source_time_selection_stacker_regularization": _base.SOURCE_TIME_STACKER_REGULARIZATION,
                "source_time_selection_class_bias": _base._format_source_time_bias(bias),
                "source_time_selection_inner_objective": float(objective) if objective is not None else "",
            }
        )
    selection_rss_after = _peak_rss_mb()
    selection_elapsed = time.perf_counter() - selection_start
    _append_source_time_selection_diagnostic(
        diagnostics_out_path,
        {
            "event": "selection_complete",
            "split_id": split_id,
            "outer_fold": outer_fold,
            "emission_mode": emission_mode,
            "source_time_selection": mode,
            "planned_inner_window_fits": planned_inner_window_fits,
            "n_source_trials": len(train_idx),
            "n_inner_folds": len(inner_splits),
            "n_candidate_times": len(candidate_windows),
            "elapsed_seconds": selection_elapsed,
            "rss_peak_mb_before": _format_optional_float(selection_rss_before),
            "rss_peak_mb_after": _format_optional_float(selection_rss_after),
            "rss_peak_mb_delta": _format_optional_float(
                None if selection_rss_before is None or selection_rss_after is None else selection_rss_after - selection_rss_before
            ),
            "source_score": float(source_score),
            "selected_time": metadata["source_time_selection_selected_time"],
            "time_scores": metadata["source_time_selection_time_scores"],
            "weights": metadata["source_time_selection_weights"],
        },
    )
    _print_source_time_progress(
        "selection-complete "
        f"split={split_id} outer_fold={outer_fold} mode={mode} "
        f"source_score={float(source_score):.4f} selected_time={metadata['source_time_selection_selected_time']:.3f}s "
        f"elapsed={selection_elapsed:.2f}s diagnostics={diagnostics_out_path}"
    )
    return weights, bias, metadata


def run_time_resolved_decode(
    epochs_path: Path,
    label_column: str,
    out_path: Path,
    *,
    dataset_name: str | None = None,
    metadata_csv: Path | None = None,
    input_format: str = "mne-epochs",
    fieldtrip_root_path: str | None = None,
    fieldtrip_label_base: float | None = 1.0,
    fieldtrip_ch_type: str = "grad",
    fieldtrip_trim_overlong_labels: bool = True,
    group_column: str | None = None,
    outer_test_groups: Sequence[object] | str | None = None,
    picks: str = "data",
    tmin: float | None = None,
    tmax: float | None = None,
    window_ms: float = 20.0,
    step_ms: float = 10.0,
    n_splits: int = 5,
    max_iter: int = 1000,
    decoder: str = "logistic",
    emission_mode: str = "calibrated",
    feature_preprocessor: str = "none",
    pca_components: int | float | str | None = None,
    normalization: str = "none",
    baseline_window: tuple[float, float] | None = _base.DEFAULT_BASELINE_WINDOW,
    tune_hyperparameters: bool = False,
    tuning_cv_splits: int = 3,
    tuning_scoring: str = "accuracy",
    tuning_c_grid: Sequence[float] | str | None = None,
    calibration_out_path: Path | None = None,
    calibration_bins: int = 10,
    observation_out_path: Path | None = None,
    subject: str | None = None,
    decode_window: tuple[float, float] | None = None,
    temporal_train_window: tuple[float, float] | None = None,
    temporal_train_mode: str = "window_ensemble",
    time_decode_backend: str = "sklearn",
    class_prior_correction: str = "none",
    source_calibration: str = "none",
    source_time_selection: str = "none",
    source_time_selection_times: Sequence[float] | str | None = None,
    source_time_selection_output_time: float = 0.184,
    alignment_method: str = "none",
    alignment_anchor_mode: str = "class_mean",
    alignment_anchor_column: str | None = None,
    alignment_repetition_cap: int | str | None = 16,
    alignment_components: int | float | str | None = 64,
    alignment_times: Sequence[float] | str | None = None,
    alignment_target_projection: str = "group_projection",
    alignment_target_calibration_per_anchor: int | str | None = 1,
    alignment_target_calibration_seed: int = 13,
    label_shuffle_control: bool = False,
    label_shuffle_seed: int = 13,
) -> pd.DataFrame:
    """Run time-resolved decoding with train-fold-local epoch normalization.

    Subject-level normalization statistics are fitted separately inside each
    outer cross-validation train fold and then applied to that fold's train and
    held-out trials. This prevents transductive leakage from held-out trials
    into ``subject_z``, ``subject_baseline_z``, and ``subject_baseline_whiten``.
    """

    label_shuffle_control = _base._normalize_bool(label_shuffle_control, name="label_shuffle_control")
    normalized_temporal_train_window = _base._normalize_temporal_train_window(temporal_train_window)
    epochs, metadata = _base._load_epochs_and_metadata(
        epochs_path,
        metadata_csv,
        input_format=input_format,
        label_column=label_column,
        group_column=group_column,
        alignment_anchor_column=alignment_anchor_column,
        fieldtrip_root_path=fieldtrip_root_path,
        fieldtrip_label_base=fieldtrip_label_base,
        fieldtrip_trim_overlong_labels=fieldtrip_trim_overlong_labels,
        fieldtrip_ch_type=fieldtrip_ch_type,
    )
    decoder_name = normalize_decoder_name(decoder)
    emission_modes = list(EMISSION_MODE_CHOICES) if emission_mode == "both" else [normalize_emission_mode(emission_mode)]
    feature_preprocessor_name = normalize_feature_preprocessor(feature_preprocessor)
    normalization_name = _base.normalize_epoch_normalization(normalization)
    time_decode_backend = _base.normalize_time_decode_backend(time_decode_backend)
    if time_decode_backend != "sklearn":
        raise ValueError("Fold-local normalization currently supports only the sklearn time-decode backend.")
    label_shuffle_control = bool(label_shuffle_control)
    label_shuffle_seed = int(label_shuffle_seed)
    alignment_target_calibration_seed = int(alignment_target_calibration_seed)
    dataset_name_value = "" if dataset_name is None else str(dataset_name)
    baseline_window_value = _base._normalize_baseline_window(baseline_window)
    if feature_preprocessor_name == "none" and pca_components is not None:
        raise ValueError(
            "pca_components can only be set when feature_preprocessor is 'pca', 'pca_whiten', 'anova_select', or 'pls_da'."
        )
    if feature_preprocessor_name == "anova_select":
        pca_components_value = normalize_anova_select_percentile(pca_components)
    elif feature_preprocessor_name == "pls_da":
        pca_components_value = normalize_pls_components(pca_components)
    elif feature_preprocessor_name != "none":
        pca_components_value = normalize_pca_components(pca_components)
    else:
        pca_components_value = None
    tuning_scoring = normalize_tuning_scoring(tuning_scoring)
    tuning_c_grid_values = parse_c_grid(tuning_c_grid)
    normalized_decode_window = _base._normalize_decode_window(decode_window)
    temporal_train_mode_name = _base._normalize_temporal_train_mode(temporal_train_mode)
    class_prior_correction_name = _base.normalize_class_prior_correction(class_prior_correction)
    source_calibration_name = _base.normalize_source_calibration(source_calibration)
    source_time_selection_name = _base.normalize_source_time_selection(source_time_selection)
    source_time_selection_time_values = _base._parse_float_sequence(
        source_time_selection_times,
        default=_base.DEFAULT_SOURCE_TIME_SELECTION_TIMES,
    )
    source_time_selection_output_time = float(source_time_selection_output_time)
    alignment_config = _base.source_alignment_config(
        method=alignment_method,
        anchor_mode=alignment_anchor_mode,
        anchor_column=alignment_anchor_column,
        repetition_cap=alignment_repetition_cap,
        components=alignment_components,
        times=alignment_times,
        target_projection=alignment_target_projection,
        target_calibration_per_anchor=alignment_target_calibration_per_anchor,
        target_calibration_seed=alignment_target_calibration_seed,
    )
    _base._require_same_decode_window_alignment(alignment_config)
    outer_test_groups_value = _base._normalize_outer_test_groups(outer_test_groups)
    if alignment_config.enabled:
        if group_column is None:
            raise ValueError("source alignment requires group_column so source subjects can be identified.")
        if normalized_temporal_train_window is not None:
            raise ValueError("source alignment currently supports same-time decoding only.")
        if source_time_selection_name != "none":
            raise ValueError("source alignment should be combined with posthoc response-window aggregation, not source_time_selection.")
        if source_calibration_name != "none":
            raise ValueError("source alignment currently requires source_calibration='none'.")
    if source_time_selection_name != "none" and normalized_temporal_train_window is not None:
        raise ValueError("source_time_selection currently supports same-time decoding only.")
    if source_time_selection_name != "none" and source_calibration_name != "none":
        raise ValueError("source_time_selection should be run with source_calibration='none'.")

    if label_column not in metadata.columns:
        raise ValueError(f"Label column '{label_column}' not found in metadata.")
    if group_column is not None and group_column not in metadata.columns:
        raise ValueError(f"Group column '{group_column}' not found in metadata.")

    epochs = epochs.copy().pick(picks)
    if tmin is not None or tmax is not None:
        epochs.crop(tmin=tmin, tmax=tmax)

    raw_labels = metadata[label_column].to_numpy()
    keep = pd.notna(raw_labels)
    original_indices = np.arange(len(raw_labels))[keep]
    epochs = epochs[keep]
    raw_labels = raw_labels[keep]
    metadata = metadata.loc[keep].reset_index(drop=True)

    encoder = LabelEncoder()
    labels = encoder.fit_transform(raw_labels)
    groups = metadata[group_column].to_numpy() if group_column else None
    session_values = metadata["session"].to_numpy() if "session" in metadata.columns else groups
    alignment_needs_anchor_values = (
        alignment_config.enabled and alignment_config.method not in _base.SOURCE_ALIGNMENT_UNSUPERVISED_METHODS
    )
    alignment_anchor_info = (
        _base._alignment_anchor_values(
            metadata,
            labels,
            label_column=label_column,
            anchor_mode=alignment_config.anchor_mode,
            anchor_column=alignment_config.anchor_column,
        )
        if alignment_needs_anchor_values
        else _base.AlignmentAnchorValues(values=None, column="", source="")
    )
    if alignment_needs_anchor_values:
        alignment_config = replace(alignment_config, anchor_column=alignment_anchor_info.column)
    splitter_name = "stratified-group-kfold" if groups is not None else "stratified-kfold"
    split_id = f"{splitter_name}-{n_splits}"
    if normalized_temporal_train_window is None:
        temporal_mode = "same_time"
    elif temporal_train_mode_name == "pooled":
        temporal_mode = "train_window_pooled"
    else:
        temporal_mode = "train_window_ensemble"
    preprocessing_hash = stable_hash(
        {
            "picks": picks,
            "tmin": tmin,
            "tmax": tmax,
            "window_ms": window_ms,
            "step_ms": step_ms,
            "feature_preprocessor": feature_preprocessor_name,
            "pca_components": pca_components_value,
            "normalization": normalization_name,
            "normalization_scope": "train_fold",
            "baseline_window": baseline_window_value,
            "decode_window": normalized_decode_window,
            "temporal_train_window": normalized_temporal_train_window,
            "temporal_train_mode": None if normalized_temporal_train_window is None else temporal_train_mode_name,
            "class_prior_correction": class_prior_correction_name,
            "source_calibration": source_calibration_name,
            "source_time_selection": source_time_selection_name,
            "source_time_selection_times": source_time_selection_time_values,
            "source_alignment": alignment_config.static_metadata() if alignment_config.enabled else {},
            "outer_test_groups": outer_test_groups_value,
        }
    )
    default_model_hash = _base._model_hash(
        decoder_name=decoder_name,
        emission_mode=emission_mode,
        max_iter=max_iter,
        feature_preprocessor=feature_preprocessor_name,
        pca_components=pca_components_value,
        normalization=normalization_name,
        baseline_window=baseline_window_value,
        temporal_mode=temporal_mode,
        temporal_train_window=normalized_temporal_train_window,
        tune_hyperparameters=tune_hyperparameters,
        tuning_cv_splits=tuning_cv_splits,
        tuning_scoring=tuning_scoring,
        tuning_c_grid=tuning_c_grid_values,
        class_prior_correction=class_prior_correction_name,
        source_calibration=source_calibration_name,
        source_time_selection=source_time_selection_name,
        source_time_selection_times=source_time_selection_time_values,
        alignment_metadata=alignment_config.static_metadata() if alignment_config.enabled else None,
        label_shuffle_control=label_shuffle_control,
        label_shuffle_seed=label_shuffle_seed,
    )

    raw_data = epochs.get_data(copy=False)
    classes = np.arange(len(encoder.classes_))
    rows: list[dict] = []
    calibration_rows: list[dict] = []
    observation_rows: list[dict] = []
    alignment_diagnostic_rows: list[dict[str, object]] = []
    alignment_anchor_availability_rows: list[dict[str, object]] = []
    all_windows = time_windows(epochs.times, window_ms=window_ms, step_ms=step_ms)
    windows = _base._select_decode_windows(all_windows, normalized_decode_window)
    selected_train_windows = _base._select_temporal_train_windows(all_windows, normalized_temporal_train_window)
    splits = _base._filter_splits_for_outer_test_groups(
        list(enumerate(make_cross_validator(labels, groups, n_splits))),
        groups,
        outer_test_groups_value,
    )

    if source_time_selection_name != "none":
        candidate_windows = _base._nearest_candidate_windows(windows, source_time_selection_time_values)
        selection_decoder_name = f"{decoder_name}_{_base.SOURCE_TIME_SELECTION_OUTPUT_DECODER_SUFFIX[source_time_selection_name]}"
        candidate_centers = [window[2] for window in candidate_windows]
        source_time_diagnostics_out_path = _source_time_selection_diagnostics_path(out_path)
        if source_time_diagnostics_out_path.exists():
            source_time_diagnostics_out_path.unlink()
        _print_source_time_progress(f"writing diagnostics to {source_time_diagnostics_out_path}")
        for fold, (train_idx, test_idx) in splits:
            fold_data = _normalize_epoch_data_for_fold(
                raw_data,
                epochs.times,
                normalization_name,
                baseline_window=baseline_window_value,
                train_idx=train_idx,
            )
            feature_cache = {time_window: _base._features_for_window(fold_data, time_window) for time_window in candidate_windows}
            test_labels = labels[test_idx]
            train_labels = _base._fold_training_labels(
                labels,
                train_idx,
                label_shuffle_control=label_shuffle_control,
                label_shuffle_seed=label_shuffle_seed,
                context=(split_id, fold, "foldlocal", source_time_selection_name, *candidate_centers),
            )
            train_groups = None if groups is None else groups[train_idx]
            for current_emission_mode in emission_modes:
                weights, bias, selection_metadata = _fit_foldlocal_source_time_selector(
                    split_id=split_id,
                    outer_fold=fold,
                    raw_data=raw_data,
                    times=epochs.times,
                    normalization=normalization_name,
                    baseline_window=baseline_window_value,
                    candidate_windows=candidate_windows,
                    train_idx=train_idx,
                    train_labels=train_labels,
                    train_groups=train_groups,
                    decoder_name=decoder_name,
                    emission_mode=current_emission_mode,
                    max_iter=max_iter,
                    feature_preprocessor=feature_preprocessor_name,
                    pca_components=pca_components_value,
                    tune_hyperparameters=tune_hyperparameters,
                    tuning_cv_splits=tuning_cv_splits,
                    tuning_scoring=tuning_scoring,
                    tuning_c_grid=tuning_c_grid_values,
                    classes=classes,
                    class_prior_correction=class_prior_correction_name,
                    mode=source_time_selection_name,
                    diagnostics_out_path=source_time_diagnostics_out_path,
                )
                test_probability_parts: list[np.ndarray] = []
                final_tuning_metadata: dict[str, object] = {}
                selected_indices = _base._source_time_active_indices(weights)
                for window_index in selected_indices:
                    window = candidate_windows[window_index]
                    features = feature_cache[window]
                    tuning_cv = (
                        make_tuning_cross_validator(train_labels, train_groups, tuning_cv_splits)
                        if tune_hyperparameters
                        else 3
                    )
                    model = make_decoder(
                        decoder_name,
                        max_iter=max_iter,
                        emission_mode=current_emission_mode,
                        feature_preprocessor=feature_preprocessor_name,
                        pca_components=pca_components_value,
                        tune_hyperparameters=tune_hyperparameters,
                        tuning_cv=tuning_cv,
                        tuning_scoring=tuning_scoring,
                        tuning_c_grid=tuning_c_grid_values,
                    )
                    model.fit(features[train_idx], train_labels)
                    probabilities = _base._align_probability_columns(
                        predict_emission_probabilities(
                            model,
                            features[test_idx],
                            emission_mode=current_emission_mode,
                        ),
                        model=model,
                        classes=classes,
                    )
                    probabilities = _base._apply_class_prior_correction(
                        probabilities,
                        train_labels,
                        classes,
                        class_prior_correction_name,
                    )
                    test_probability_parts.append(probabilities)
                    if not final_tuning_metadata:
                        final_tuning_metadata = _base._tuning_metadata(
                            model,
                            tune_hyperparameters=tune_hyperparameters,
                            tuning_cv_splits=tuning_cv_splits,
                            tuning_scoring=tuning_scoring,
                            tuning_c_grid=tuning_c_grid_values,
                        )
                if not test_probability_parts:
                    raise ValueError("Source-time selection produced no final test probabilities.")
                probability_cube = np.stack(test_probability_parts, axis=1)
                probabilities = _base._combine_source_time_probabilities(
                    probability_cube,
                    weights,
                    selected_indices,
                    bias=bias,
                )
                tuning_metadata = {**final_tuning_metadata, **selection_metadata}
                selected_windows = [candidate_windows[index] for index in selected_indices]
                synthetic_window = (
                    min(window[0] for window in selected_windows),
                    max(window[1] for window in selected_windows),
                    source_time_selection_output_time,
                )
                current_model_hash = _base._model_hash(
                    decoder_name=selection_decoder_name,
                    emission_mode=current_emission_mode,
                    max_iter=max_iter,
                    feature_preprocessor=feature_preprocessor_name,
                    pca_components=pca_components_value,
                    normalization=normalization_name,
                    baseline_window=baseline_window_value,
                    temporal_mode=source_time_selection_name,
                    temporal_train_window=None,
                    train_window_centers=candidate_centers,
                    tune_hyperparameters=tune_hyperparameters,
                    tuning_cv_splits=tuning_cv_splits,
                    tuning_scoring=tuning_scoring,
                    tuning_c_grid=tuning_c_grid_values,
                    tuning_metadata=tuning_metadata,
                    class_prior_correction=class_prior_correction_name,
                    source_calibration=source_calibration_name,
                    source_time_selection=source_time_selection_name,
                    source_time_selection_times=source_time_selection_time_values,
                    label_shuffle_control=label_shuffle_control,
                    label_shuffle_seed=label_shuffle_seed,
                )
                _base._append_decoded_outputs(
                    rows=rows,
                    calibration_rows=calibration_rows,
                    observation_rows=observation_rows,
                    probabilities=probabilities,
                    test_labels=test_labels,
                    test_idx=test_idx,
                    original_indices=original_indices,
                    session_values=session_values,
                    groups=groups,
                    group_column=group_column,
                    classes=classes,
                    class_names=encoder.classes_,
                    fold=fold,
                    n_train=len(train_idx),
                    decoder_name=selection_decoder_name,
                    emission_mode=current_emission_mode,
                    feature_preprocessor_name=feature_preprocessor_name,
                    pca_components_value=pca_components_value,
                    normalization_name=normalization_name,
                    baseline_window=baseline_window_value,
                    time_window=synthetic_window,
                    epochs=epochs,
                    split_id=split_id,
                    preprocessing_hash=preprocessing_hash,
                    model_hash=current_model_hash,
                    temporal_mode=source_time_selection_name,
                    temporal_train_window=None,
                    train_time=source_time_selection_output_time,
                    train_window_start=float(min(epochs.times[window[0]] for window in selected_windows)),
                    train_window_stop=float(max(epochs.times[window[1] - 1] for window in selected_windows)),
                    n_train_windows=len(selected_windows),
                    calibration_out_path=calibration_out_path,
                    calibration_bins=calibration_bins,
                    observation_out_path=observation_out_path,
                    subject=subject,
                    tuning_metadata=tuning_metadata,
                    class_prior_correction=class_prior_correction_name,
                    source_calibration_metadata=_base.source_calibration_metadata(_base.SourceProbabilityCalibrator(mode="none")),
                    label_shuffle_control=label_shuffle_control,
                    label_shuffle_seed=label_shuffle_seed,
                    outer_test_groups=outer_test_groups_value,
                )
    elif selected_train_windows is None:
        for fold, (train_idx, test_idx) in splits:
            fold_data = _normalize_epoch_data_for_fold(
                raw_data,
                epochs.times,
                normalization_name,
                baseline_window=baseline_window_value,
                train_idx=train_idx,
            )
            test_labels = labels[test_idx]
            train_labels = _base._fold_training_labels(
                labels,
                train_idx,
                label_shuffle_control=label_shuffle_control,
                label_shuffle_seed=label_shuffle_seed,
                context=(split_id, fold, "foldlocal_same_time"),
            )
            for time_window in windows:
                features = _base._features_for_window(fold_data, time_window)
                start, stop, center = time_window
                target_split = _base._alignment_target_calibration_split(
                    labels=labels,
                    test_idx=test_idx,
                    alignment_config=alignment_config,
                    anchor_values=alignment_anchor_info.values,
                    seed=alignment_target_calibration_seed,
                    context=(split_id, fold, "foldlocal_same_time", center),
                )
                scored_test_idx = target_split.evaluation_indices
                target_calibration_idx = target_split.calibration_indices
                test_labels = labels[scored_test_idx]
                train_feature_matrix = features[train_idx]
                test_feature_matrix = features[scored_test_idx]
                alignment_metadata = None
                if alignment_config.enabled:
                    train_anchor_values = None if alignment_anchor_info.values is None else alignment_anchor_info.values[train_idx]
                    oracle_target_labels = (
                        test_labels
                        if alignment_config.oracle_target_calibrated and alignment_anchor_info.values is None
                        else None
                    )
                    target_anchor_values = (
                        None
                        if alignment_anchor_info.values is None or not alignment_config.oracle_target_calibrated
                        else alignment_anchor_info.values[scored_test_idx]
                    )
                    target_calibration_features = None if target_calibration_idx.size == 0 else features[target_calibration_idx]
                    target_calibration_labels = (
                        labels[target_calibration_idx]
                        if target_calibration_idx.size and alignment_anchor_info.values is None
                        else None
                    )
                    target_calibration_anchor_values = (
                        alignment_anchor_info.values[target_calibration_idx]
                        if target_calibration_idx.size and alignment_anchor_info.values is not None
                        else None
                    )
                    availability_row = _base._alignment_anchor_availability_row(
                        train_labels=train_labels,
                        train_subject_ids=groups[train_idx],
                        train_anchor_values=train_anchor_values,
                        target_labels=oracle_target_labels,
                        target_anchor_values=target_anchor_values,
                        target_calibration_labels=target_calibration_labels,
                        target_calibration_anchor_values=target_calibration_anchor_values,
                        alignment_config=alignment_config,
                        dataset_name=dataset_name_value,
                        test_subject=_base._test_subject_label(groups, test_idx, fallback=fold),
                        alignment_window_center=center,
                        alignment_window_size=float(window_ms) / 1000.0,
                        decode_window_center=center,
                        decode_window_size=float(window_ms) / 1000.0,
                    )
                    alignment_anchor_availability_rows.append(availability_row)
                    _base._write_alignment_anchor_availability(
                        out_path.parent / "alignment_anchor_availability.csv",
                        alignment_anchor_availability_rows,
                    )
                    alignment_result = _base.align_train_test_features(
                        train_features=train_feature_matrix,
                        train_labels=train_labels,
                        train_subject_ids=groups[train_idx],
                        test_features=test_feature_matrix,
                        target_labels=oracle_target_labels,
                        train_anchor_values=train_anchor_values,
                        target_anchor_values=target_anchor_values,
                        target_calibration_features=target_calibration_features,
                        target_calibration_labels=target_calibration_labels,
                        target_calibration_anchor_values=target_calibration_anchor_values,
                        config=alignment_config,
                    )
                    train_feature_matrix = alignment_result.train_features
                    test_feature_matrix = alignment_result.test_features
                    alignment_metadata = alignment_result.metadata
                    alignment_diagnostic_rows.append(
                        _base._alignment_diagnostic_row(
                            alignment_result,
                            dataset_name=dataset_name_value,
                            test_subject=_base._test_subject_label(groups, test_idx, fallback=fold),
                            alignment_window_center=center,
                            alignment_window_size=float(window_ms) / 1000.0,
                            decode_window_center=center,
                            decode_window_size=float(window_ms) / 1000.0,
                        )
                    )
                for current_emission_mode in emission_modes:
                    tuning_cv = (
                        make_tuning_cross_validator(train_labels, None if groups is None else groups[train_idx], tuning_cv_splits)
                        if tune_hyperparameters
                        else 3
                    )
                    model = make_decoder(
                        decoder_name,
                        max_iter=max_iter,
                        emission_mode=current_emission_mode,
                        feature_preprocessor=feature_preprocessor_name,
                        pca_components=pca_components_value,
                        tune_hyperparameters=tune_hyperparameters,
                        tuning_cv=tuning_cv,
                        tuning_scoring=tuning_scoring,
                        tuning_c_grid=tuning_c_grid_values,
                    )
                    model.fit(train_feature_matrix, train_labels)

                    probabilities = _base._align_probability_columns(
                        predict_emission_probabilities(
                            model,
                            test_feature_matrix,
                            emission_mode=current_emission_mode,
                        ),
                        model=model,
                        classes=classes,
                    )
                    probabilities = _base._apply_class_prior_correction(
                        probabilities,
                        train_labels,
                        classes,
                        class_prior_correction_name,
                    )
                    calibrator = _base.fit_inner_source_probability_calibrator(
                        features=features,
                        train_idx=train_idx,
                        train_labels=train_labels,
                        train_groups=None if groups is None else groups[train_idx],
                        decoder_name=decoder_name,
                        emission_mode=current_emission_mode,
                        max_iter=max_iter,
                        feature_preprocessor=feature_preprocessor_name,
                        pca_components=pca_components_value,
                        tune_hyperparameters=tune_hyperparameters,
                        tuning_cv_splits=tuning_cv_splits,
                        tuning_scoring=tuning_scoring,
                        tuning_c_grid=tuning_c_grid_values,
                        classes=classes,
                        source_calibration=source_calibration_name,
                    )
                    probabilities = _base.apply_source_probability_calibration(probabilities, calibrator)
                    source_metadata = _base.source_calibration_metadata(calibrator)
                    tuning_metadata = _base._tuning_metadata(
                        model,
                        tune_hyperparameters=tune_hyperparameters,
                        tuning_cv_splits=tuning_cv_splits,
                        tuning_scoring=tuning_scoring,
                        tuning_c_grid=tuning_c_grid_values,
                    )
                    current_model_hash = _base._model_hash(
                        decoder_name=decoder_name,
                        emission_mode=current_emission_mode,
                        max_iter=max_iter,
                        feature_preprocessor=feature_preprocessor_name,
                        pca_components=pca_components_value,
                        normalization=normalization_name,
                        baseline_window=baseline_window_value,
                        temporal_mode=temporal_mode,
                        temporal_train_window=None,
                        train_window_centers=[center],
                        tune_hyperparameters=tune_hyperparameters,
                        tuning_cv_splits=tuning_cv_splits,
                        tuning_scoring=tuning_scoring,
                        tuning_c_grid=tuning_c_grid_values,
                        tuning_metadata=tuning_metadata,
                        class_prior_correction=class_prior_correction_name,
                        source_calibration=source_calibration_name,
                        alignment_metadata=alignment_metadata,
                        label_shuffle_control=label_shuffle_control,
                        label_shuffle_seed=label_shuffle_seed,
                    )
                    _base._append_decoded_outputs(
                        rows=rows,
                        calibration_rows=calibration_rows,
                        observation_rows=observation_rows,
                        probabilities=probabilities,
                        test_labels=test_labels,
                        test_idx=scored_test_idx,
                        original_indices=original_indices,
                        session_values=session_values,
                        groups=groups,
                        group_column=group_column,
                        classes=classes,
                        class_names=encoder.classes_,
                        fold=fold,
                        n_train=len(train_idx),
                        decoder_name=decoder_name,
                        emission_mode=current_emission_mode,
                        feature_preprocessor_name=feature_preprocessor_name,
                        pca_components_value=pca_components_value,
                        normalization_name=normalization_name,
                        baseline_window=baseline_window_value,
                        time_window=time_window,
                        epochs=epochs,
                        split_id=split_id,
                        preprocessing_hash=preprocessing_hash,
                        model_hash=current_model_hash,
                        temporal_mode=temporal_mode,
                        temporal_train_window=normalized_temporal_train_window,
                        train_time=center,
                        train_window_start=float(epochs.times[start]),
                        train_window_stop=float(epochs.times[stop - 1]),
                        n_train_windows=1,
                        calibration_out_path=calibration_out_path,
                        calibration_bins=calibration_bins,
                        observation_out_path=observation_out_path,
                        subject=subject,
                        tuning_metadata=tuning_metadata,
                        class_prior_correction=class_prior_correction_name,
                        source_calibration_metadata=source_metadata,
                        alignment_metadata=alignment_metadata,
                        label_shuffle_control=label_shuffle_control,
                        label_shuffle_seed=label_shuffle_seed,
                        outer_test_groups=outer_test_groups_value,
                    )
    elif temporal_train_mode_name == "pooled":
        train_time, train_window_start, train_window_stop = _base._train_window_summary(epochs, selected_train_windows)
        train_window_centers = [window[2] for window in selected_train_windows]
        model_windows = list(dict.fromkeys([*windows, *selected_train_windows]))
        for fold, (train_idx, test_idx) in splits:
            fold_data = _normalize_epoch_data_for_fold(
                raw_data,
                epochs.times,
                normalization_name,
                baseline_window=baseline_window_value,
                train_idx=train_idx,
            )
            feature_cache = {time_window: _base._features_for_window(fold_data, time_window) for time_window in model_windows}
            test_labels = labels[test_idx]
            train_labels = _base._fold_training_labels(
                labels,
                train_idx,
                label_shuffle_control=label_shuffle_control,
                label_shuffle_seed=label_shuffle_seed,
                context=(split_id, fold, "foldlocal_pooled", *train_window_centers),
            )
            fold_labels = labels.copy()
            fold_labels[train_idx] = train_labels
            pooled_train_features, pooled_train_labels, pooled_train_groups = _base._pooled_temporal_training_set(
                feature_cache,
                selected_train_windows,
                train_idx,
                fold_labels,
                groups,
            )
            for current_emission_mode in emission_modes:
                tuning_cv = (
                    make_tuning_cross_validator(pooled_train_labels, pooled_train_groups, tuning_cv_splits)
                    if tune_hyperparameters
                    else 3
                )
                model = make_decoder(
                    decoder_name,
                    max_iter=max_iter,
                    emission_mode=current_emission_mode,
                    feature_preprocessor=feature_preprocessor_name,
                    pca_components=pca_components_value,
                    tune_hyperparameters=tune_hyperparameters,
                    tuning_cv=tuning_cv,
                    tuning_scoring=tuning_scoring,
                    tuning_c_grid=tuning_c_grid_values,
                )
                model.fit(pooled_train_features, pooled_train_labels)
                tuning_metadata = _base._tuning_metadata(
                    model,
                    tune_hyperparameters=tune_hyperparameters,
                    tuning_cv_splits=tuning_cv_splits,
                    tuning_scoring=tuning_scoring,
                    tuning_c_grid=tuning_c_grid_values,
                )
                current_model_hash = _base._model_hash(
                    decoder_name=decoder_name,
                    emission_mode=current_emission_mode,
                    max_iter=max_iter,
                    feature_preprocessor=feature_preprocessor_name,
                    pca_components=pca_components_value,
                    normalization=normalization_name,
                    baseline_window=baseline_window_value,
                    temporal_mode=temporal_mode,
                    temporal_train_window=normalized_temporal_train_window,
                    train_window_centers=train_window_centers,
                    tune_hyperparameters=tune_hyperparameters,
                    tuning_cv_splits=tuning_cv_splits,
                    tuning_scoring=tuning_scoring,
                    tuning_c_grid=tuning_c_grid_values,
                    tuning_metadata=tuning_metadata,
                    class_prior_correction=class_prior_correction_name,
                    label_shuffle_control=label_shuffle_control,
                    label_shuffle_seed=label_shuffle_seed,
                )
                for test_window in windows:
                    probabilities = _base._align_probability_columns(
                        predict_emission_probabilities(
                            model,
                            feature_cache[test_window][test_idx],
                            emission_mode=current_emission_mode,
                        ),
                        model=model,
                        classes=classes,
                    )
                    probabilities = _base._apply_class_prior_correction(
                        probabilities,
                        train_labels,
                        classes,
                        class_prior_correction_name,
                    )
                    if source_calibration_name != "none":
                        raise ValueError("source_calibration currently supports same-time decoding only.")
                    _base._append_decoded_outputs(
                        rows=rows,
                        calibration_rows=calibration_rows,
                        observation_rows=observation_rows,
                        probabilities=probabilities,
                        test_labels=test_labels,
                        test_idx=test_idx,
                        original_indices=original_indices,
                        session_values=session_values,
                        groups=groups,
                        group_column=group_column,
                        classes=classes,
                        class_names=encoder.classes_,
                        fold=fold,
                        n_train=len(pooled_train_labels),
                        decoder_name=decoder_name,
                        emission_mode=current_emission_mode,
                        feature_preprocessor_name=feature_preprocessor_name,
                        pca_components_value=pca_components_value,
                        normalization_name=normalization_name,
                        baseline_window=baseline_window_value,
                        time_window=test_window,
                        epochs=epochs,
                        split_id=split_id,
                        preprocessing_hash=preprocessing_hash,
                        model_hash=current_model_hash,
                        temporal_mode=temporal_mode,
                        temporal_train_window=normalized_temporal_train_window,
                        train_time=train_time,
                        train_window_start=train_window_start,
                        train_window_stop=train_window_stop,
                        n_train_windows=len(selected_train_windows),
                        calibration_out_path=calibration_out_path,
                        calibration_bins=calibration_bins,
                        observation_out_path=observation_out_path,
                        subject=subject,
                        tuning_metadata=tuning_metadata,
                        class_prior_correction=class_prior_correction_name,
                        source_calibration_metadata=_base.source_calibration_metadata(_base.SourceProbabilityCalibrator(mode="none")),
                        label_shuffle_control=label_shuffle_control,
                        label_shuffle_seed=label_shuffle_seed,
                        outer_test_groups=outer_test_groups_value,
                    )
    else:
        train_time, train_window_start, train_window_stop = _base._train_window_summary(epochs, selected_train_windows)
        train_window_centers = [window[2] for window in selected_train_windows]
        model_windows = list(dict.fromkeys([*windows, *selected_train_windows]))
        for fold, (train_idx, test_idx) in splits:
            fold_data = _normalize_epoch_data_for_fold(
                raw_data,
                epochs.times,
                normalization_name,
                baseline_window=baseline_window_value,
                train_idx=train_idx,
            )
            feature_cache = {time_window: _base._features_for_window(fold_data, time_window) for time_window in model_windows}
            test_labels = labels[test_idx]
            train_labels = _base._fold_training_labels(
                labels,
                train_idx,
                label_shuffle_control=label_shuffle_control,
                label_shuffle_seed=label_shuffle_seed,
                context=(split_id, fold, "foldlocal_train_window_ensemble", *train_window_centers),
            )
            for current_emission_mode in emission_modes:
                tuning_cv = (
                    make_tuning_cross_validator(train_labels, None if groups is None else groups[train_idx], tuning_cv_splits)
                    if tune_hyperparameters
                    else 3
                )
                fitted_models = []
                probability_sums = {
                    time_window: np.zeros((len(test_idx), len(classes)), dtype=float)
                    for time_window in windows
                }
                for train_window in selected_train_windows:
                    train_features = feature_cache[train_window]
                    model = make_decoder(
                        decoder_name,
                        max_iter=max_iter,
                        emission_mode=current_emission_mode,
                        feature_preprocessor=feature_preprocessor_name,
                        pca_components=pca_components_value,
                        tune_hyperparameters=tune_hyperparameters,
                        tuning_cv=tuning_cv,
                        tuning_scoring=tuning_scoring,
                        tuning_c_grid=tuning_c_grid_values,
                    )
                    model.fit(train_features[train_idx], train_labels)
                    fitted_models.append(model)
                    for test_window in windows:
                        probability_sums[test_window] += _base._align_probability_columns(
                            predict_emission_probabilities(
                                model,
                                feature_cache[test_window][test_idx],
                                emission_mode=current_emission_mode,
                            ),
                            model=model,
                            classes=classes,
                        )

                tuning_metadata = _base._tuning_metadata(
                    fitted_models,
                    tune_hyperparameters=tune_hyperparameters,
                    tuning_cv_splits=tuning_cv_splits,
                    tuning_scoring=tuning_scoring,
                    tuning_c_grid=tuning_c_grid_values,
                )
                current_model_hash = _base._model_hash(
                    decoder_name=decoder_name,
                    emission_mode=current_emission_mode,
                    max_iter=max_iter,
                    feature_preprocessor=feature_preprocessor_name,
                    pca_components=pca_components_value,
                    normalization=normalization_name,
                    baseline_window=baseline_window_value,
                    temporal_mode=temporal_mode,
                    temporal_train_window=normalized_temporal_train_window,
                    train_window_centers=train_window_centers,
                    tune_hyperparameters=tune_hyperparameters,
                    tuning_cv_splits=tuning_cv_splits,
                    tuning_scoring=tuning_scoring,
                    tuning_c_grid=tuning_c_grid_values,
                    tuning_metadata=tuning_metadata,
                    class_prior_correction=class_prior_correction_name,
                    label_shuffle_control=label_shuffle_control,
                    label_shuffle_seed=label_shuffle_seed,
                )
                for test_window in windows:
                    probabilities = _base._probability_average(probability_sums[test_window], len(selected_train_windows))
                    probabilities = _base._apply_class_prior_correction(
                        probabilities,
                        train_labels,
                        classes,
                        class_prior_correction_name,
                    )
                    if source_calibration_name != "none":
                        raise ValueError("source_calibration currently supports same-time decoding only.")
                    _base._append_decoded_outputs(
                        rows=rows,
                        calibration_rows=calibration_rows,
                        observation_rows=observation_rows,
                        probabilities=probabilities,
                        test_labels=test_labels,
                        test_idx=test_idx,
                        original_indices=original_indices,
                        session_values=session_values,
                        groups=groups,
                        group_column=group_column,
                        classes=classes,
                        class_names=encoder.classes_,
                        fold=fold,
                        n_train=len(train_idx),
                        decoder_name=decoder_name,
                        emission_mode=current_emission_mode,
                        feature_preprocessor_name=feature_preprocessor_name,
                        pca_components_value=pca_components_value,
                        normalization_name=normalization_name,
                        baseline_window=baseline_window_value,
                        time_window=test_window,
                        epochs=epochs,
                        split_id=split_id,
                        preprocessing_hash=preprocessing_hash,
                        model_hash=current_model_hash,
                        temporal_mode=temporal_mode,
                        temporal_train_window=normalized_temporal_train_window,
                        train_time=train_time,
                        train_window_start=train_window_start,
                        train_window_stop=train_window_stop,
                        n_train_windows=len(selected_train_windows),
                        calibration_out_path=calibration_out_path,
                        calibration_bins=calibration_bins,
                        observation_out_path=observation_out_path,
                        subject=subject,
                        tuning_metadata=tuning_metadata,
                        class_prior_correction=class_prior_correction_name,
                        source_calibration_metadata=_base.source_calibration_metadata(_base.SourceProbabilityCalibrator(mode="none")),
                        label_shuffle_control=label_shuffle_control,
                        label_shuffle_seed=label_shuffle_seed,
                        outer_test_groups=outer_test_groups_value,
                    )

    results = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)
    if alignment_config.enabled:
        _base._write_alignment_anchor_availability(
            out_path.parent / "alignment_anchor_availability.csv",
            alignment_anchor_availability_rows,
        )
        _base._write_alignment_diagnostics(out_path.parent / "alignment_diagnostics.csv", alignment_diagnostic_rows)
    if calibration_out_path is not None:
        calibration_out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(calibration_rows).to_csv(calibration_out_path, index=False)
    if observation_out_path is not None:
        ProbabilityObservationTable(pd.DataFrame(observation_rows)).standardized(
            defaults={
                "backend": "sklearn",
                "split_id": split_id,
                "seed": 13,
                "calibration_fold": "",
                "preprocessing_hash": preprocessing_hash,
                "model_hash": default_model_hash,
            }
        ).to_csv(observation_out_path)
    return results


def main() -> None:
    """Run the existing MNE time-decode CLI with fold-local normalization."""

    _base._run_cli(fold_local=True)


if __name__ == "__main__":
    main()
