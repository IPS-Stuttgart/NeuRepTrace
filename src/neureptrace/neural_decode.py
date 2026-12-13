"""Compare optional Braindecode epoch classifiers on identical held-out trials."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from neureptrace.dataset_config import apply_overrides, load_config, load_epoch_dataset_from_config
from neureptrace.decode_from_config import _finite_float, _section
from neureptrace.decoding import BrainDecoder, time_windows
from neureptrace.decoding.brain_models import BRAIN_MODELS, DEFAULT_BRAIN_MODELS, _model_kwargs
from neureptrace.io.dataset import EpochDataset
from neureptrace.loso_time_decode import _filter_mask, _infer_group_column
from neureptrace.metrics import brier_score_multiclass, expected_calibration_error, negative_log_likelihood
from neureptrace.mne_time_decode import _normalize_integer, _normalize_positive_float
from neureptrace.observations import ProbabilityObservationTable, stable_hash

MODEL_CHOICES = (*BRAIN_MODELS, "basenet-se")


def _splits(labels, subjects, *, protocol, folds, runs, seed):
    if protocol == "loso":
        if runs is not None:
            raise ValueError("run_column applies only to within-subject decoding.")
        yield from LeaveOneGroupOut().split(labels, groups=subjects)
    elif protocol == "within":
        for subject in pd.unique(subjects):
            idx = np.flatnonzero(subjects == subject)
            if runs is not None:
                splits = LeaveOneGroupOut().split(idx, groups=runs[idx])
            else:
                if np.unique(labels[idx], return_counts=True)[1].min() < folds:
                    raise ValueError(f"Subject {subject!r} needs at least {folds} trials per class for stratified CV.")
                splits = StratifiedKFold(folds, shuffle=True, random_state=seed).split(idx, labels[idx])
            for train, test in splits:
                yield idx[train], idx[test]
    else:
        raise ValueError("protocol must be 'loso' or 'within'.")


def _windows(times, tmin, tmax, window_ms, step_ms):
    if len(times) < 4:
        raise ValueError("Each epoch must contain at least four samples.")
    lower = _finite_float(tmin, name="tmin") if tmin is not None else times[0]
    upper = _finite_float(tmax, name="tmax") if tmax is not None else times[-1]
    # FieldTrip time vectors can represent 350 ms as 0.3500000000000003 s.
    # Include both endpoints without rounding a genuinely different sample.
    tolerance = min(1e-9, (times[1] - times[0]) * 1e-4)
    start = times.searchsorted(lower - tolerance)
    stop = times.searchsorted(upper + tolerance, side="right")
    if stop - start < 4:
        raise ValueError("The selected interval must contain at least four samples.")
    if window_ms is None:
        if step_ms is not None:
            raise ValueError("step_ms requires window_ms.")
        return [(start, stop, float(times[start:stop].mean()))]
    width = _normalize_positive_float(window_ms, name="window_ms")
    step = width if step_ms is None else _normalize_positive_float(step_ms, name="step_ms")
    windows = time_windows(times[start:stop], width, step)
    if not windows or windows[0][1] < 4:
        raise ValueError("Each neural window must fit the selected interval and contain at least four samples.")
    return [(start + a, start + b, center) for a, b, center in windows]


def evaluate_neural_decoders(
    dataset: EpochDataset,
    *,
    label_column: str,
    group_column: str | None = None,
    models: Sequence[str] = DEFAULT_BRAIN_MODELS,
    protocol: str = "loso",
    folds: int = 5,
    run_column: str | None = None,
    trial_filter: dict | None = None,
    tmin: float | None = None,
    tmax: float | None = None,
    window_ms: float | None = None,
    step_ms: float | None = None,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 13,
    device: str = "cpu",
) -> tuple[pd.DataFrame, ProbabilityObservationTable]:
    """Return per-fold metrics and canonical out-of-fold probabilities.

    Each model sees complete channel-by-time arrays. Folds are formed on
    trials before windowing, with a new estimator per model, fold and window.
    """
    if isinstance(models, str):
        models = (models,)
    if not models or len(set(models)) != len(models) or not set(models).issubset(MODEL_CHOICES):
        raise ValueError(f"Supply distinct models from {MODEL_CHOICES}.")
    folds = _normalize_integer(folds, name="folds", minimum=2)
    seed = _normalize_integer(seed, name="seed", minimum=0)
    sfreq = dataset.infer_sampling_frequency()
    windows = _windows(dataset.times, tmin, tmax, window_ms, step_ms)
    # All windows have equal length. Check the full comparison before training
    # any fold so an unsupported model cannot waste the earlier fits.
    n_times = int(windows[0][1] - windows[0][0])
    specs = {name: ("basenet", "se") if name == "basenet-se" else (name, None) for name in models}
    model_kwargs = {name: _model_kwargs(backbone, n_times=n_times, sfreq=sfreq, attention_mode=attention) for name, (backbone, attention) in specs.items()}
    metadata = dataset.metadata
    group_column = _infer_group_column(metadata, group_column)
    mask = _filter_mask(metadata, trial_filter, name="trial_filter")
    indices = np.flatnonzero(mask)
    selected = metadata.iloc[indices]
    for column in (label_column, group_column, run_column):
        if column is not None and (column not in selected or selected[column].isna().any()):
            raise ValueError(f"Require complete metadata for column {column!r}.")
    if not len(indices) or not label_column:
        raise ValueError("Supply a label_column and select at least one trial.")
    subjects = selected[group_column].to_numpy()
    runs = selected[run_column].to_numpy() if run_column else None
    encoder = LabelEncoder()
    labels = encoder.fit_transform(selected[label_column])
    classes = encoder.classes_
    splits = list(_splits(labels, subjects, protocol=protocol, folds=folds, runs=runs, seed=seed))
    if len(classes) < 2 or any(len(np.unique(labels[train])) != len(classes) for train, _ in splits):
        raise ValueError("Every training fold must contain all classes and at least two classes.")

    summary, tables = [], []
    split_id = f"{protocol}:{group_column}" + (f":{run_column}" if run_column else "")
    settings = dict(sfreq=sfreq, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, device=device, seed=seed)
    for start, stop, center in windows:
        data = dataset.data[:, :, start:stop]
        preprocessing_hash = stable_hash([dataset.name, dataset.channel_names, sfreq, start, stop, center, trial_filter, "train_channel_zscore"])
        for fold, (train, test) in enumerate(splits):
            subject = subjects[test[0]]
            for name, (backbone, attention) in specs.items():
                model = BrainDecoder(backbone, attention_mode=attention, **settings)
                model.fit(data[indices[train]], labels[train])
                probabilities = model.predict_proba(data[indices[test]])
                predicted = probabilities.argmax(axis=1)
                truth = labels[test]
                common = dict(
                    fold=fold,
                    subject=str(subject),
                    split_id=split_id,
                    decoder=name,
                    backend="braindecode",
                    emission_mode="uncalibrated",
                    seed=seed,
                    time=center,
                    window_start=float(dataset.times[start]),
                    window_stop=float(dataset.times[stop - 1]),
                    preprocessing_hash=preprocessing_hash,
                    model_hash=stable_hash([name, settings, preprocessing_hash, indices[train].tolist(), label_column]),
                )
                summary.append(
                    {
                        **common,
                        **settings,
                        "protocol": protocol,
                        "n_times": n_times,
                        "n_chans": data.shape[1],
                        "model_kwargs": json.dumps(model_kwargs[name], sort_keys=True),
                        "n_train": len(train),
                        "n_test": len(test),
                        "n_classes": len(classes),
                        "accuracy": accuracy_score(truth, predicted),
                        "balanced_accuracy": balanced_accuracy_score(truth, predicted),
                        "log_loss": negative_log_likelihood(probabilities, truth),
                        "brier": brier_score_multiclass(probabilities, truth),
                        "ece": expected_calibration_error(probabilities, truth),
                    }
                )
                tables.append(
                    ProbabilityObservationTable.from_decoded_fold(
                        **common,
                        probabilities=probabilities,
                        test_labels=truth,
                        predictions=predicted,
                        class_names=classes,
                        test_indices=test,
                        original_indices=indices,
                        group_values=subjects,
                        session_values=runs if runs is not None else selected.get("session"),
                    )
                )
    return pd.DataFrame(summary), ProbabilityObservationTable.concat(tables)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Braindecode baselines on M/EEG epochs and export held-out probabilities.")
    parser.add_argument("config", type=Path, help="NeuRepTrace MNE or FieldTrip dataset config.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Override a dotted dataset config key.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODEL_CHOICES, default=DEFAULT_BRAIN_MODELS, help="Defaults to eegnet, shallownet and basenet.")
    parser.add_argument("--protocol", choices=("loso", "within"), default="loso")
    parser.add_argument("--label-column", help="Defaults to decoding.label_column.")
    parser.add_argument("--group-column", help="Subject identifier column.")
    parser.add_argument("--run-column", help="Within subjects, hold out whole runs instead of stratifying individual trials.")
    parser.add_argument("--folds", type=int, default=5, help="Stratified folds per subject for the within protocol.")
    parser.add_argument("--tmin", type=float, help="Earliest sample time in seconds.")
    parser.add_argument("--tmax", type=float, help="Latest sample time in seconds.")
    parser.add_argument("--window-ms", type=float, help="Train separate models per window. Defaults to the whole selected interval.")
    parser.add_argument("--step-ms", type=float, help="Window stride in milliseconds. Defaults to the window length.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args(argv)
    config = apply_overrides(load_config(args.config), args.overrides)
    decoding = _section(config, "decoding")
    args.label_column = args.label_column or decoding.get("label_column")
    args.group_column = args.group_column or decoding.get("group_column")
    if not args.label_column:
        parser.error("Supply --label-column or configure decoding.label_column.")
    dataset = load_epoch_dataset_from_config(config, base_dir=args.config.parent, check_files=True)
    options = {k: v for k, v in vars(args).items() if k not in {"config", "overrides", "output_dir"}}
    summary, observations = evaluate_neural_decoders(dataset, trial_filter=decoding.get("trial_filter"), **options)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    observations.to_csv(args.output_dir / "observations.csv")
    print(f"Wrote {len(summary)} summary rows and {len(observations.frame)} observations to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
