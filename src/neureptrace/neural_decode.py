"""Compare logistic and optional Braindecode classifiers on identical held-out trials."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder

from neureptrace.dataset_config import apply_overrides, expand_path, load_config, load_epoch_dataset_from_config
from neureptrace.decode_from_config import _finite_float, _section
from neureptrace.decoding import BrainDecoder, make_decoder, time_windows
from neureptrace.decoding.brain_backbones import BACKBONES, validate_backbone
from neureptrace.decoding.brain_probe import FROZEN_MODES, PROBE_MODES, BrainProbe
from neureptrace.decoding.brain_models import BRAIN_MODELS, DEFAULT_BRAIN_MODELS, _model_kwargs
from neureptrace.io.dataset import EpochDataset
from neureptrace.loso_time_decode import _filter_mask, _infer_group_column
from neureptrace.metrics import brier_score_multiclass, expected_calibration_error, negative_log_likelihood
from neureptrace.mne_time_decode import _normalize_integer, _normalize_positive_float
from neureptrace.neural_protocols import CALIBRATIONS, PROTOCOLS, emissions, neural_splits
from neureptrace.observations import ProbabilityObservationTable, stable_hash
from neureptrace.signal_pipeline import preprocess_epochs

MODEL_CHOICES = (*BRAIN_MODELS, "basenet-se", "logistic")


def _flatten_epochs(epochs):
    return epochs.reshape(len(epochs), -1)


def _check_modality(dataset, params):
    """Cross-check declarations against known recording types and processing."""
    modality = params.get("modality")
    processing = dataset.provenance.get("preprocessing", {})
    if processing.get("modality") and processing["modality"] != modality:
        raise ValueError("Preprocessing and backbone modality must agree.")
    if "moving_standardize" in processing and params.get("units") in ("V", "uV"):
        raise ValueError("Moving standardization removes physical units.")
    expected = {"eeg": {"eeg"}, "meg": {"mag", "grad"}, "source_meg": {"misc"}}
    for source in dataset.provenance.get("sources", [dataset.provenance]):
        if modality in expected and set(source.get("channel_types", ())) - expected[modality]:
            raise ValueError(f"Input channel types disagree with backbone modality {modality!r}.")


def _model_options(dataset, models, backbones, sfreq, n_times, mode, cache_dir, augmentation):
    """Validate all window and sensor requirements before training the first fold."""
    if not isinstance(backbones, Mapping) or set(backbones) - set(BACKBONES):
        raise ValueError(f"backbones must map model names from {BACKBONES} to settings.")
    if mode not in PROBE_MODES:
        raise ValueError(f"Choose a foundation mode in {PROBE_MODES}.")
    if not set(models).intersection(BACKBONES) and (cache_dir is not None or mode != "linear"):
        raise ValueError("mode and cache_dir apply only to foundation models.")
    if mode not in FROZEN_MODES and cache_dir is not None:
        raise ValueError("Only frozen probes can use cache_dir.")
    options, overrides = {}, {}
    for name in models:
        if name == "logistic":
            if augmentation:
                raise ValueError("The logistic baseline does not support neural augmentation.")
            params = make_decoder(name)[-1].get_params()
            overrides[name] = {key: params[key] for key in ("class_weight", "C", "solver", "max_iter")}
        elif name in BACKBONES:
            if mode in FROZEN_MODES and augmentation:
                raise ValueError("Frozen probes cannot augment training signals. Select finetune or random.")
            if not isinstance(backbones.get(name), Mapping):
                raise ValueError(f"Configure neural.backbones.{name} with modality, units and model-specific metadata.")
            params = dict(backbones[name])
            _check_modality(dataset, params)
            if name in ("brainomni", "megxl") and "chs_info" not in params and dataset.sensor_geometry is not None:
                params["chs_info"] = dataset.sensor_geometry
            validate_backbone(name, sfreq=sfreq, channel_names=dataset.channel_names, n_times=n_times, config=params, pretrained=mode != "random")
            options[name] = dict(name=name, channel_names=dataset.channel_names, backbone=params, mode=mode, cache_dir=cache_dir)
        else:
            model, attention = ("basenet", "se") if name == "basenet-se" else (name, None)
            options[name] = dict(name=model, attention_mode=attention)
            overrides[name] = _model_kwargs(model, n_times=n_times, sfreq=sfreq, attention_mode=attention)
    return options, overrides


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
    preprocessing: Mapping | None = None,
    augmentation: Mapping | None = None,
    backbones: Mapping | None = None,
    mode: str = "linear",
    cache_dir: str | Path | None = None,
    shots: int | None = None,
    trial_id_column: str | None = None,
    calibration: str = "none",
) -> tuple[pd.DataFrame, ProbabilityObservationTable]:
    """Return per-fold metrics and canonical out-of-fold probabilities.

    Each model sees complete channel-by-time arrays. Folds are formed on
    trials before windowing, with a new estimator per model, fold and window.
    """
    if isinstance(models, str):
        models = (models,)
    if not isinstance(models, Sequence) or any(not isinstance(name, str) for name in models):
        raise ValueError("models must be a sequence of decoder names.")
    choices = (*MODEL_CHOICES, *BACKBONES)
    if not models or len(set(models)) != len(models) or not set(models).issubset(choices):
        raise ValueError(f"Supply distinct models from {choices}.")
    if shots is not None:
        shots = _normalize_integer(shots, name="shots", minimum=1)
    dataset = preprocess_epochs(dataset, preprocessing)
    folds = _normalize_integer(folds, name="folds", minimum=2)
    seed = _normalize_integer(seed, name="seed", minimum=0)
    sfreq = dataset.infer_sampling_frequency()
    windows = _windows(dataset.times, tmin, tmax, window_ms, step_ms)
    # All windows have equal length. Check the full comparison before training
    # any fold so an unsupported model cannot waste the earlier fits.
    n_times = int(windows[0][1] - windows[0][0])
    options, overrides = _model_options(dataset, models, {} if backbones is None else backbones, sfreq, n_times, mode, cache_dir, augmentation)
    metadata = dataset.metadata
    group_column = _infer_group_column(metadata, group_column)
    mask = _filter_mask(metadata, trial_filter, name="trial_filter")
    indices = np.flatnonzero(mask)
    selected = metadata.iloc[indices]
    for column in (label_column, group_column, run_column, trial_id_column):
        if column is not None and (column not in selected or selected[column].isna().any()):
            raise ValueError(f"Require complete metadata for column {column!r}.")
    if not len(indices) or not label_column:
        raise ValueError("Supply a label_column and select at least one trial.")
    subjects = selected[group_column].to_numpy()
    runs = selected[run_column].to_numpy() if run_column else None
    encoder = LabelEncoder()
    labels = encoder.fit_transform(selected[label_column])
    classes = encoder.classes_
    trial_ids = selected[trial_id_column].to_numpy() if trial_id_column else indices
    splits = list(neural_splits(labels, subjects, protocol=protocol, folds=folds, runs=runs, seed=seed, trial_ids=trial_ids, shots=shots, calibration=calibration))
    summary, tables = [], []
    split_id = f"{protocol}:{group_column}" + (f":{run_column}" if run_column else "")
    if shots:
        split_id += f":k{shots}"
    settings = dict(sfreq=sfreq, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, device=device, seed=seed)
    for start, stop, center in windows:
        data = dataset.data[:, :, start:stop]
        for fold, split in enumerate(splits):
            train, test = split.train, split.test
            subject = subjects[test[0]]
            train_data = data[indices[train]]
            labeled = np.r_[train, split.calibrate]
            access = dict(
                n_source_labeled=int(np.sum(subjects[labeled] != subject)),
                n_target_labeled=int(np.sum(subjects[labeled] == subject)),
                n_target_unlabeled=len(split.adapt),
                n_calibration=len(split.calibrate),
                calibration=calibration,
                evaluation_hash=stable_hash([subject, sorted(trial_ids[test].tolist(), key=str)]),
                fit_indices_hash=stable_hash(indices[train].tolist()),
                adaptation_indices_hash=stable_hash(indices[split.adapt].tolist()),
                shots=shots,
            )
            partitions = [indices[rows].tolist() for rows in (train, split.adapt, split.calibrate)]
            for name in models:
                foundation = name in BACKBONES
                if name == "logistic":
                    model = make_pipeline(FunctionTransformer(_flatten_epochs), make_decoder(name, random_state=seed))
                    normalization = "train_feature_zscore"
                    fit_settings = dict(sfreq=sfreq, seed=seed, device="cpu")
                else:
                    estimator = BrainProbe if foundation else BrainDecoder
                    model = estimator(**options[name], augmentation=augmentation, **settings)
                    normalization = "backbone" if foundation else "train_channel_zscore"
                    fit_settings = settings
                model.fit(train_data, labels[train])
                details = model.provenance_ if foundation else overrides[name]
                transform = "target_channel_moments" if len(split.adapt) else "inductive"
                preprocessing_hash = stable_hash(
                    [
                        dataset.name,
                        dataset.channel_names,
                        sfreq,
                        start,
                        stop,
                        center,
                        trial_filter,
                        preprocessing,
                        transform,
                        partitions[1],
                        normalization,
                    ]
                )
                fit_hash = stable_hash([name, fit_settings, details, augmentation, preprocessing_hash, partitions, label_column, labels[train].tolist()])
                for emission, probabilities, temperature in emissions(model, train_data, data[indices[test]], data, indices, split, labels, calibration):
                    predicted = probabilities.argmax(axis=1)
                    truth = labels[test]
                    common = dict(
                        fold=fold,
                        subject=str(subject),
                        split_id=split_id,
                        decoder=name,
                        backend="sklearn" if name == "logistic" else "braindecode",
                        emission_mode=emission,
                        seed=seed,
                        time=center,
                        window_start=float(dataset.times[start]),
                        window_stop=float(dataset.times[stop - 1]),
                        calibration_fold=stable_hash(partitions[2]) if emission == "calibrated" else None,
                        preprocessing_hash=preprocessing_hash,
                        model_hash=stable_hash([fit_hash, emission, temperature]),
                    )
                    summary.append(
                        {
                            **common,
                            **fit_settings,
                            **access,
                            "protocol": protocol,
                            "mode": mode if foundation else "supervised",
                            "temperature": temperature,
                            "n_times": n_times,
                            "n_chans": data.shape[1],
                            "model_kwargs": json.dumps(details, sort_keys=True, allow_nan=False),
                            "preprocessing": json.dumps(preprocessing, sort_keys=True),
                            "augmentation": json.dumps(augmentation, sort_keys=True),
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
                    table = ProbabilityObservationTable.from_decoded_fold(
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
                    table.frame["mode"] = mode if foundation else "supervised"
                    table.frame["temperature"] = temperature
                    tables.append(table)
                del model
    return pd.DataFrame(summary), ProbabilityObservationTable.concat(tables)


def _neural_options(config, args):
    neural = _section(config, "neural")
    allowed = {
        "preprocessing",
        "augmentation",
        "backbones",
        "mode",
        "cache_dir",
        "calibration",
        "protocol",
        "shots",
        "trial_id_column",
        "models",
        "epochs",
        "batch_size",
        "learning_rate",
        "seed",
        "device",
        "tmin",
        "tmax",
        "window_ms",
        "step_ms",
        "run_column",
        "folds",
    }
    if extras := neural.keys() - allowed:
        raise ValueError(f"Unknown neural options: {sorted(extras)}.")
    base = args.config.parent
    if neural.get("cache_dir") is not None:
        neural["cache_dir"] = expand_path(neural["cache_dir"], base_dir=base)
    for name, options in _section(neural, "backbones").items():
        if not isinstance(options, dict):
            raise ValueError(f"neural.backbones.{name} must be a mapping.")
        if "geometry_file" in options:
            if "chs_info" in options:
                raise ValueError("Choose geometry_file or chs_info.")
            path = expand_path(options.pop("geometry_file"), base_dir=base)
            options["chs_info"] = json.loads(path.read_text(encoding="utf-8"))
        checkpoint = options.get("checkpoint")
        if isinstance(checkpoint, str) and checkpoint.startswith((".", "/", "$", "~")):
            options["checkpoint"] = str(expand_path(checkpoint, base_dir=base))
    cli = {k: v for k, v in vars(args).items() if k not in {"config", "overrides", "output_dir"} and v is not None}
    return {**neural, **cli}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train logistic or Braindecode baselines on M/EEG epochs and export held-out probabilities.")
    parser.add_argument("config", type=Path, help="NeuRepTrace MNE or FieldTrip dataset config.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Override a dotted dataset config key.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=(*MODEL_CHOICES, *BACKBONES), help="Defaults to eegnet, shallownet and basenet.")
    parser.add_argument("--protocol", choices=PROTOCOLS, help="LOSO, within-subject CV or paired target splits (p1–p4).")
    parser.add_argument("--shots", type=int, help="Labeled trials per class for p3/p3-target or equivalent unlabeled budget for p2.")
    parser.add_argument("--trial-id-column", help="Stable trial identifiers within each subject for paired protocols.")
    parser.add_argument("--calibration", choices=CALIBRATIONS, help="Emit a second set of predictions using disjoint calibration trials.")
    parser.add_argument("--mode", choices=PROBE_MODES, help="Foundation training mode. Defaults to a frozen linear probe.")
    parser.add_argument("--cache-dir", type=Path, help="Optional frozen embedding cache.")
    parser.add_argument("--label-column", help="Defaults to decoding.label_column.")
    parser.add_argument("--group-column", help="Subject identifier column.")
    parser.add_argument("--run-column", help="Hold out a whole run for within-subject CV or paired evaluation.")
    parser.add_argument("--folds", type=int, help="Stratified folds per subject for the within protocol.")
    parser.add_argument("--tmin", type=float, help="Earliest sample time in seconds.")
    parser.add_argument("--tmax", type=float, help="Latest sample time in seconds.")
    parser.add_argument("--window-ms", type=float, help="Train separate models per window. Defaults to the whole selected interval.")
    parser.add_argument("--step-ms", type=float, help="Window stride in milliseconds. Defaults to the window length.")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    config = apply_overrides(load_config(args.config), args.overrides)
    decoding = _section(config, "decoding")
    args.label_column = args.label_column or decoding.get("label_column")
    args.group_column = args.group_column or decoding.get("group_column")
    if not args.label_column:
        parser.error("Supply --label-column or configure decoding.label_column.")
    # The CSV loader needs the effective column names before type inference.
    config["decoding"] = {**decoding, "label_column": args.label_column, "group_column": args.group_column}
    neural = _section(config, "neural")
    for key in ("run_column", "trial_id_column"):
        if getattr(args, key) is not None:
            neural[key] = getattr(args, key)
    config["neural"] = neural
    dataset = load_epoch_dataset_from_config(config, base_dir=args.config.parent, check_files=True)
    options = _neural_options(config, args)
    summary, observations = evaluate_neural_decoders(dataset, trial_filter=decoding.get("trial_filter"), **options)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    observations.to_csv(args.output_dir / "observations.csv")
    print(f"Wrote {len(summary)} summary rows and {len(observations.frame)} observations to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
