"""Matched, resumable neural/classical BUSH-MEG benchmarks on frozen segments.

Run with ``python -m neureptrace.bushmeg_neural_benchmark --help``. All
recordings, caches, split manifests and trial predictions stay on the data host.
No dataset download, network service, or generic neural-CLI split is used.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from neureptrace.bushmeg_paired_protocols import _training_rms, _write_json
from neureptrace.bushmeg_protocol_controls import _fit_decoder
from neureptrace.bushmeg_protocol_features import fit_whitener
from neureptrace.bushmeg_protocol_splits import _digest, build_protocol_splits, write_protocol_manifest
from neureptrace.decoding.brain_models import BRAIN_MODELS, _model_kwargs
from neureptrace.metrics import brier_score_multiclass, expected_calibration_error, negative_log_likelihood, validate_probability_inputs

PROTOCOLS = ("source_only", "target_k", "target_full", "pooled_k")
CLASSICAL = ("raw_logistic", "dct_logistic", "dct_lda", "bandpower_logistic", "bandpower_lda")
KEYS = ("track", "protocol", "k", "participant", "segment", "calibration_seed", "model_seed", "model")
METRICS = ("accuracy", "balanced_accuracy", "log_loss", "brier", "ece")


def _integers(values, name, minimum=0):
    if not isinstance(values, list) or not values or any(type(v) is not int or v < minimum for v in values) or len(set(values)) != len(values):
        raise ValueError(f"{name} must be a nonempty list of unique integers >= {minimum}")
    return values


def validate_config(config):
    """Reject misspelled settings and scientifically invalid model/track pairs."""
    allowed = {
        "version", "data_kind", "track", "participants", "targets", "models", "protocols", "budgets", "calibration_seeds", "model_seeds", "segments", "training"
    }
    if set(config) != allowed or config["version"] != 1:
        raise ValueError(f"Config requires exactly {sorted(allowed)} and version=1")
    if config["data_kind"] not in ("real", "synthetic") or config["track"] not in ("evoked", "spectral"):
        raise ValueError("Choose data_kind real/synthetic and track evoked/spectral")
    for key in ("participants", "targets", "budgets", "calibration_seeds", "model_seeds"):
        _integers(config[key], key, 0 if "seeds" in key else 1)
    if not set(config["targets"]).issubset(config["participants"]):
        raise ValueError("targets must be a subset of participants")
    for key, choices in (("protocols", PROTOCOLS), ("models", (*CLASSICAL, *BRAIN_MODELS))):
        values = config[key]
        if not isinstance(values, list) or not values or any(not isinstance(v, str) or v not in choices for v in values) or len(set(values)) != len(values):
            raise ValueError(f"Choose unique {key} from {choices}")
    if config["segments"] not in ("original", "all"):
        raise ValueError("segments must be original or all")
    if any(p in config["protocols"] for p in ("source_only", "pooled_k")) and len(config["participants"]) < 2:
        raise ValueError("Source protocols require at least two participants")
    invalid = {"fbcnet", "bandpower_logistic", "bandpower_lda"} if config["track"] == "evoked" else {"dct_logistic", "dct_lda"}
    if invalid.intersection(config["models"]):
        raise ValueError(f"{config['track']} track cannot include {sorted(invalid.intersection(config['models']))}")
    training = config["training"]
    if not isinstance(training, dict) or set(training) != {"epochs", "batch_size", "learning_rate", "device", "deterministic", "threads"}:
        raise ValueError("training requires epochs, batch_size, learning_rate, device, deterministic, threads")
    for key, minimum in (("epochs", 1), ("batch_size", 2), ("threads", 1)):
        _integers([training[key]], key, minimum)
    if type(training["learning_rate"]) not in (int, float) or not np.isfinite(training["learning_rate"]) or training["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if type(training["deterministic"]) is not bool or not isinstance(training["device"], str) or not training["device"]:
        raise ValueError("Provide a boolean deterministic setting and device string")
    return config


def _environment(training, need_neural):
    versions = {}
    for package in ("neureptrace", "numpy", "scipy", "pandas", "scikit-learn", "mne", "torch", "torchaudio", "braindecode", "skorch", "einops", "h5py"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    result = {"python": platform.python_version(), "platform": platform.platform(), "packages": versions}
    if need_neural:
        # Must precede CUDA initialization. Fail rather than silently changing the
        # requested device or silently skipping all optional-backend tests.
        if training["deterministic"]:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from braindecode import EEGClassifier  # noqa: F401

        if torch.device(training["device"]).type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; choose --device cpu explicitly for a CPU run")
        torch.set_num_threads(training["threads"])
        torch.use_deterministic_algorithms(training["deterministic"])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = training["deterministic"]
        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        result.update(
            torch_cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            device=training["device"],
            device_name=torch.cuda.get_device_name(training["device"]) if torch.device(training["device"]).type == "cuda" else platform.processor(),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            tf32=False,
            torch_threads=torch.get_num_threads(),
        )
    return result


def _code_receipt():
    root = Path(__file__).parent
    paths = sorted(root.glob("bushmeg_neural*.py")) + [
        root / name for name in ("bushmeg_protocol_features.py", "bushmeg_protocol_splits.py", "bushmeg_protocol_controls.py", "bushmeg_source_loso.py", "mne_time_decode.py")
    ] + [root / "decoding" / name for name in ("brain_models.py", "brain_decoder.py")]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"commit": commit, "modules_sha256": hashes}


def freeze_split(subject, config, held_out_group=None):
    """Call the original paper splitter with original labels and integer IDs."""
    if subject.groups is None or subject.sampleinfo is None:
        raise ValueError("Established sample-clock segments and sampleinfo are required; no trial-level fallback is allowed")
    return build_protocol_splits(
        int(subject.participant), subject.trial_ids, subject.labels,
        groups=subject.groups, sample_intervals=subject.sampleinfo, sample_clock_ids=subject.groups,
        budgets=config["budgets"], seeds=config["calibration_seeds"], evaluation_seed=20261210, held_out_group=held_out_group,
    )


def validate_reference(subjects, config, reference, expected_inputs=None):
    """Check real cohort structure and original evaluation identities before fits."""
    first = next(iter(subjects.values()))
    for pid, subject in subjects.items():
        if not np.array_equal(subject.channels, first.channels) or not np.array_equal(subject.times, first.times) or subject.temporal_sha256 != first.temporal_sha256:
            raise ValueError(f"Participant {pid}: sensor order, actual time grid or baseline information differs")
        if not np.array_equal(np.unique(subject.labels), np.unique(first.labels)):
            raise ValueError(f"Participant {pid}: class semantics/code coverage differ")
        if expected_inputs is not None and expected_inputs.get(str(pid)) != subject.sha256:
            raise ValueError(f"Participant {pid}: MAT hash disagrees with supplied private inventory")
    if config["data_kind"] == "synthetic":
        return {"historical_inputs_verified": False, "reason": "synthetic execution only"}
    cohort = reference["cohort"]["participant_ids"]
    if sorted(config["participants"]) != sorted(cohort):
        raise ValueError("Real design must declare the published 23-person cohort; --targets can restrict pilot evaluations")
    for pid, subject in subjects.items():
        classes, counts = np.unique(subject.labels, return_counts=True)
        segments, sizes = np.unique(subject.groups, return_counts=True)
        if len(classes) != 16 or len(subject.labels) != 720 or len(subject.channels) != 273 or not np.all(counts == 45):
            raise ValueError(f"Participant {pid}: expected 720 main trials, 16 codes x45, and 273 channels")
        if not np.array_equal(segments, np.arange(5)) or not np.all(sizes == 144):
            raise ValueError(f"Participant {pid}: expected five 144-trial sample-clock segments")
        if any(not np.all(np.unique(subject.labels[subject.groups == g], return_counts=True)[1] == 9) for g in segments):
            raise ValueError(f"Participant {pid}: expected nine trials per code in every segment")
        manifest = freeze_split(subject, config)
        expected = reference["split"]["participants"][str(pid)]
        if manifest["evaluation_sha256"] != expected["evaluation_sha256"] or manifest["held_out_group"] != expected["held_out_group"]:
            raise ValueError(f"Participant {pid}: evaluation identity differs from the published original segment")
    # Per-file verification needs the private inventory. The public aggregate is
    # useful only when all 23 inputs are present, never as proof for a pilot pair.
    if sorted(subjects) == sorted(cohort):
        aggregate = hashlib.sha256("\n".join(sorted(s.sha256 for s in subjects.values())).encode("ascii")).hexdigest()
        if aggregate != reference["split"]["input_sha256_set"]:
            raise ValueError("Full-cohort input SHA256 set differs from the published paper receipt")
        return {"historical_inputs_verified": True, "reason": "published full-cohort input SHA256 set reproduced", "input_sha256_set": aggregate}
    return {"historical_inputs_verified": expected_inputs is not None, "reason": "private per-file inventory checked" if expected_inputs is not None else "recorded MAT hashes; private per-file inventory not supplied"}


def _access(subjects, target, manifest, protocol, cell):
    training = {}
    if protocol in ("source_only", "pooled_k"):
        training.update({p: np.arange(len(s.labels), dtype=int) for p, s in subjects.items() if p != target})
    if protocol == "target_full":
        training[target] = np.asarray(manifest["non_test_indices"], dtype=int)
    if protocol in ("target_k", "pooled_k"):
        if cell["calibration_indices"] is None:
            return None
        training[target] = np.asarray(cell["calibration_indices"], dtype=int)
    evaluation = np.asarray(manifest["evaluation_indices"], dtype=int)
    if target in training and np.intersect1d(training[target], evaluation).size:
        raise ValueError("Training includes evaluation rows")
    return training


def plan_cells(subjects, config, output_dir, reference_manifest_dir=None):
    """Plan immutable splits and every fit without mutating an existing run."""
    records, jobs = [], {}
    for target in config["targets"]:
        subject = subjects[target]
        original = freeze_split(subject, config)
        if reference_manifest_dir is not None:
            saved = json.loads((reference_manifest_dir / f"part-{target}.json").read_text())
            # Recreate with that manifest's complete budget/seed registry, then
            # require byte-content identity. A pilot can use a strict subset.
            original_config = dict(config, budgets=sorted({x["k"] for x in saved["cells"]}), calibration_seeds=sorted({x["seed"] for x in saved["cells"]}))
            if freeze_split(subject, original_config) != saved:
                raise ValueError(f"Participant {target}: private frozen manifest does not reproduce")
            if not set(config["budgets"]).issubset(original_config["budgets"]) or not set(config["calibration_seeds"]).issubset(original_config["calibration_seeds"]):
                raise ValueError("Requested budgets or draws are absent from the private frozen manifest")
        groups = [original["held_out_group"]] if config["segments"] == "original" else sorted(map(int, np.unique(subject.groups)))
        for segment in groups:
            manifest = original if segment == original["held_out_group"] else freeze_split(subject, config, segment)
            for protocol in config["protocols"]:
                cells = manifest["cells"] if protocol in ("target_k", "pooled_k") else [{"seed": -1, "k": 0}]
                for cell in cells:
                    training = _access(subjects, target, manifest, protocol, cell)
                    trial_access = None if training is None else {str(p): subjects[p].trial_ids[rows].tolist() for p, rows in training.items()}
                    inputs = {} if training is None else {str(p): subjects[p].sha256 for p in sorted(set(training) | {target})}
                    access_hash = _digest([trial_access, inputs, "labeled_only_no_adaptation"])
                    for model_seed in config["model_seeds"]:
                        for model in config["models"]:
                            row = dict(
                                data_kind=config["data_kind"], track=config["track"], protocol=protocol, k=cell["k"], participant=target, segment=int(segment),
                                split_role="original" if segment == original["held_out_group"] else "rotation",
                                calibration_seed=cell["seed"], model_seed=model_seed, model=model,
                                status="not_run" if training is not None else "infeasible", error="not attempted" if training is not None else "calibration budget unavailable",
                                evaluation_sha256=manifest["evaluation_sha256"], manifest_sha256=manifest["manifest_sha256"],
                                access_sha256=access_hash, temporal_sha256=subject.temporal_sha256,
                                n_test=len(manifest["evaluation_indices"]), n_train=0 if training is None else sum(len(r) for r in training.values()),
                                n_target_labeled=0 if training is None or target not in training else len(training[target]),
                                n_source_labeled=0 if training is None else sum(len(r) for p, r in training.items() if p != target), n_target_unlabeled=0,
                                n_sources=0 if training is None else len(set(training) - {target}),
                                n_chans=len(subject.channels), n_times=len(subject.times), sfreq=float(subject.sfreq),
                                window_start=float(subject.times[0]), window_stop=float(subject.times[-1]), n_classes=len(np.unique(subject.labels)),
                            )
                            key = _digest({k: row[k] for k in KEYS})
                            row["cell_id"] = key
                            records.append(row)
                            jobs[key] = (target, training, np.asarray(manifest["evaluation_indices"], dtype=int))
    return records, jobs


def _training_arrays(subjects, target, rows_by_subject, evaluation):
    """Fit the common baseline whitener only on permitted labeled training rows."""
    from neureptrace.bushmeg_neural_data import whiten_epochs

    baselines = np.concatenate([subjects[p].baseline[rows] for p, rows in rows_by_subject.items()])
    whitener = fit_whitener(baselines)
    n = sum(len(rows) for rows in rows_by_subject.values())
    first = subjects[target]
    train = np.empty((n, len(first.channels), len(first.times)), dtype=np.float32)
    labels = []
    offset = 0
    # Bound temporary matrix-multiplication allocations when all 22 sources
    # are used. The model still owns one complete training array on the host.
    for p, rows in rows_by_subject.items():
        for start in range(0, len(rows), 64):
            chunk = rows[start:start + 64]
            train[offset:offset + len(chunk)] = whiten_epochs(subjects[p].data[chunk], whitener)
            offset += len(chunk)
        labels.extend(subjects[p].labels[rows].tolist())
    test = whiten_epochs(first.data[evaluation], whitener)
    return train, np.asarray(labels), test, {"rule": "training_baseline_mean_shrinkage_whitening", "sha256": _digest([whitener.mean.tolist(), whitener.matrix.tolist()])}


def _oas_probabilities(train, labels, test):
    """Equal-prior pooled OAS LDA, using the smaller covariance/Gram system.

    Keep the inverse-covariance scale for probabilities; the older diagnostic
    target baseline drops a common positive scale because it only needs argmax.
    """
    x = np.asarray(train, dtype=np.float64)
    center = x.mean(axis=0)
    x = x - center
    classes, group = np.unique(labels, return_inverse=True)
    means = np.stack([x[group == i].mean(axis=0) for i in range(len(classes))])
    residuals = x - means[group]
    n, p = residuals.shape
    trace = float(np.sum(residuals * residuals))
    if trace <= 0 or n <= len(classes):
        raise ValueError("Pooled OAS LDA requires nonzero within-class residual variance; one-shot is infeasible")
    matrix = residuals @ residuals.T if n < p else residuals.T @ residuals
    t = float(np.sum(matrix * matrix)) / trace**2
    denominator = (n + 1) * (t - 1 / p)
    shrinkage = 1.0 if denominator <= t + 1 else (t + 1) / denominator
    mu = trace / (n * p)
    if shrinkage >= 1:
        directions = means.T / mu
    elif n < p:
        ridge = (shrinkage / (1 - shrinkage)) * (trace / p)
        matrix.flat[::n + 1] += ridge
        directions = (means.T - residuals.T @ solve(matrix, residuals @ means.T, assume_a="pos")) / (shrinkage * mu)
    else:
        matrix *= (1 - shrinkage) / n
        matrix.flat[::p + 1] += shrinkage * mu
        directions = solve(matrix, means.T, assume_a="pos")
    logits = (test - center) @ directions - 0.5 * np.einsum("cp,pc->c", means, directions)
    return classes, softmax(logits, axis=1), {"shrinkage": float(shrinkage), "pooled_oas": True, "equal_priors": True}


def fit_predict(model_name, train, labels, test, times, sfreq, training, seed):
    """Fit a fresh estimator; test labels are intentionally not an argument."""
    from mne.decoding import Scaler
    from neureptrace.bushmeg_neural_data import bandpower_features, dct_features

    started = time.perf_counter()
    history = None
    if model_name in BRAIN_MODELS:
        import torch
        from neureptrace.decoding import BrainDecoder

        random.seed(seed)
        np.random.seed(seed)
        cuda = torch.device(training["device"]).type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(training["device"])
        decoder = BrainDecoder(
            model_name, sfreq=sfreq, epochs=training["epochs"], batch_size=training["batch_size"],
            learning_rate=training["learning_rate"], seed=seed, device=training["device"], augmentation=None,
        ).fit(train, labels)
        if cuda:
            torch.cuda.synchronize(training["device"])
        fit_seconds = time.perf_counter() - started
        prediction_started = time.perf_counter()
        probabilities = decoder.predict_proba(test)
        if cuda:
            torch.cuda.synchronize(training["device"])
        predict_seconds = time.perf_counter() - prediction_started
        classes = decoder.classes_
        peak = torch.cuda.max_memory_allocated(training["device"]) / 2**20 if cuda else 0.0
        details = dict(_model_kwargs(model_name, n_times=train.shape[-1], sfreq=sfreq), normalization="train_channel_zscore", weight_decay=1e-4)
        history = [{"epoch": int(h["epoch"]), "train_loss": float(h["train_loss"])} for h in decoder.classifier_.history]
        if not history or not all(np.isfinite(h["train_loss"]) for h in history):
            raise ValueError("Nonfinite neural training loss")
        del decoder
        if cuda:
            torch.cuda.empty_cache()
    else:
        if model_name == "raw_logistic":
            # Exactly the same channel normalization as BrainDecoder; no
            # per-time-feature StandardScaler is silently added.
            scaler = Scaler(scalings="mean")
            x = scaler.fit_transform(train).reshape(len(train), -1)
            z = scaler.transform(test).reshape(len(test), -1)
            details = {"normalization": "train_channel_zscore"}
        elif model_name.startswith("dct_"):
            x, z = dct_features(train, times), dct_features(test, times)
            rms = _training_rms(x)
            x, z = x / rms, z / rms
            details = {"normalization": "train_scalar_rms", "rms": rms, "centers": [0.088, 0.136, 0.184, 0.232, 0.280], "width": 0.1, "dct_terms": 4}
        else:
            from sklearn.preprocessing import StandardScaler

            scaler = StandardScaler()
            x = scaler.fit_transform(bandpower_features(train, sfreq))
            z = scaler.transform(bandpower_features(test, sfreq))
            details = {"normalization": "train_bandpower_feature_zscore", "bands_hz": [[lo, lo + 4] for lo in range(4, 40, 4)], "feature": "welch_log_bandpower"}
        if model_name.endswith("_lda"):
            classes, probabilities, extra = _oas_probabilities(x, labels, z)
            details.update(extra)
            fit_seconds, predict_seconds = time.perf_counter() - started, 0.0
            details["timing_note"] = "LDA solve and evaluation scored together in fit_seconds"
        else:
            # Keep the matched feature values, but let L-BFGS optimize in double
            # precision. Float32 convergence can depend on rounding at the
            # historical 1e-9 tolerance. Do not relax the convergence gate.
            x, z = np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64)
            decoder = _fit_decoder(x, labels, np.unique(labels))
            fit_seconds = time.perf_counter() - started
            prediction_started = time.perf_counter()
            probabilities = decoder.predict_proba(z)
            predict_seconds = time.perf_counter() - prediction_started
            classes = decoder.classes_
            details.update(C=1.0, total_weight=128.0, solver="lbfgs", tol=1e-9, max_iter=2000, optimization_dtype="float64", iterations=int(max(decoder.n_iter_)))
        peak = 0.0
    probabilities = validate_probability_inputs(probabilities)[0]
    return np.asarray(classes), probabilities, dict(fit_seconds=fit_seconds, predict_seconds=predict_seconds, peak_cuda_mib=peak, model_kwargs=json.dumps(details, sort_keys=True), history=history)


def score_predictions(classes, probabilities, labels):
    classes = np.asarray(classes)
    if not np.array_equal(classes, np.unique(labels)):
        raise ValueError("Evaluation must contain exactly the fitted class set")
    ids = np.searchsorted(classes, labels)
    predicted = classes[probabilities.argmax(axis=1)]
    return {
        "accuracy": float(accuracy_score(labels, predicted)), "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "log_loss": negative_log_likelihood(probabilities, ids), "brier": brier_score_multiclass(probabilities, ids),
        "ece": expected_calibration_error(probabilities, ids, n_bins=10),
    }


def _write_metrics(path, records):
    frame = pd.DataFrame(records)
    # Header exists even for a preparation-only run, with explicit empty scores.
    for column in (*METRICS, "fit_seconds", "predict_seconds", "peak_cuda_mib"):
        if column not in frame:
            frame[column] = np.nan
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def run(config, *, data_dir, cache_dir, output_dir, reference_path, expected_inputs=None, reference_manifest_dir=None, prepare_only=False, max_seconds=None, retry_errors=False, save_predictions=True):
    """Prepare, validate, fit and checkpoint. Return counts, never invented scores."""
    from neureptrace.bushmeg_neural_data import prepare_subject
    from threadpoolctl import threadpool_limits

    config = validate_config(config)
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")
    output_dir, cache_dir, data_dir = Path(output_dir), Path(cache_dir), Path(data_dir)
    fixture_marker = data_dir / "SYNTHETIC_DATA.json"
    if fixture_marker.exists() != (config["data_kind"] == "synthetic"):
        raise ValueError("Synthetic configs require SYNTHETIC_DATA.json; real configs must not use a marked artificial fixture")
    output_dir.mkdir(parents=True, exist_ok=True)
    reference = json.loads(Path(reference_path).read_text())
    source_protocol = bool(set(config["protocols"]) & {"source_only", "pooled_k"})
    required = config["participants"] if source_protocol else config["targets"]
    missing = [f"Part{pid}Data.mat" for pid in required if not (data_dir / f"Part{pid}Data.mat").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing private main-task inputs ({len(missing)}): {', '.join(missing)}. No real-data scores were produced.")
    subjects = {}
    for pid in required:
        print(f"Preparing participant {pid}, {config['track']} track", flush=True)
        subjects[pid] = prepare_subject(data_dir, cache_dir, pid, config["track"])
    verification = validate_reference(subjects, config, reference, expected_inputs)
    # Validate all model shapes before an expensive first training fit.
    first = next(iter(subjects.values()))
    for name in config["models"]:
        if name in BRAIN_MODELS:
            _model_kwargs(name, n_times=len(first.times), sfreq=first.sfreq)
    records, jobs = plan_cells(subjects, config, output_dir, reference_manifest_dir)
    environment = _environment(config["training"], bool(set(config["models"]) & set(BRAIN_MODELS)) and not prepare_only)
    conditions = {k: v for k, v in config.items() if k not in ("targets", "models")}
    code = _code_receipt()
    compatibility = {"config": conditions, "module_sha256": code["modules_sha256"], "python": environment["python"],
                     "packages": {name: None if version is None else version.split("+")[0] for name, version in environment["packages"].items()}}
    receipt = {
        "schema_version": 1, "data_kind": config["data_kind"], "config": config, "condition_sha256": _digest(compatibility),
        "code": code, "environment": environment, "input_sha256": {str(p): s.sha256 for p, s in subjects.items()},
        "reference_sha256": _digest(reference), "verification": verification,
        "actual_inputs": {str(p): {"n_trials": len(s.labels), "n_chans": len(s.channels), "n_times": len(s.times), "sfreq": float(s.sfreq),
                                      "time_start": float(s.times[0]), "time_stop": float(s.times[-1]), "temporal_sha256": s.temporal_sha256} for p, s in subjects.items()},
        "planned_cells": [{k: row[k] for k in (*KEYS, "split_role")} for row in records], "expected_cell_count": len(records),
        "predictions_saved": save_predictions,
        "prepared_only": bool(prepare_only),
    }
    receipt["run_sha256"] = _digest(receipt)
    receipt_path = output_dir / "run_manifest.json"
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text())
        if previous != receipt:
            # A preparation receipt can be promoted to actual execution on a
            # GPU host. Its configuration, code, inputs and planned rows must
            # remain identical, and no fit checkpoint may exist yet.
            allowed = {"environment", "prepared_only", "run_sha256"}
            promotable = previous.get("prepared_only") and not prepare_only and not any((output_dir / "cells").glob("*.json"))
            if not promotable or {k: v for k, v in previous.items() if k not in allowed} != {k: v for k, v in receipt.items() if k not in allowed}:
                raise ValueError("Existing run manifest differs: use a new output directory; stale checkpoints cannot be reused")
    _write_json(receipt_path, receipt)
    for target, segment in sorted({(r["participant"], r["segment"]) for r in records}):
        manifest = freeze_split(subjects[target], config, segment)
        write_protocol_manifest(output_dir / "private_manifests" / f"part-{target}-segment-{segment}.json", manifest)
    for row in records:
        checkpoint = output_dir / "cells" / f"{row['cell_id']}.json"
        if checkpoint.exists():
            old = json.loads(checkpoint.read_text())
            if old["run_sha256"] != receipt["run_sha256"] or any(old["record"].get(k) != row[k] for k in (*KEYS, "access_sha256", "evaluation_sha256", "temporal_sha256")):
                raise ValueError(f"Stale or corrupt checkpoint: {checkpoint.name}")
            if old["record"]["status"] == "ok" or not retry_errors:
                row.update(old["record"])
    _write_metrics(output_dir / "cell_metrics.csv", records)
    if prepare_only:
        return {"status": "prepared_only", "planned": len(records), "completed": sum(r["status"] == "ok" for r in records)}
    start = time.monotonic()
    current_access, arrays = None, None
    with threadpool_limits(limits=config["training"]["threads"]):
        for index, row in enumerate(records):
            if row["status"] != "not_run":
                continue
            if max_seconds is not None and time.monotonic() - start >= max_seconds:
                break
            print(f"[{index + 1}/{len(records)}] part={row['participant']} segment={row['segment']} {row['protocol']} k={row['k']} {row['model']} seed={row['model_seed']}", flush=True)
            target, training_rows, evaluation = jobs[row["cell_id"]]
            try:
                if current_access != (row["access_sha256"], row["evaluation_sha256"]):
                    arrays = None
                    gc.collect()
                    arrays = _training_arrays(subjects, target, training_rows, evaluation)
                    current_access = (row["access_sha256"], row["evaluation_sha256"])
                x, y, z, whitening = arrays
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    classes, probabilities, details = fit_predict(row["model"], x, y, z, subjects[target].times, subjects[target].sfreq, config["training"], row["model_seed"])
                # Held-out labels enter only after every fit and prediction.
                scores = score_predictions(classes, probabilities, subjects[target].labels[evaluation])
                if save_predictions:
                    destination = output_dir / "private_predictions"
                    destination.mkdir(exist_ok=True)
                    prediction_path = destination / f"{row['cell_id']}.npz"
                    temporary = prediction_path.with_suffix(".tmp")
                    with temporary.open("wb") as handle:
                        np.savez_compressed(handle, trial_ids=subjects[target].trial_ids[evaluation], classes=classes, probabilities=probabilities,
                                            labels=subjects[target].labels[evaluation], run_sha256=receipt["run_sha256"], access_sha256=row["access_sha256"])
                    os.replace(temporary, prediction_path)
                history = details.pop("history")
                row.update(scores, **details, status="ok", error="", whitening_sha256=whitening["sha256"])
                checkpoint = {"run_sha256": receipt["run_sha256"], "record": row, "training_history": history}
            except Exception as exc:  # Failures are part of the planned result table.
                row.update(status="error", error=f"{type(exc).__name__}: {exc}"[:2000])
                checkpoint = {"run_sha256": receipt["run_sha256"], "record": row}
                print(f"Fit failed: {row['error']}", flush=True)
                if row["model"] in BRAIN_MODELS:
                    import torch

                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            _write_json(output_dir / "cells" / f"{row['cell_id']}.json", checkpoint)
            _write_metrics(output_dir / "cell_metrics.csv", records)
    counts = {status: sum(r["status"] == status for r in records) for status in ("ok", "error", "infeasible", "not_run")}
    neural_ok = sum(r["status"] == "ok" and r["model"] in BRAIN_MODELS for r in records)
    _write_json(output_dir / "execution_status.json", {"data_kind": config["data_kind"], "counts": counts, "elapsed_seconds": time.monotonic() - start,
                                                   "real_fits_completed": counts["ok"] if config["data_kind"] == "real" else 0,
                                                   "real_neural_fits_completed": neural_ok if config["data_kind"] == "real" else 0})
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("configs/bush_meg/neural_reference.json"))
    parser.add_argument("--expected-inputs", type=Path, help="Private JSON mapping participant ID to original MAT SHA256")
    parser.add_argument("--reference-manifest-dir", type=Path, help="Private original paper manifests, part-{participant}.json")
    parser.add_argument("--targets", type=int, nargs="+")
    parser.add_argument("--models", choices=(*CLASSICAL, *BRAIN_MODELS), nargs="+")
    parser.add_argument("--protocols", choices=PROTOCOLS, nargs="+")
    parser.add_argument("--budgets", type=int, nargs="+")
    parser.add_argument("--calibration-seeds", type=int, nargs="+")
    parser.add_argument("--model-seeds", type=int, nargs="+")
    parser.add_argument("--segments", choices=("original", "all"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device")
    parser.add_argument("--max-seconds", type=float, help="Stop before starting another fit after this budget; the current fit finishes")
    parser.add_argument("--prepare-only", action="store_true", help="Validate inputs, freeze all planned cells, and fit nothing")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--no-predictions", action="store_true")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    for key in ("targets", "models", "protocols", "budgets", "calibration_seeds", "model_seeds", "segments"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    for key in ("epochs", "batch_size", "device"):
        if getattr(args, key) is not None:
            config["training"][key] = getattr(args, key)
    expected = None if args.expected_inputs is None else json.loads(args.expected_inputs.read_text())
    counts = run(config, data_dir=args.data_dir, cache_dir=args.cache_dir, output_dir=args.output_dir, reference_path=args.reference,
                 expected_inputs=expected, reference_manifest_dir=args.reference_manifest_dir, prepare_only=args.prepare_only,
                 max_seconds=args.max_seconds, retry_errors=args.retry_errors, save_predictions=not args.no_predictions)
    print(json.dumps(counts, sort_keys=True), flush=True)
    if counts.get("error") or counts.get("infeasible") or counts.get("not_run"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
