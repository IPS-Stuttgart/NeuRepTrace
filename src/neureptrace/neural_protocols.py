"""Trial splits and fit-only calibration for the neural epoch runner."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

from neureptrace.bushmeg_protocol_splits import build_protocol_splits
from neureptrace.decoding.source_temperature import fit_source_temperature_scaling
from neureptrace.decoding.target_temperature_scaling import fit_target_temperature_scaling

PROTOCOLS = ("loso", "within", "p1", "p2", "p2-full", "p3", "p3-target", "p4")
CALIBRATIONS = ("none", "temperature", "target-temperature")


@dataclass(frozen=True)
class NeuralSplit:
    """Indices into the filtered dataset. Only train enters estimator.fit."""

    train: np.ndarray
    test: np.ndarray
    adapt: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    calibrate: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))


def _within(labels, subjects, runs, folds, seed):
    for subject in pd.unique(subjects):
        idx = np.flatnonzero(subjects == subject)
        if runs is not None:
            splits = LeaveOneGroupOut().split(idx, groups=runs[idx])
        else:
            if np.unique(labels[idx], return_counts=True)[1].min() < folds:
                raise ValueError(f"Subject {subject!r} needs at least {folds} trials per class for stratified CV.")
            splits = StratifiedKFold(folds, shuffle=True, random_state=seed).split(idx, labels[idx])
        for train, test in splits:
            yield NeuralSplit(idx[train], idx[test])


def _paired(labels, subjects, runs, trial_ids, protocol, shots, seed, calibration):
    count = len(np.unique(labels))
    for subject in pd.unique(subjects):
        idx = np.flatnonzero(subjects == subject)
        if len(np.unique(labels[idx])) != count:
            raise ValueError(f"Paired protocols require every class in subject {subject!r}.")
        source = np.flatnonzero(subjects != subject)
        # Use the same held-out rows across all arms, budgets, and training seeds.
        manifest = build_protocol_splits(
            subject,
            trial_ids[idx],
            labels[idx],
            groups=None if runs is None else runs[idx],
            budgets=[shots or 1],
            seeds=[seed],
        )
        test = idx[manifest["evaluation_indices"]]
        cell = manifest["cells"][0]
        pool = idx[manifest["non_test_indices"]]
        if protocol == "p1":
            yield NeuralSplit(source, test)
        elif protocol == "p4":
            yield NeuralSplit(pool, test)
        elif protocol == "p2-full":
            yield NeuralSplit(source, test, adapt=pool)
        elif protocol == "p2":
            if cell["unlabeled_indices"] is None:
                raise ValueError(f"Insufficient unlabeled non-test rows for subject {subject!r}.")
            yield NeuralSplit(source, test, adapt=idx[cell["unlabeled_indices"]])
        else:
            if cell["calibration_indices"] is None:
                raise ValueError(f"Insufficient labeled trials per class for subject {subject!r}.")
            target = idx[cell["calibration_indices"]]
            if calibration == "target-temperature":
                yield NeuralSplit(source, test, calibrate=target)
            else:
                yield NeuralSplit(target if protocol == "p3-target" else np.r_[source, target], test)


def _holdout(split, labels, subjects, runs, seed):
    """Reserve a whole training subject or run when group structure is known."""
    train = split.train
    target = subjects[split.test[0]]
    source = train[subjects[train] != target]
    if len(source):
        groups = subjects[source]
        if len(pd.unique(groups)) < 2:
            raise ValueError("Source temperature calibration needs at least two training subjects.")
        pool = source
    else:
        groups = runs[train] if runs is not None else None
        pool = train
    if groups is not None:
        # Partition a complete group, never fall back to splitting correlated trials.
        for group in np.random.default_rng(seed).permutation(pd.unique(groups)):
            cal = pool[groups == group]
            fit = train[~np.isin(train, cal)]
            if len(np.unique(labels[fit])) == len(np.unique(labels)) and len(np.unique(labels[cal])) == len(np.unique(labels)):
                return NeuralSplit(fit, split.test, split.adapt, cal)
        raise ValueError("Temperature calibration needs a complete held-out training group and all classes in the remaining fit.")
    n = min(5, int(np.unique(labels[train], return_counts=True)[1].min()))
    if n < 2:
        raise ValueError("Temperature calibration requires at least two training trials per class.")
    fit, cal = next(StratifiedKFold(n, shuffle=True, random_state=seed).split(train, labels[train]))
    return NeuralSplit(train[fit], split.test, split.adapt, train[cal])


def neural_splits(labels, subjects, *, protocol, folds, runs, seed, trial_ids, shots, calibration):
    """Plan every fit, adaptation and scoring partition before training any network."""
    if protocol not in PROTOCOLS or calibration not in CALIBRATIONS:
        raise ValueError(f"Choose a protocol in {PROTOCOLS} and calibration in {CALIBRATIONS}.")
    if (protocol in ("p2", "p3", "p3-target")) != (shots is not None):
        raise ValueError("Supply shots only for p2, p3 or p3-target. These protocols require a positive per-class budget.")
    if calibration == "target-temperature" and protocol != "p3":
        raise ValueError("target-temperature requires p3, with a disjoint labeled target budget.")
    if protocol == "loso":
        if runs is not None:
            raise ValueError("run_column applies only to within or paired protocols.")
        plans = (NeuralSplit(train, test) for train, test in LeaveOneGroupOut().split(labels, groups=subjects))
    elif protocol == "within":
        plans = _within(labels, subjects, runs, folds, seed)
    else:
        if protocol not in ("p3-target", "p4") and len(pd.unique(subjects)) < 2:
            raise ValueError("Transfer requires at least two subjects.")
        plans = _paired(labels, subjects, runs, trial_ids, protocol, shots, seed, calibration)
    count = len(np.unique(labels))
    for split in plans:
        if count < 2 or len(np.unique(labels[split.train])) != count:
            raise ValueError("Every training fold must contain all classes and at least two classes.")
        if calibration == "temperature":
            split = _holdout(split, labels, subjects, runs, seed)
        yield split


def adapt_channels(train, unlabeled, test):
    """P2 maps target channel moments to the fit domain, without pooling test rows."""
    axes = (0, 2)
    target_std = unlabeled.std(axis=axes, keepdims=True)
    if np.any(target_std == 0):
        raise ValueError("Unlabeled adaptation has a zero-variance channel.")
    normalized = (test - unlabeled.mean(axis=axes, keepdims=True)) / target_std
    return normalized * train.std(axis=axes, keepdims=True) + train.mean(axis=axes, keepdims=True)


def emissions(model, train, test, data, indices, split, labels, calibration):
    """Yield raw predictions and, if requested, their matched calibrated version."""
    if len(split.adapt):
        test = adapt_channels(train, data[indices[split.adapt]], test)
    raw = model.predict_proba(test)
    yield "uncalibrated", raw, 1.0
    if len(split.calibrate):
        validation = model.predict_proba(data[indices[split.calibrate]])
        y = labels[split.calibrate]
        columns = np.arange(raw.shape[1])
        if calibration == "target-temperature":
            result = fit_target_temperature_scaling(calibration_probabilities=validation, calibration_labels=y, probabilities=raw, classes=columns)
        else:
            result = fit_source_temperature_scaling(source_probabilities=validation, source_labels=y, test_probabilities=raw, classes=columns)
        yield "calibrated", result.probabilities, result.temperature
