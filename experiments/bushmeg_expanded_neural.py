"""ATCNet budget replication with training-only epoch selection and atomic bundles.

The caller supplies a private checkpoint directory inside a namespace that
fingerprints the data, software and experiment code. This module additionally
checks the seed, ordered rows and labels before reusing a complete trajectory.
Only scalar scores are cached. Predictions and fitted weights remain in memory.
"""

from __future__ import annotations

import hashlib
import json
from numbers import Integral, Real
from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder

import bushmeg_neural_23 as frozen
from neureptrace.decoding import build_brain_model

CHECKPOINTS = (20, 40, 80)


def _seed_and_frequency(seed, sfreq):
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer between 0 and 2**32 - 1")
    if isinstance(sfreq, bool) or not isinstance(sfreq, Real) or not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("Sampling frequency must be positive and finite")
    return int(seed), float(sfreq)


def _checkpoints(values):
    values = tuple(values)
    if not values or any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in values):
        raise ValueError("Checkpoints must be positive integer epochs")
    if tuple(sorted(set(values))) != values:
        raise ValueError("Checkpoints must be distinct and increasing")
    return tuple(map(int, values))


def _train_atc(train, labels, evaluation, sfreq, seed, *, checkpoints=CHECKPOINTS, device="cuda"):
    """Run one fresh trajectory with the original ATCNet optimizer settings.

    The private helper accepts shorter checkpoints for a small CPU equivalence
    test. ``neural_control`` always uses the fixed 20/40/80 epoch design.
    """
    from braindecode import EEGClassifier
    from skorch.callbacks import Callback
    import torch

    seed, sfreq = _seed_and_frequency(seed, sfreq)
    checkpoints = _checkpoints(checkpoints)
    if train.ndim != 3 or evaluation.ndim != 3 or train.shape[1:] != evaluation.shape[1:] or not all(train.shape) or not len(evaluation):
        raise ValueError("Training and evaluation signals must share nonempty channel/time dimensions")
    if not np.isfinite(train).all() or not np.isfinite(evaluation).all():
        raise ValueError("Normalized neural inputs must be finite")
    encoder = LabelEncoder()
    targets = encoder.fit_transform(labels).astype(np.int64)
    if targets.shape != (len(train),) or len(encoder.classes_) < 2:
        raise ValueError("Training labels must match the neural inputs and include multiple classes")
    results = {}

    class Collect(Callback):
        def on_epoch_end(self, net, **kwargs):
            epoch = net.history[-1, "epoch"]
            if epoch in checkpoints:
                probabilities = net.predict_proba(evaluation)
                loss = float(net.history[-1, "train_loss"])
                if probabilities.shape != (len(evaluation), len(encoder.classes_)) or not np.isfinite(probabilities).all() or np.any(probabilities < 0):
                    raise ValueError("Invalid neural checkpoint probabilities")
                np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-5)
                if not np.isfinite(loss) or loss < 0:
                    raise ValueError("Invalid neural checkpoint training loss")
                results[epoch] = (encoder.classes_.copy(), probabilities.copy(), loss)

    # Match the original helper's RNG isolation for the workflow's cuda/cpu
    # devices. Initialization is repeated for both inner and outer trajectories.
    with torch.random.fork_rng(devices=None if torch.device(device).type == "cuda" else []):
        torch.manual_seed(seed)
        model = build_brain_model("atcnet", n_chans=train.shape[1], n_times=train.shape[2], n_classes=len(encoder.classes_), sfreq=sfreq)
        classifier = EEGClassifier(
            model, optimizer=torch.optim.AdamW, optimizer__weight_decay=1e-4, lr=1e-3,
            max_epochs=max(checkpoints), batch_size=64, iterator_train__drop_last=False,
            train_split=None, device=device, verbose=0, callbacks=[Collect()],
        )
        classifier.fit(train, targets)
    if set(results) != set(checkpoints):
        raise ValueError("Incomplete neural trajectory")
    return results


def _rows(values, n, size, name):
    rows = np.asarray(values)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or len(rows) != size or len(np.unique(rows)) != size or rows.min() < 0 or rows.max() >= n:
        raise ValueError(f"{name} must contain {size} distinct valid trial indices")
    return rows.astype(np.int64, copy=False)


def _balanced_labels(labels, classes, count):
    observed, counts = np.unique(labels, return_counts=True)
    if not np.array_equal(observed, classes) or not np.all(counts == count):
        raise ValueError("Expected the fixed balanced 16-code partition")


def _inputs(signals, labels, fit_rows, inner_train_rows, inner_validation_rows, test_rows):
    if signals.ndim != 3 or not all(signals.shape):
        raise ValueError("Signals must have nonempty trial, channel and time dimensions")
    labels = np.asarray(labels)
    if labels.shape != (len(signals),) or labels.dtype.kind not in "iu":
        raise ValueError("Expected an integer label for every trial")
    fit = _rows(fit_rows, len(signals), 576, "fit_rows")
    inner = _rows(inner_train_rows, len(signals), 432, "inner_train_rows")
    validation = _rows(inner_validation_rows, len(signals), 144, "inner_validation_rows")
    test = _rows(test_rows, len(signals), 144, "test_rows")
    if np.intersect1d(fit, test).size or np.intersect1d(inner, validation).size or not np.array_equal(np.sort(np.r_[inner, validation]), np.sort(fit)):
        raise ValueError("Inner partitions must exactly cover training rows and be disjoint from evaluation")
    classes = np.unique(labels[fit])
    if len(classes) != 16:
        raise ValueError("Expected 16 training classes")
    _balanced_labels(labels[fit], classes, 36)
    _balanced_labels(labels[inner], classes, 27)
    _balanced_labels(labels[validation], classes, 9)
    # Test labels are inspected only after the inner selection has completed.
    return labels, fit, inner, validation, test, classes


def _digest(values):
    values = np.ascontiguousarray(values)
    digest = hashlib.sha256(values.dtype.str.encode())
    digest.update(str(values.shape).encode())
    digest.update(values.view(np.uint8))
    return digest.hexdigest()


def _identity(signals, labels, train, evaluation, seed, sfreq, device):
    return {
        "seed": seed,
        "sfreq": sfreq,
        "device": str(device),
        "signal_shape": list(signals.shape),
        "checkpoints": list(CHECKPOINTS),
        "training_rows": _digest(train),
        "evaluation_rows": _digest(evaluation),
        "training_labels": _digest(labels[train]),
        "evaluation_labels": _digest(labels[evaluation]),
    }


def _validated_scores(scores):
    if not isinstance(scores, dict) or set(scores) != {str(epoch) for epoch in CHECKPOINTS}:
        raise ValueError("Incomplete neural trajectory bundle")
    result = {}
    for epoch in CHECKPOINTS:
        row = scores[str(epoch)]
        if not isinstance(row, dict) or set(row) != {"hits", "log_loss", "train_loss"}:
            raise ValueError("Invalid neural score record")
        hits = row["hits"]
        if isinstance(hits, bool) or not isinstance(hits, Integral) or not 0 <= hits <= 144:
            raise ValueError("Invalid neural hit count")
        for field in ("log_loss", "train_loss"):
            if isinstance(row[field], bool) or not isinstance(row[field], Real) or not np.isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"Invalid neural {field}")
        result[epoch] = dict(hits=int(hits), log_loss=float(row["log_loss"]), train_loss=float(row["train_loss"]))
    return result


def _load_bundle(path, identity):
    if not path.is_file():
        return None
    bundle = json.loads(path.read_text())
    if not isinstance(bundle, dict) or bundle.get("schema_version") != 1 or bundle.get("identity") != identity:
        raise ValueError("Cached neural bundle identity does not match the requested experiment")
    return _validated_scores(bundle.get("scores"))


def _fit_bundle(signals, labels, train, evaluation, classes, sfreq, seed, device):
    normalized, held_out = frozen.scaled_fold(signals, train, evaluation)
    predictions = _train_atc(normalized, labels[train], held_out, sfreq, seed, checkpoints=CHECKPOINTS, device=device)
    if set(predictions) != set(CHECKPOINTS):
        raise ValueError("Incomplete neural trajectory")
    scores = {}
    for epoch, (observed, probabilities, loss) in predictions.items():
        np.testing.assert_array_equal(observed, classes)
        scores[str(epoch)] = {**frozen.score(labels[evaluation], classes, probabilities), "train_loss": loss}
    return _validated_scores(scores)


def _complete_bundle(path, identity, signals, labels, train, evaluation, classes, sfreq, seed, device):
    scores = _load_bundle(path, identity)
    if scores is None:
        scores = _fit_bundle(signals, labels, train, evaluation, classes, sfreq, seed, device)
        # A terminated trajectory never writes a partial bundle. The existing
        # writer uses a private temporary file and atomic os.replace.
        frozen._write_json(path, {"schema_version": 1, "identity": identity, "scores": {str(epoch): row for epoch, row in scores.items()}})
    return scores


def neural_control(signals, labels, fit_rows, inner_train_rows, inner_validation_rows, test_rows, sfreq, seed, *, checkpoint_dir, device="cuda"):
    """Return fixed checkpoints and an epoch selected solely on inner log loss.

    P4 uses 432 inner training trials, 144 validation trials, a fresh fit on all
    576 training trials, and 144 held-out trials. A complete inner trajectory
    and complete outer trajectory are separately cached as scalar JSON bundles.
    The caller must fingerprint the signal contents and code in checkpoint_dir.
    """
    seed, sfreq = _seed_and_frequency(seed, sfreq)
    labels, fit, inner, validation, test, classes = _inputs(signals, labels, fit_rows, inner_train_rows, inner_validation_rows, test_rows)
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    inner_identity = _identity(signals, labels, inner, validation, seed, sfreq, device)
    inner_scores = _complete_bundle(checkpoint_dir / "inner.json", inner_identity, signals, labels, inner, validation, classes, sfreq, seed, device)
    selected_epoch = min(CHECKPOINTS, key=lambda epoch: (inner_scores[epoch]["log_loss"], epoch))
    selection_loss = inner_scores[selected_epoch]["log_loss"]

    _balanced_labels(labels[test], classes, 9)
    outer_identity = _identity(signals, labels, fit, test, seed, sfreq, device)
    outer_scores = _complete_bundle(checkpoint_dir / "outer.json", outer_identity, signals, labels, fit, test, classes, sfreq, seed, device)
    result = {epoch: dict(outer_scores[epoch]) for epoch in CHECKPOINTS}
    result["selected"] = dict(outer_scores[selected_epoch], selected_epoch=selected_epoch, selection_loss=selection_loss)
    return result
