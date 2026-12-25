"""ATCNet source reuse with an explicit, limited recipient calibration set.

The neural backend is Braindecode, using NeuRepTrace's existing model factory.
No fitting function accepts evaluation labels or evaluation signals. The fixed
epoch policy is exploratory; it was not selected on donor-only pseudo-targets.
In particular, one-shot calibration does not silently acquire a validation set.

Source weights may be checkpointed in a private local directory. Do not upload
these checkpoints, trial probabilities or raw signals as public artifacts.
The caller owns participant splits, acquisition budgets and public aggregation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ATCNetPolicy:
    """Frozen training budgets, with no validation or early stopping."""

    source_epochs: int = 20
    adaptation_epochs: int = 20
    scratch_epochs: int = 80
    source_learning_rate: float = 1e-3
    adaptation_learning_rate: float = 1e-4
    scratch_learning_rate: float = 1e-3
    batch_size: int = 64
    weight_decay: float = 1e-4
    selection: str = "fixed_exploratory_policy"

    def __post_init__(self):
        for key in ("source_epochs", "adaptation_epochs", "scratch_epochs", "batch_size"):
            value = getattr(self, key)
            minimum = 2 if key == "batch_size" else 1
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        for key in ("source_learning_rate", "adaptation_learning_rate", "scratch_learning_rate", "weight_decay"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0 or (key != "weight_decay" and value == 0):
                raise ValueError(f"Invalid {key}")
        if self.selection != "fixed_exploratory_policy":
            raise ValueError("Only the implemented fixed exploratory policy is supported")


@dataclass(frozen=True)
class ATCNetFit:
    """A private CPU state snapshot and the fitted channel transformation."""

    classes: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    epoch_shape: tuple[int, int]
    sfreq: float
    seed: int
    policy: ATCNetPolicy
    state: dict[str, Any]
    metadata: dict[str, Any]
    identity: dict[str, Any] | None = None


DonorATCNet = ATCNetFit


def _seed_and_frequency(seed, sfreq):
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if isinstance(sfreq, bool) or not isinstance(sfreq, Real) or not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("sfreq must be positive and finite")
    return int(seed), float(sfreq)


def _signals(values, name):
    values = np.asarray(values)
    if values.ndim != 3 or not all(values.shape) or values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real epochs shaped (trials, channels, time)")
    return values


def _rows(values, n):
    rows = np.arange(n, dtype=np.int64) if values is None else np.asarray(values)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows) or len(np.unique(rows)) != len(rows) or rows.min() < 0 or rows.max() >= n:
        raise ValueError("donor_rows must contain distinct valid trial indices")
    return rows.astype(np.int64, copy=False)


def _labels(values, n):
    values = np.asarray(values)
    if values.shape != (n,) or values.dtype.kind not in "iu":
        raise ValueError("Supply one integer stimulus code per training trial")
    return values


def _readonly(values):
    out = np.array(values, copy=True)
    out.setflags(write=False)
    return out


def _channel_statistics(signals, rows):
    scaler = StandardScaler()
    for start in range(0, len(rows), 128):
        chunk = signals[rows[start : start + 128]].astype(np.float64)
        if not np.isfinite(chunk).all():
            raise ValueError("Training signals must be finite")
        scaler.partial_fit(chunk.transpose(0, 2, 1).reshape(-1, chunk.shape[1]))
    return _readonly(scaler.mean_), _readonly(scaler.scale_)


def _normalise(signals, mean, scale, rows=None):
    rows = np.arange(len(signals)) if rows is None else rows
    if signals.shape[1] != len(mean) or mean.shape != scale.shape or np.any(scale <= 0) or not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("Invalid fitted channel transformation")
    out = np.empty((len(rows), *signals.shape[1:]), dtype=np.float32)
    for start in range(0, len(rows), 128):
        chunk = signals[rows[start : start + 128]].astype(np.float64)
        if not np.isfinite(chunk).all():
            raise ValueError("Neural signals must be finite")
        out[start : start + len(chunk)] = (chunk - mean[None, :, None]) / scale[None, :, None]
    if not np.isfinite(out).all():
        raise ValueError("Normalised neural signals must be finite")
    return out


def _fit_atcnet(train, targets, n_classes, sfreq, seed, *, epochs, learning_rate, policy, device, initial_state=None):
    """Train a fresh optimiser, optionally starting from copied donor weights."""
    import torch
    from braindecode import EEGClassifier
    from neureptrace.decoding import build_brain_model

    use_cuda = torch.device(device).type == "cuda"
    with torch.random.fork_rng(devices=None if use_cuda else []):
        if use_cuda:
            torch.manual_seed(seed)
        else:
            torch.random.default_generator.manual_seed(seed)
        network = build_brain_model("atcnet", n_chans=train.shape[1], n_times=train.shape[2], n_classes=n_classes, sfreq=sfreq)
        if initial_state is not None:
            network.load_state_dict(initial_state, strict=True)
        net = EEGClassifier(
            network, optimizer=torch.optim.AdamW, optimizer__weight_decay=policy.weight_decay,
            lr=learning_rate, max_epochs=epochs, batch_size=policy.batch_size,
            iterator_train__shuffle=True, iterator_train__drop_last=False,
            iterator_train__num_workers=0, iterator_valid__num_workers=0,
            train_split=None, device=device, verbose=0,
        )
        net.fit(train, targets)
        losses = np.asarray(net.history[:, "train_loss"], dtype=float)
        if len(losses) != epochs or not np.isfinite(losses).all() or np.any(losses < 0):
            raise ValueError("Incomplete or non-finite neural training trajectory")
        state = {name: tensor.detach().cpu().clone() for name, tensor in net.module_.state_dict().items()}
    return state, {"epochs_completed": int(epochs), "train_loss": float(losses[-1]), "initial_epoch_train_loss": float(losses[0]),
                   "optimizer_updates": int(epochs * ((len(train) + policy.batch_size - 1) // policy.batch_size)),
                   "device": str(device), "training_shuffle": True, "stopping_rule": "fixed_epoch_budget", "converged": None}


def _predict_atcnet(state, inputs, n_classes, sfreq, seed, *, batch_size, device):
    """Inference uses eval mode, so scored trials cannot update batch statistics."""
    import torch
    from neureptrace.decoding import build_brain_model

    use_cuda = torch.device(device).type == "cuda"
    with torch.random.fork_rng(devices=None if use_cuda else []):
        if use_cuda:
            torch.manual_seed(seed)
        else:
            torch.random.default_generator.manual_seed(seed)
        network = build_brain_model("atcnet", n_chans=inputs.shape[1], n_times=inputs.shape[2], n_classes=n_classes, sfreq=sfreq)
        network.load_state_dict(state, strict=True)
        network.to(device).eval()
        with torch.no_grad():
            pieces = [torch.softmax(network(batch.to(device)), dim=1).cpu().numpy()
                      for batch in torch.from_numpy(inputs).split(batch_size)]
    return np.concatenate(pieces)


def _metadata(policy, role, n_source, n_target, fit, *, source_fit=None):
    return {
        "role": role, "source_feature_trials": int(n_source), "source_labeled_trials": int(n_source),
        "target_feature_trials": int(n_target), "target_labeled_trials": int(n_target),
        "target_validation_trials": 0, "selection_source_trials": 0, "selection_target_trials": 0,
        "target_preprocessing_trials": int(n_target) if role == "target_only" else 0,
        "normalisation": "target_calibration_channel_zscore" if role == "target_only" else "frozen_donor_channel_zscore",
        "policy": asdict(policy), "policy_selection": "fixed exploratory policy; no donor-only tuning or target validation",
        "fit": dict(fit), "source_fit": copy.deepcopy(source_fit),
    }


def _runtime_versions():
    result = {}
    for name in ("torch", "braindecode", "skorch", "numpy", "scikit-learn"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "unavailable"
    return result


def _donor_identity(signals, labels, rows, sfreq, seed, policy, device):
    digest = hashlib.sha256()
    digest.update(json.dumps([signals.dtype.str, list(signals.shape[1:]), len(rows)]).encode())
    for start in range(0, len(rows), 128):
        digest.update(np.ascontiguousarray(signals[rows[start : start + 128]]).view(np.uint8))
    factory_path = Path(__file__).resolve().parents[1] / "src/neureptrace/decoding/brain_models.py"
    return {
        "schema": 1, "signal_sha256": digest.hexdigest(),
        "labels_sha256": hashlib.sha256(np.ascontiguousarray(labels[rows]).view(np.uint8)).hexdigest(),
        "rows_sha256": hashlib.sha256(np.ascontiguousarray(rows).view(np.uint8)).hexdigest(),
        "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model_factory_sha256": hashlib.sha256(factory_path.read_bytes()).hexdigest(),
        "sfreq": sfreq, "seed": seed, "device": str(device), "policy": asdict(policy), "versions": _runtime_versions(),
    }


def _save_private(path, model):
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    payload = {
        "schema": 1, "identity": model.identity, "classes": model.classes.tolist(),
        "mean": model.mean.tolist(), "scale": model.scale.tolist(), "epoch_shape": list(model.epoch_shape),
        "sfreq": model.sfreq, "seed": model.seed, "policy": asdict(model.policy),
        "state": copy.deepcopy(model.state), "metadata": copy.deepcopy(model.metadata),
    }
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=path.name + ".", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _load_private(path, identity):
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != 1 or payload.get("identity") != identity:
        raise ValueError("Donor checkpoint identity differs from requested training data or policy")
    model = ATCNetFit(
        _readonly(payload["classes"]), _readonly(payload["mean"]), _readonly(payload["scale"]),
        tuple(payload["epoch_shape"]), float(payload["sfreq"]), int(payload["seed"]),
        ATCNetPolicy(**payload["policy"]), payload["state"], payload["metadata"], payload["identity"],
    )
    if model.mean.shape != (model.epoch_shape[0],) or model.scale.shape != model.mean.shape or not np.isfinite(model.mean).all() or not np.isfinite(model.scale).all() or np.any(model.scale <= 0):
        raise ValueError("Invalid donor checkpoint transformation")
    if model.metadata["role"] != "donor" or len(model.classes) < 2 or not model.state:
        raise ValueError("Invalid donor checkpoint model")
    return model


def fit_donor_model(signals, labels, donor_rows=None, *, sfreq, seed, policy=None, device="cuda", checkpoint_path=None):
    """Fit only the supplied donor rows; optional local checkpoints are private.

    ``signals`` may be the full memory-mapped array. Neither unused signal rows
    nor their label values affect the fit or its cache identity.
    """
    policy = ATCNetPolicy() if policy is None else policy
    seed, sfreq = _seed_and_frequency(seed, sfreq)
    signals = _signals(signals, "signals")
    labels = _labels(labels, len(signals))
    rows = _rows(donor_rows, len(signals))
    classes, targets = np.unique(labels[rows], return_inverse=True)
    if len(classes) < 2:
        raise ValueError("Donor training requires at least two classes")
    identity = _donor_identity(signals, labels, rows, sfreq, seed, policy, device)
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        return _load_private(checkpoint_path, identity)
    mean, scale = _channel_statistics(signals, rows)
    train = _normalise(signals, mean, scale, rows)
    state, fit = _fit_atcnet(train, targets.astype(np.int64), len(classes), sfreq, seed, epochs=policy.source_epochs,
                            learning_rate=policy.source_learning_rate, policy=policy, device=device)
    model = ATCNetFit(_readonly(classes), mean, scale, tuple(signals.shape[1:]), sfreq, seed, policy,
                     copy.deepcopy(state), _metadata(policy, "donor", len(rows), 0, fit), identity)
    if checkpoint_path is not None:
        _save_private(checkpoint_path, model)
    return model


def _calibration(signals, labels):
    signals = _signals(signals, "calibration_signals")
    labels = _labels(labels, len(signals))
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2 or np.any(counts != counts[0]):
        raise ValueError("Calibration requires equal positive counts for at least two stimulus codes")
    return signals, labels, classes


def fit_calibrated_model(source, calibration_signals, calibration_labels, *, seed, policy=None, device="cuda"):
    """Start each recipient/budget fit from a new copy of the donor snapshot."""
    if source.metadata.get("role") != "donor" or source.metadata.get("target_feature_trials") != 0:
        raise ValueError("Calibration must start from a donor-only model, never a previously adapted recipient")
    policy = source.policy if policy is None else policy
    seed, sfreq = _seed_and_frequency(seed, source.sfreq)
    signals, labels, classes = _calibration(calibration_signals, calibration_labels)
    if tuple(signals.shape[1:]) != source.epoch_shape or not np.array_equal(classes, source.classes):
        raise ValueError("Calibration dimensions and class identities must match the donor model")
    train = _normalise(signals, source.mean, source.scale)
    targets = np.searchsorted(classes, labels).astype(np.int64)
    state, fit = _fit_atcnet(train, targets, len(classes), sfreq, seed, epochs=policy.adaptation_epochs,
                            learning_rate=policy.adaptation_learning_rate, policy=policy, device=device,
                            initial_state=copy.deepcopy(source.state))
    metadata = _metadata(policy, "p3_finetune", source.metadata["source_labeled_trials"], len(signals), fit, source_fit=source.metadata)
    return ATCNetFit(_readonly(classes), source.mean, source.scale, source.epoch_shape, sfreq, seed,
                     policy, copy.deepcopy(state), metadata)


def fit_target_model(calibration_signals, calibration_labels, *, sfreq, seed, policy=None, device="cuda"):
    """Train from scratch on exactly the labelled recipient calibration set."""
    policy = ATCNetPolicy() if policy is None else policy
    seed, sfreq = _seed_and_frequency(seed, sfreq)
    signals, labels, classes = _calibration(calibration_signals, calibration_labels)
    rows = np.arange(len(signals))
    mean, scale = _channel_statistics(signals, rows)
    train = _normalise(signals, mean, scale)
    targets = np.searchsorted(classes, labels).astype(np.int64)
    state, fit = _fit_atcnet(train, targets, len(classes), sfreq, seed, epochs=policy.scratch_epochs,
                            learning_rate=policy.scratch_learning_rate, policy=policy, device=device)
    return ATCNetFit(_readonly(classes), mean, scale, tuple(signals.shape[1:]), sfreq, seed, policy,
                     copy.deepcopy(state), _metadata(policy, "target_only", 0, len(signals), fit))


def predict(model, test_signals, *, device="cuda"):
    """Return probabilities in ``model.classes`` order, without updating state."""
    signals = _signals(test_signals, "test_signals")
    if tuple(signals.shape[1:]) != model.epoch_shape:
        raise ValueError("Evaluation dimensions must match the fitted model")
    inputs = _normalise(signals, model.mean, model.scale)
    probabilities = np.asarray(_predict_atcnet(copy.deepcopy(model.state), inputs, len(model.classes), model.sfreq, model.seed,
                                               batch_size=model.policy.batch_size, device=device))
    if probabilities.shape != (len(signals), len(model.classes)) or not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("Invalid neural probabilities")
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    return probabilities


def predict_localiser_arms(source, calibration_signals, calibration_labels, test_signals, *, seed, policy=None, device="cuda"):
    """Convenience P1/P3/T(k) comparison; cache target-only fits across panels.

    For a large runner, ``fit_target_model`` and ``predict`` permit reuse of
    T(k) across donor panels with exactly the same calibration and test rows.
    """
    policy = source.policy if policy is None else policy
    calibrated = fit_calibrated_model(source, calibration_signals, calibration_labels, seed=seed, policy=policy, device=device)
    target = fit_target_model(calibration_signals, calibration_labels, sfreq=source.sfreq, seed=seed, policy=policy, device=device)
    models = {"p1": source, "p3_finetune": calibrated, "target_only": target}
    metadata = {name: copy.deepcopy(model.metadata) for name, model in models.items()}
    metadata["p1"]["role"] = "p1"
    return {"classes": source.classes.copy(), "probabilities": {name: predict(model, test_signals, device=device) for name, model in models.items()},
            "metadata": metadata}
