"""Supervised neural decoding and frozen features for raw M/EEG epochs."""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted

from neureptrace.metrics import validate_probability_inputs

from .brain_models import build_brain_model


def _epochs(X) -> np.ndarray:
    data = np.asarray(X)
    if data.ndim != 3 or not all(data.shape):
        raise ValueError("Expected non-empty epochs shaped (trials, channels, samples).")
    if data.dtype.kind not in "iuf" or not np.isfinite(data).all():
        raise ValueError("Epochs must contain finite real signal values.")
    return data


def _validate_training(estimator, X, y):
    """Check the common training contract before loading optional libraries."""
    data = _epochs(X)
    labels = np.asarray(y, dtype=object)
    if labels.shape != (len(data),) or pd.isna(labels).any():
        raise ValueError("Supply one non-missing label per training trial.")
    encoder = LabelEncoder()
    targets = encoder.fit_transform(y).astype(np.int64)
    if len(encoder.classes_) < 2:
        raise ValueError("Training requires at least two classes.")
    for key, value, minimum in (("epochs", estimator.epochs, 1), ("batch_size", estimator.batch_size, 2), ("seed", estimator.seed, 0)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}.")
    if isinstance(estimator.learning_rate, bool) or not isinstance(estimator.learning_rate, Real) or not np.isfinite(estimator.learning_rate) or estimator.learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite.")
    return data, targets, encoder.classes_


def _fit_classifier(estimator, model, train, targets):
    """Train with a fixed budget and a clean evaluation iterator."""
    from neureptrace.signal_pipeline import augmentation_kwargs

    try:
        import torch
        from braindecode import EEGClassifier
    except ImportError as exc:
        raise ImportError("Install neureptrace[braindecode] to use the neural epoch decoders.") from exc
    classifier = EEGClassifier(
        model,
        optimizer=torch.optim.AdamW,
        optimizer__weight_decay=1e-4,
        lr=estimator.learning_rate,
        max_epochs=estimator.epochs,
        batch_size=estimator.batch_size,
        iterator_train__drop_last=False,
        train_split=None,
        device=estimator.device,
        verbose=0,
        **augmentation_kwargs(estimator.augmentation, sfreq=estimator.sfreq, n_times=train.shape[-1], seed=estimator.seed),
    )
    classifier.fit(train, targets)
    return classifier


class BrainDecoder(ClassifierMixin, BaseEstimator):
    """Fit a Braindecode EEGClassifier to one training fold of 3-D epochs.

    The training budget is fixed in advance. No validation or target data
    are used to fit channel statistics or select checkpoints. Probability
    columns follow classes_. The transform method returns frozen embeddings.
    """

    def __init__(
        self,
        name: str,
        *,
        sfreq: float,
        epochs: int = 30,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        seed: int = 13,
        device: str = "cpu",
        attention_mode: str | None = None,
        augmentation: dict | None = None,
    ):
        self.name = name
        self.sfreq = sfreq
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.seed = seed
        self.device = device
        self.attention_mode = attention_mode
        self.augmentation = augmentation

    def fit(self, X, y):
        """Train a fresh network. Labels can be strings or non-contiguous integers."""
        data, targets, classes = _validate_training(self, X, y)
        try:
            import torch
        except ImportError as exc:
            raise ImportError("Install neureptrace[braindecode] to use the neural epoch decoders.") from exc
        from mne.decoding import Scaler

        # Fit across training trials and time, independently per channel.
        # This works with native tesla units without a fixed microvolt floor.
        scaler = Scaler(scalings="mean")
        train = scaler.fit_transform(data).astype(np.float32)
        use_cuda = torch.device(self.device).type == "cuda"
        with torch.random.fork_rng(devices=None if use_cuda else []):
            if use_cuda:
                torch.manual_seed(int(self.seed))
            else:
                torch.random.default_generator.manual_seed(int(self.seed))
            model = build_brain_model(
                self.name,
                n_chans=data.shape[1],
                n_times=data.shape[2],
                n_classes=len(classes),
                sfreq=self.sfreq,
                attention_mode=self.attention_mode,
            )
            classifier = _fit_classifier(self, model, train, targets)
        self.classifier_ = classifier
        self.classes_ = classes
        self.scaler_ = scaler
        self.epoch_shape_ = data.shape[1:]
        return self

    def _inputs(self, X) -> np.ndarray:
        check_is_fitted(self, "classifier_")
        data = _epochs(X)
        if data.shape[1:] != self.epoch_shape_:
            raise ValueError(f"Expected (channels, samples) = {self.epoch_shape_}, got {data.shape[1:]}.")
        return self.scaler_.transform(data).astype(np.float32)

    def predict_proba(self, X) -> np.ndarray:
        """Return uncalibrated softmax probabilities in training class order."""
        inputs = self._inputs(X)
        probabilities = self.classifier_.predict_proba(inputs)
        return validate_probability_inputs(probabilities)[0]

    def predict(self, X) -> np.ndarray:
        """Return predictions in the original label space."""
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]

    def transform(self, X) -> np.ndarray:
        """Extract one pooled Braindecode embedding per epoch with dropout disabled."""
        inputs = self._inputs(X)
        import torch

        model = self.classifier_.module_.eval()
        with torch.no_grad():
            batches = torch.from_numpy(inputs).split(self.batch_size)
            features = [model(batch.to(self.device), return_features=True)["embedding"].cpu() for batch in batches]
        return torch.cat(features).numpy()
