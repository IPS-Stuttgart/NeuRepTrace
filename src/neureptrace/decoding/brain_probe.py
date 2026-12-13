"""Fold-local classifiers and optional reusable frozen Braindecode embeddings."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from neureptrace.metrics import validate_probability_inputs
from neureptrace.observations import stable_hash

from .brain_backbones import build_backbone
from .brain_decoder import _epochs, _fit_classifier, _validate_training

PROBE_MODES = ("linear", "nonlinear", "finetune", "random")
FROZEN_MODES = PROBE_MODES[:2]


def _weights_digest(encoder) -> str:
    """Fingerprint actual parameters and persistent buffers, even for local files."""
    import torch

    digest = hashlib.sha256()
    for key, value in encoder.state_dict().items():
        digest.update(repr((key, tuple(value.shape), value.dtype)).encode())
        # View bytes directly so bfloat16 tensors and scalar buffers are supported.
        digest.update(value.detach().cpu().reshape(-1).contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def _extract(encoder, data, batch_size, device):
    import torch

    encoder.eval()
    with torch.no_grad():
        batches = torch.from_numpy(data).split(batch_size)
        features = [encoder(batch.to(device)).float().cpu() for batch in batches]
    matrix = torch.cat(features).numpy()
    if matrix.ndim != 2 or matrix.shape[0] != len(data) or not matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("The backbone must produce a finite embedding vector per epoch.")
    return matrix


def _cached_extract(encoder, data, batch_size, device, directory, namespace):
    """Cache rows independently of labels, split membership, order and probe head."""
    directory.mkdir(parents=True, exist_ok=True)
    # One transactional file per encoder configuration. Store only numeric
    # vectors and checksums, never pickled Python objects or training labels.
    with closing(sqlite3.connect(directory / f"{namespace}.sqlite3", timeout=30)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS features (key BLOB PRIMARY KEY, vector BLOB, checksum BLOB)")
        keys = [hashlib.sha256(row).digest() for row in data]
        rows, missing = {}, {}
        for index, key in enumerate(keys):
            if key in rows or key in missing:
                continue
            entry = db.execute("SELECT vector, checksum FROM features WHERE key = ?", (key,)).fetchone()
            if entry and hashlib.sha256(key + entry[0]).digest() == entry[1]:
                rows[key] = np.frombuffer(entry[0], dtype="<f4")
            else:
                missing[key] = index
        # Do expensive inference outside a write transaction. A concurrent
        # worker can safely fill the same entries in the meantime.
        pending = list(missing.values())
        for start in range(0, len(pending), batch_size):
            indices = pending[start : start + batch_size]
            features = _extract(encoder, data[indices], batch_size, device)
            records = []
            for index, vector in zip(indices, features, strict=True):
                key = keys[index]
                rows[key] = vector
                blob = vector.astype("<f4", copy=False).tobytes()
                records.append((key, blob, hashlib.sha256(key + blob).digest()))
            with db:
                db.executemany("INSERT OR REPLACE INTO features VALUES (?, ?, ?)", records)
    return np.stack([rows[key] for key in keys])


class BrainProbe(ClassifierMixin, BaseEstimator):
    """Probe or fine-tune a foundation encoder on one training fold of raw epochs.

    The linear and nonlinear heads see standardized frozen features. The
    finetune and random controls train a linear head and the backbone's
    trainable parameters together. All modes share BrainDecoder's optimizer
    and training budget. The backbone adapter handles signal units.
    """

    def __init__(
        self,
        name: str,
        *,
        sfreq: float,
        channel_names: Sequence[str],
        backbone: Mapping,
        mode: str = "linear",
        cache_dir: str | Path | None = None,
        augmentation: Mapping | None = None,
        epochs: int = 30,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        seed: int = 13,
        device: str = "cpu",
    ):
        self.name = name
        self.sfreq = sfreq
        self.channel_names = channel_names
        self.backbone = backbone
        self.mode = mode
        self.cache_dir = cache_dir
        self.augmentation = augmentation
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.seed = seed
        self.device = device

    def fit(self, X, y):
        """Train a new probe. No held-out epochs or labels participate."""
        data, targets, classes = _validate_training(self, X, y)
        if self.mode not in PROBE_MODES:
            raise ValueError(f"Choose mode from {PROBE_MODES}.")
        frozen = self.mode in FROZEN_MODES
        if frozen and self.augmentation:
            raise ValueError("Signal augmentation requires finetune or random mode.")
        if not frozen and self.cache_dir is not None:
            raise ValueError("cache_dir applies only to frozen linear and nonlinear probes.")
        if isinstance(self.channel_names, str) or len(self.channel_names) != data.shape[1]:
            raise ValueError("Supply one channel name per input channel.")
        try:
            import torch
        except ImportError as exc:
            raise ImportError("Install neureptrace[braindecode] to use BrainProbe.") from exc

        data = np.ascontiguousarray(data, dtype=np.float32)
        use_cuda = torch.device(self.device).type == "cuda"
        with torch.random.fork_rng(devices=None if use_cuda else []):
            if use_cuda:
                torch.manual_seed(int(self.seed))
            else:
                torch.random.default_generator.manual_seed(int(self.seed))
            encoder, provenance = build_backbone(
                self.name,
                sfreq=self.sfreq,
                channel_names=self.channel_names,
                n_times=data.shape[2],
                config=self.backbone,
                pretrained=self.mode != "random",
            )
            provenance = dict(provenance, mode=self.mode, initial_weights_sha256=_weights_digest(encoder))
            encoder.to(self.device)
            cache = scaler = None
            if frozen:
                encoder.requires_grad_(False)
                if self.cache_dir is not None:
                    # Both probe heads consume the same frozen embeddings.
                    identity = {key: value for key, value in provenance.items() if key != "mode"}
                    namespace = stable_hash(
                        [
                            "brain-probe-v1",
                            version("braindecode"),
                            torch.__version__,
                            self.device,
                            self.name,
                            self.channel_names,
                            self.sfreq,
                            data.shape[1:],
                            self.backbone,
                            identity,
                        ],
                        length=64,
                    )
                    cache = (Path(self.cache_dir), namespace)
                features = self._features(encoder, data, cache)
                scaler = StandardScaler()
                train = scaler.fit_transform(features)
                width = features.shape[1]
            else:
                train = data
                width = _extract(encoder, data[:1], self.batch_size, self.device).shape[1]

            nn = torch.nn
            if self.mode == "nonlinear":
                head = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, len(classes)))
            else:
                head = nn.Linear(width, len(classes))
            model = head if frozen else nn.Sequential(encoder, head)
            classifier = _fit_classifier(self, model, train, targets)

        self.classifier_ = classifier
        self.encoder_ = encoder.eval()
        self.scaler_ = scaler
        self.classes_ = classes
        self.epoch_shape_ = data.shape[1:]
        self.provenance_ = provenance
        self.cache_ = cache
        return self

    def _features(self, encoder, data, cache):
        if cache is None:
            return _extract(encoder, data, self.batch_size, self.device)
        return _cached_extract(encoder, data, self.batch_size, self.device, *cache)

    def _inputs(self, X):
        check_is_fitted(self, "encoder_")
        data = _epochs(X)
        if data.shape[1:] != self.epoch_shape_:
            raise ValueError(f"Expected (channels, samples) = {self.epoch_shape_}, got {data.shape[1:]}.")
        return np.ascontiguousarray(data, dtype=np.float32)

    def transform(self, X) -> np.ndarray:
        """Return raw pooled embeddings before fold-specific standardization."""
        data = self._inputs(X)
        return self._features(self.encoder_, data, self.cache_)

    def predict_proba(self, X) -> np.ndarray:
        """Return softmax probabilities ordered by classes_."""
        check_is_fitted(self, "classifier_")
        inputs = self.scaler_.transform(self.transform(X)) if self.scaler_ is not None else self._inputs(X)
        return validate_probability_inputs(self.classifier_.predict_proba(inputs))[0]

    def predict(self, X) -> np.ndarray:
        """Return the most probable original class label."""
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
