"""Fold isolation, trainability and per-trial reuse without a checkpoint download."""

import sqlite3
from contextlib import closing

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from neureptrace.decoding import brain_probe


def _probe(**kwargs):
    return brain_probe.BrainProbe(
        "cbramod",
        sfreq=200,
        channel_names=["C3", "C4"],
        backbone={"modality": "eeg", "units": "model"},
        epochs=1,
        batch_size=3,
        **kwargs,
    )


@pytest.fixture
def epochs():
    rng = np.random.default_rng(13)
    return rng.normal(size=(8, 2, 10)), np.tile(["right", "left"], 4)


@pytest.fixture
def checkpoint(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("braindecode")
    audit = {"weight": 1.0, "pretrained": [], "inference": [], "train": []}

    class TinyBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gain = torch.nn.Parameter(torch.tensor(audit["weight"]))
            self.frozen = torch.nn.Parameter(torch.ones(2), requires_grad=False)
            self.register_buffer("counter", torch.tensor(0))
            self.dropout = torch.nn.Dropout(0.2)

        def forward(self, signals):
            audit["train" if self.training else "inference"].extend(signals.cpu().detach().numpy())
            return self.dropout(signals.mean(dim=-1) * self.gain * self.frozen)

    def build(name, **kwargs):
        audit["pretrained"].append(kwargs["pretrained"])
        return TinyBackbone(), {"model": name, "checkpoint": "synthetic"}

    monkeypatch.setattr(brain_probe, "build_backbone", build)
    return audit


@pytest.mark.parametrize("mode", brain_probe.PROBE_MODES)
def test_probe_training_and_inference(epochs, checkpoint, mode):
    data, labels = epochs
    frozen = mode in {"linear", "nonlinear"}
    aug = None if frozen else {"gaussian_noise": {"probability": 1, "std": 0.2}}
    model = _probe(mode=mode, augmentation=aug).fit(data[:6], labels[:6])
    assert checkpoint["pretrained"] == [mode != "random"]
    assert model.provenance_["mode"] == mode
    assert model.encoder_.gain.requires_grad == (not frozen)
    assert not model.encoder_.frozen.requires_grad
    if frozen:
        assert not checkpoint["train"]
        np.testing.assert_allclose(model.scaler_.mean_, data[:6].mean(axis=(0, 2)), atol=1e-6)
        assert model.encoder_.gain.item() == 1
    else:
        assert model.scaler_ is None
        assert len(checkpoint["train"]) == 6
        assert all(not any(np.allclose(row, epoch) for epoch in data) for row in checkpoint["train"])
        assert model.encoder_.gain.item() != 1
    np.testing.assert_array_equal(model.classes_, ["left", "right"])
    probabilities = model.predict_proba(data[6:])
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_array_equal(model.predict(data[6:]), model.classes_[probabilities.argmax(axis=1)])
    np.testing.assert_allclose(model.transform(data[6:]), data[6:].mean(axis=-1) * model.encoder_.gain.item(), atol=1e-6)
    np.testing.assert_allclose(model.predict_proba(data[6:7]), probabilities[:1], atol=1e-6)
    repeated = clone(model).fit(data[:6], labels[:6])
    np.testing.assert_allclose(repeated.predict_proba(data[6:]), probabilities, atol=1e-6)
    with pytest.raises(ValueError, match="channels, samples"):
        repeated.transform(data[..., :-1])


def test_cache_reuses_frozen_rows_across_folds_but_refits_scaler(epochs, checkpoint, tmp_path):
    data, labels = epochs
    first = _probe(cache_dir=tmp_path).fit(data[:6], labels[:6])
    first.predict_proba(data[6:])
    assert len(checkpoint["inference"]) == len(data)
    second = _probe(mode="nonlinear", cache_dir=tmp_path).fit(data[2:], labels[2:])
    rows = [6, 0, 3, 6]
    np.testing.assert_allclose(second.transform(data[rows]), data[rows].mean(axis=-1), atol=1e-6)
    np.testing.assert_allclose(second.scaler_.mean_, data[2:].mean(axis=(0, 2)), atol=1e-6)
    assert len(checkpoint["inference"]) == len(data)
    changed = data.copy()
    changed[1] *= 2
    second.transform(changed)
    assert len(checkpoint["inference"]) == len(data) + 1

    # Keep the checkpoint location unchanged and modify the loaded weights.
    checkpoint["weight"] = 2.0
    third = clone(first).fit(data, labels)
    np.testing.assert_allclose(third.transform(data), 2 * data.mean(axis=-1), atol=1e-6)
    assert len(checkpoint["inference"]) == 2 * len(data) + 1
    assert first.provenance_["initial_weights_sha256"] != third.provenance_["initial_weights_sha256"]
    clone(third).set_params(channel_names=["C4", "C3"]).fit(data, labels)
    assert len(checkpoint["inference"]) == 3 * len(data) + 1


def test_cache_ignores_damaged_features(epochs, checkpoint, tmp_path):
    data, labels = epochs
    probe = _probe(cache_dir=tmp_path).fit(data, labels)
    with closing(sqlite3.connect(next(tmp_path.glob("*.sqlite3")))) as db, db:
        db.execute("UPDATE features SET vector = ?", (b"bad",))
    np.testing.assert_allclose(probe.transform(data), data.mean(axis=2), atol=1e-6)
    assert len(checkpoint["inference"]) == 2 * len(data)


def test_rejects_incompatible_settings_before_loading(epochs, tmp_path):
    data, labels = epochs
    with pytest.raises(NotFittedError):
        _probe().predict(data)
    with pytest.raises(ValueError, match="channel name"):
        _probe().fit(data[:, :1], labels)
    with pytest.raises(ValueError, match="mode"):
        _probe(mode="typo").fit(data, labels)
    with pytest.raises(ValueError, match="augmentation"):
        _probe(augmentation={"gaussian_noise": {}}).fit(data, labels)
    for mode in ("random", "finetune"):
        with pytest.raises(ValueError, match="cache_dir"):
            _probe(mode=mode, cache_dir=tmp_path).fit(data, labels)
