"""Contract tests for the optional M/EEG models and fitted decoder."""

import sys

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from neureptrace.decoding.brain_decoder import BrainDecoder
from neureptrace.decoding.brain_models import build_brain_model


@pytest.mark.parametrize(
    ("name", "attention_mode", "model_class"),
    [
        ("eegnet", None, "EEGNet"),
        ("shallownet", None, "ShallowFBCSPNet"),
        ("basenet", None, "AttentionBaseNet"),
        ("basenet", "se", "AttentionBaseNet"),
    ],
)
@pytest.mark.parametrize(("n_times", "sfreq"), [(4, 1000), (256, 250)])
def test_brain_model_training_step(name, attention_mode, model_class, n_times, sfreq):
    torch = pytest.importorskip("torch")
    bd = pytest.importorskip("braindecode")
    model = build_brain_model(name, n_chans=3, n_classes=2, n_times=n_times, sfreq=sfreq, attention_mode=attention_mode)
    assert isinstance(model, getattr(bd.models, model_class))
    if name == "basenet":
        attention = model.channel_attention_block.attention_block
        if attention_mode is None:
            assert attention is None
        else:
            assert isinstance(attention, bd.modules.SqueezeAndExcitation)

    model.train()
    logits = model(torch.randn(2, 3, n_times))
    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(grad).all() for grad in gradients)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"name": "other"}, "Unknown model"),
        ({"name": "eegtcnet", "n_times": 7}, "eegtcnet.*8"),
        ({"name": "atcnet", "n_times": 10}, "atcnet.*11"),
        ({"name": "fbcnet", "n_times": 7}, "fbcnet.*8"),
        ({"name": "fbcnet", "sfreq": 83.5}, "84 Hz"),
        ({"n_chans": True}, "n_chans"),
        ({"n_times": 3}, "n_times"),
        ({"n_classes": 1}, "n_classes"),
        ({"sfreq": True}, "sfreq"),
        ({"sfreq": float("nan")}, "sfreq"),
        ({"sfreq": 0}, "sfreq"),
        ({"attention_mode": "se"}, "attention_mode"),
        ({"name": "basenet", "attention_mode": "unknown"}, "attention_mode"),
    ],
)
def test_brain_model_rejects_invalid_settings(overrides, message):
    settings = {"name": "eegnet", "n_chans": 3, "n_times": 64, "n_classes": 2, "sfreq": 128}
    with pytest.raises(ValueError, match=message):
        build_brain_model(**(settings | overrides))


def test_brain_model_missing_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "braindecode.models", None)
    with pytest.raises(ImportError, match=r"neureptrace\[braindecode\]"):
        build_brain_model("eegnet", n_chans=3, n_classes=2, n_times=64, sfreq=128)


@pytest.mark.parametrize(
    ("name", "width"),
    [("eegnet", 16), ("shallownet", 40), ("basenet", 16), ("eegnex", 16), ("eegtcnet", 12), ("ctnet", 160), ("atcnet", 32), ("fbcnet", 1152)],
)
def test_brain_decoder_training_and_frozen_inference(name, width):
    pytest.importorskip("braindecode")
    rng = np.random.default_rng(13)
    n_times = 256 if name == "fbcnet" else 32
    train = rng.normal(size=(7, 3, n_times)) * 1e-13
    labels = np.array(["right", "left", "right", "left", "right", "left", "right"])
    test = rng.normal(size=(4, 3, n_times)) * 1e-13
    test[1:] *= 100  # The other held-out epochs must not affect the first.
    decoder = BrainDecoder(name, sfreq=128, epochs=1, batch_size=3, seed=17).fit(train, labels)
    np.testing.assert_array_equal(decoder.classes_, ["left", "right"])
    np.testing.assert_allclose(decoder.scaler_.transform(train).std(axis=(0, 2)), 1, atol=1e-6)

    probabilities = decoder.predict_proba(test)
    assert probabilities.shape == (4, 2)
    assert np.all((0 <= probabilities) & (probabilities <= 1))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_array_equal(decoder.predict(test), decoder.classes_[probabilities.argmax(axis=1)])
    embeddings = decoder.transform(test)
    assert embeddings.shape == (4, width)
    assert np.isfinite(embeddings).all()
    np.testing.assert_allclose(decoder.predict_proba(test[:1]), probabilities[:1], atol=1e-6)
    np.testing.assert_allclose(decoder.transform(test[:1]), embeddings[:1], atol=1e-5)
    repeated = clone(decoder).fit(train, labels)
    np.testing.assert_allclose(repeated.predict_proba(test), probabilities, atol=1e-6)

    with pytest.raises(ValueError, match="channels, samples"):
        decoder.predict_proba(test[:, :-1])


def test_brain_decoder_rejects_invalid_inputs_before_optional_imports():
    decoder = BrainDecoder("eegnet", sfreq=128)
    epochs = np.zeros((2, 3, 32))
    with pytest.raises(NotFittedError):
        decoder.transform(epochs)
    with pytest.raises(ValueError, match="trials, channels, samples"):
        decoder.fit(epochs.reshape(2, -1), [1, 2])
    with pytest.raises(ValueError, match="finite"):
        decoder.fit(np.full_like(epochs, np.nan), [1, 2])
    with pytest.raises(ValueError, match="label"):
        decoder.fit(epochs, [1, None])
    with pytest.raises(ValueError, match="label"):
        decoder.fit(epochs, ["left", np.nan])
    with pytest.raises(ValueError, match="two classes"):
        decoder.fit(epochs, [1, 1])


@pytest.mark.parametrize(("name", "model_class"), [("ctnet", "CTNet"), ("atcnet", "ATCNet"), ("eegnex", "EEGNeX"), ("eegtcnet", "EEGTCNet")])
@pytest.mark.parametrize("n_times", [60, 210])
def test_temporal_models_retain_sequence_on_short_meg_windows(name, model_class, n_times):
    torch = pytest.importorskip("torch")
    bd = pytest.importorskip("braindecode")
    model = build_brain_model(name, n_chans=4, n_times=n_times, n_classes=3, sfreq=600)
    assert isinstance(model, getattr(bd.models, model_class))
    if name == "ctnet":
        assert model.sequence_length >= 4
    elif name == "atcnet":
        assert model.n_windows == 5
        assert model.Tw >= 7
    elif name == "eegtcnet":
        with torch.no_grad():
            temporal = model.eegnet_tc(model.arrange_dim_input(torch.randn(2, 4, n_times)))
        assert temporal.shape[2] >= 4

    logits = model(torch.randn(2, 4, n_times))
    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(grad).all() for grad in gradients)


def test_fbcnet_fixed_filter_bank_and_edge_warning():
    bd = pytest.importorskip("braindecode")
    with pytest.warns(UserWarning, match="filter edge effects"):
        model = build_brain_model("fbcnet", n_chans=3, n_classes=2, n_times=60, sfreq=600)
    assert isinstance(model, bd.models.FBCNet)
    assert model.n_bands == 9
    assert model.stride_factor == 4
    assert model.filter_parameters == {"method": "fir", "phase": "zero"}
