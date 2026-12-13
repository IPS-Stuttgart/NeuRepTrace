"""Offline contracts for the native Braindecode foundation adapters."""

import json
import os

import numpy as np
import pytest

from neureptrace.decoding.brain_backbones import BACKBONES, build_backbone, validate_backbone

_INPUTS = {
    "brainomni": (256, 512, "meg"),
    "megxl": (50, 12, "meg"),
    "meggpt": (250, 100, "source_meg"),
    "cbramod": (200, 200, "eeg"),
    "eegpt": (256, 64, "eeg"),
}


def _settings(name):
    sfreq, n_times, modality = _INPUTS[name]
    names = ["C3", "C4", "Pz", "O1"]
    config = dict(modality=modality, units="model")
    if modality == "meg":
        config["chs_info"] = [dict(ch_name=ch, ch_type="mag", loc=[0.01, i * 0.01, 0] + np.eye(3).ravel().tolist()) for i, ch in enumerate(names)]
    elif modality == "source_meg":
        names = [f"parcel{i}" for i in range(52)]
        config.update(parcel_order=names.copy(), sign_aligned=True)
    return dict(sfreq=sfreq, channel_names=names, n_times=n_times, config=config)


@pytest.mark.parametrize("name", BACKBONES)
def test_backbone_rejects_rate_truncated_window_and_wrong_modality_without_loading(name):
    args = _settings(name)
    with pytest.raises(ValueError, match="Hz"):
        validate_backbone(name, **dict(args, sfreq=13))
    with pytest.raises(ValueError, match="samples"):
        validate_backbone(name, **dict(args, n_times=args["n_times"] - 1))
    with pytest.raises(ValueError, match="modality"):
        validate_backbone(name, **dict(args, config={"modality": "ecg"}))
    args["config"].pop("units")
    with pytest.raises(ValueError, match="units"):
        validate_backbone(name, **args)


@pytest.mark.parametrize("change", [{"sign_aligned": 1}, {"parcel_order": ["sensor"] * 52}, {"sign_aligned": False}])
def test_source_compatibility(change):
    args = _settings("meggpt")
    args["config"].update(change)
    with pytest.raises(ValueError, match="Glasser"):
        validate_backbone("meggpt", **args)


def test_default_checkpoint_pin_and_user_provenance():
    args = _settings("cbramod")
    args["config"].update(units="V", pretraining_datasets=["TUEG"], overlap="possible", local_files_only=True)
    metadata = validate_backbone("cbramod", **args)
    assert metadata["scale"] == 1e4
    assert len(metadata["revision"]) == 40 and metadata["checkpoint"].endswith("cbramod-pretrained")
    assert metadata["overlap"] == "possible" and metadata["pretraining_datasets"] == ["TUEG"]
    assert "checkpoint" not in validate_backbone("cbramod", **args, pretrained=False)
    for key, bad in (("overlap", "no"), ("local_files_only", "yes"), ("pretraining_datasets", "TUEG"), ("unknown", False)):
        with pytest.raises(ValueError):
            validate_backbone("cbramod", **dict(args, config={**args["config"], key: bad}))


def test_geometry_order_orientation_and_sensor_type():
    pytest.importorskip("braindecode")
    args = _settings("megxl")
    channels = args["config"]["chs_info"]
    metadata = validate_backbone("megxl", **args)
    channels[0]["loc"][-1] = -1
    assert metadata["geometry_hash"] != validate_backbone("megxl", **args)["geometry_hash"]
    channels[0]["loc"][-1] = 0
    with pytest.raises(ValueError, match="orientations"):
        validate_backbone("megxl", **args)
    channels[0]["ch_type"] = "eeg"
    with pytest.raises(ValueError, match="modality"):
        validate_backbone("megxl", **args)
    channels.reverse()
    with pytest.raises(ValueError, match="order"):
        validate_backbone("megxl", **args)


def test_eegpt_no_fallback_ids():
    pytest.importorskip("braindecode")
    args = _settings("eegpt")
    args["channel_names"][0] = "unknown"
    with pytest.raises(ValueError, match="electrode"):
        validate_backbone("eegpt", **args)


@pytest.mark.parametrize("name", BACKBONES)
def test_random_control_is_signal_dependent_and_differentiable(name, monkeypatch):
    bd = pytest.importorskip("braindecode")
    import torch

    args = _settings(name)
    monkeypatch.setattr(bd.models.base.EEGModuleMixin, "from_pretrained", lambda *a, **kw: pytest.fail("random control tried to load weights"))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(13)
        model, info = build_backbone(name, **args, pretrained=False)
        assert not info["pretrained"]
        x = torch.randn(2, len(args["channel_names"]), args["n_times"])
        model.eval()
        output = model(x)
        assert output.ndim == 2 and output.shape[0] == 2 and torch.isfinite(output).all()
        assert not torch.equal(output[0], output[1])
        output.square().mean().backward()
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.parameters())
        with pytest.raises(ValueError, match="dimensions"):
            model(x[:, :, :-1])


def test_local_safetensors_round_trip_and_partial_load_rejection(tmp_path):
    pytest.importorskip("huggingface_hub")
    tensor_io = pytest.importorskip("safetensors.torch")
    bd = pytest.importorskip("braindecode")
    import torch

    args = _settings("cbramod")
    args["config"].update(checkpoint=tmp_path, local_files_only=True, units="uV")
    kwargs = dict(n_outputs=2, n_chans=4, n_times=200, sfreq=200, n_layer=1)
    source = bd.models.CBraMod(**kwargs).eval()
    (tmp_path / "config.json").write_text(json.dumps(kwargs), encoding="utf-8")
    weights = source.state_dict()
    tensor_io.save_file(weights, tmp_path / "model.safetensors")
    model, info = build_backbone("cbramod", **args)
    assert json.loads(json.dumps(info))["checkpoint"] == str(tmp_path)
    assert len(info["config_sha256"]) == 64
    x = torch.randn(3, 4, 200)
    with torch.no_grad():
        torch.testing.assert_close(model.eval()(x), source(x * 0.01, return_features=True)["embedding"])
    del weights[next(key for key in weights if key.startswith("encoder."))]
    tensor_io.save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="encoder tensors"):
        build_backbone("cbramod", **args)


@pytest.mark.skipif(os.environ.get("NEUREPTRACE_CHECKPOINT_TESTS") != "1", reason="Opt in to downloading the five published checkpoints.")
@pytest.mark.parametrize("name", BACKBONES)
def test_published_checkpoint_and_random_control(name, tmp_path):
    """Exercise each training mode against actual weights and synthetic epochs."""
    from neureptrace.decoding import BrainProbe
    from neureptrace.decoding.brain_probe import PROBE_MODES

    args = _settings(name)
    n_times = args.pop("n_times")
    config = args.pop("config")
    data = np.random.default_rng(4).normal(size=(6, len(args["channel_names"]), n_times))
    labels = [0, 1, 0, 1]
    reference = None
    for mode in PROBE_MODES:
        cache = tmp_path if mode in ("linear", "nonlinear") else None
        model = BrainProbe(name, **args, backbone=config, epochs=1, batch_size=2, mode=mode, cache_dir=cache)
        model.fit(data[:4], labels)
        shapes = {key: tuple(value.shape) for key, value in model.encoder_.state_dict().items()}
        if reference is None:
            reference = shapes
        assert reference == shapes
        assert model.provenance_["pretrained"] == (mode != "random")
        if mode != "random":
            assert model.provenance_["resolved_revision"] == model.provenance_["revision"]
        scores = model.predict_proba(data[4:])
        assert scores.shape == (2, 2) and np.isfinite(scores).all()
        np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-6)
        del model
    assert len(list(tmp_path.glob("*.sqlite3"))) == 1
