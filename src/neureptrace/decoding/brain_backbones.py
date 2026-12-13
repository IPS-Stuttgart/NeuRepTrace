"""Braindecode 2.1 pretrained encoders with explicit epoch and sensor contracts."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from neureptrace.observations import stable_hash


@dataclass(frozen=True)
class _Spec:
    model: str
    rate: int
    minimum: int
    modalities: tuple[str, ...]
    checkpoint: str
    revision: str


# One full tokenizer window/patch/hop/segment is a conservative comparison
# minimum, even for models whose implementation can pad much shorter signals.
_SPECS = {
    "brainomni": _Spec("BrainOmni", 256, 512, ("eeg", "meg"), "braindecode/brainomni-tiny-pretrained", "9b1b65ca01d39fd820ab55dd77ea213c32a4bc69"),
    "megxl": _Spec("MEGXL", 50, 12, ("meg",), "braindecode/megxl-pretrained", "0446ce5d77d0d0297e59e3a536b2e44f30815eb5"),
    "meggpt": _Spec("MEGGPT", 250, 100, ("source_meg",), "braindecode/meggpt-pretrained", "ef0e61b990fafcc764f4028a19cf6cb0c7c6ad94"),
    "cbramod": _Spec("CBraMod", 200, 200, ("eeg",), "braindecode/cbramod-pretrained", "f97752d786867c45e8da6a18c22d2ed542592b6e"),
    "eegpt": _Spec("EEGPT", 256, 64, ("eeg",), "braindecode/eegpt-pretrained", "219dd7b2d1e294007ea88b0a4dfec73b90bd2b6e"),
}
BACKBONES = tuple(_SPECS)
_COMMON = {"checkpoint", "revision", "local_files_only", "modality", "units", "pretraining_datasets", "overlap"}


def _geometry(chs_info, names, modality):
    if not isinstance(chs_info, (list, tuple)) or not all(isinstance(ch, Mapping) for ch in chs_info) or [ch.get("ch_name") for ch in chs_info] != names:
        raise ValueError("Supply chs_info with ch_name in exactly the dataset channel order.")
    from braindecode.models.util import geometry_from_chs_info

    try:
        geometry, types = geometry_from_chs_info(chs_info)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"Invalid chs_info positions or orientations: {exc}") from exc
    if np.any((types == 0) != (modality == "eeg")):
        raise ValueError("chs_info sensor types must match the declared modality.")
    if not np.isfinite(geometry).all() or (modality == "meg" and np.any(np.linalg.norm(geometry[:, 3:], axis=1) == 0)):
        raise ValueError("Require finite chs_info geometry and nonzero MEG orientations.")
    # Use exactly what the encoder sees, including nonpersistent geometry
    # buffers, without exporting potentially identifying coordinates.
    return stable_hash([geometry.tolist(), types.tolist()], length=64)


def validate_backbone(name, *, sfreq, channel_names: Sequence[str], n_times, config: Mapping, pretrained=True) -> dict:
    """Check the input contract without loading a checkpoint or fitting anything."""
    if name not in _SPECS:
        raise ValueError(f"Select a backbone from {BACKBONES}.")
    spec = _SPECS[name]
    if not isinstance(config, Mapping):
        raise ValueError(f"Supply a configuration mapping for {name}.")
    extras = {"brainomni": {"chs_info"}, "megxl": {"chs_info"}, "meggpt": {"parcel_order", "sign_aligned"}}
    unknown = set(config) - _COMMON - extras.get(name, set())
    if unknown:
        raise ValueError(f"Unknown {name} settings: {sorted(map(str, unknown))}.")
    if not isinstance(pretrained, bool) or not isinstance(config.get("local_files_only", False), bool):
        raise ValueError("pretrained and local_files_only must be boolean.")
    if not isinstance(sfreq, Real) or not np.isclose(sfreq, spec.rate, rtol=1e-6):
        raise ValueError(f"{name} requires {spec.rate} Hz, got {sfreq}. Resample explicitly.")
    if not isinstance(n_times, Integral) or n_times < spec.minimum:
        raise ValueError(f"Use at least {spec.minimum} samples for {name} to cover one complete tokenization window.")
    if name == "eegpt" and n_times % 32:
        raise ValueError("Use a multiple of 32 samples for EEGPT to avoid discarding a partial stride.")
    names = list(channel_names)
    if isinstance(channel_names, str) or not names or not all(isinstance(x, str) and x.strip() for x in names) or len(set(names)) != len(names):
        raise ValueError("Supply distinct non-empty channel names.")
    modality = config.get("modality")
    if modality not in spec.modalities:
        raise ValueError(f"{name} requires modality from {spec.modalities}.")
    units = config.get("units")
    scales = {"model": 1.0}
    if name == "cbramod":
        # Pretraining uses microvolts divided by 100.
        scales.update(V=1e4, uV=0.01)
    if not isinstance(units, str) or units not in scales:
        raise ValueError(f"Specify {name} input units from {tuple(scales)}. 'model' means already scaled for the checkpoint.")
    info = dict(name=name, pretrained=pretrained, sfreq=spec.rate, n_times=int(n_times), modality=modality, units=units, scale=scales[units], channel_hash=stable_hash(names))
    if name in ("brainomni", "megxl"):
        info["geometry_hash"] = _geometry(config.get("chs_info"), names, modality)
    if name == "meggpt":
        if len(names) != 52 or config.get("parcel_order") != names or config.get("sign_aligned") is not True:
            raise ValueError("MEG-GPT requires 52 Glasser parcels in released parcel_order and sign_aligned: true.")
        info.update(parcel_order=names, sign_aligned=True)
    if name == "eegpt":
        from braindecode.models.eegpt import EEGPT_CHANNELS

        canonical = {ch.upper().strip(".") for ch in names}
        if len(canonical) != len(names) or not canonical.issubset(EEGPT_CHANNELS):
            raise ValueError("Use distinct EEGPT electrode names from braindecode.models.eegpt.EEGPT_CHANNELS.")
        info["untrained_electrodes"] = sorted(canonical.intersection({"AF7", "AF8", "PO5", "PO6"}))

    if pretrained:
        checkpoint = config.get("checkpoint", spec.checkpoint)
        if not isinstance(checkpoint, (str, Path)) or not str(checkpoint).strip():
            raise ValueError("checkpoint must be a local model directory or Hub identifier.")
        revision = config.get("revision", spec.revision if str(checkpoint) == spec.checkpoint else None)
        if revision is not None and (not isinstance(revision, str) or not revision.strip() or Path(checkpoint).is_dir()):
            raise ValueError("revision must be a nonempty Hub revision and applies only to Hub identifiers.")
        datasets = config.get("pretraining_datasets", [])
        if not isinstance(datasets, list) or not all(isinstance(d, str) and d.strip() for d in datasets):
            raise ValueError("pretraining_datasets must be a list of dataset names.")
        overlap = config.get("overlap", "unknown")
        if overlap not in ("unknown", "possible", "confirmed", "excluded"):
            raise ValueError("Declare overlap as unknown, possible, confirmed or excluded.")
        info.update(checkpoint=str(checkpoint), revision=revision, pretraining_datasets=datasets, overlap=overlap)
    return info


def _initialize_codebooks(name, model):
    """Avoid all-zero MEG-XL codes and data-dependent first-batch initialization."""
    from torch import nn

    if name == "megxl":
        for layer in model.quantizer.layers:
            nn.init.normal_(layer.codebook, std=layer.codebook.shape[-1] ** -0.5)
    if name == "brainomni":
        from braindecode.modules.quantization import EMACodebook

        for layer in model.tokenizer.modules():
            if isinstance(layer, EMACodebook):
                nn.init.kaiming_uniform_(layer.embed)
                layer.embed_avg.copy_(layer.embed)
                layer.inited.fill_(1)


def _load_pretrained(cls, info, config, kwargs):
    folder = Path(info["checkpoint"])
    if folder.is_dir():
        info["config_sha256"] = hashlib.sha256((folder / "config.json").read_bytes()).hexdigest()
    model = cls.from_pretrained(
        info["checkpoint"],
        revision=info["revision"],
        local_files_only=config.get("local_files_only", False),
        filename="model.safetensors",
        **kwargs,
    )
    # Braindecode's default non-strict loader allows a new head. Ensure it
    # did not silently leave *encoder* tensors (including codebooks) random.
    provenance = getattr(model, "_pretrained_provenance", {})
    missing = [k for k in model.state_dict() if not k.startswith("final_layer.") and k not in provenance.get("loaded", ())]
    if missing:
        raise ValueError(f"Checkpoint did not load {len(missing)} encoder tensors, including {missing[:3]}.")
    datasets = getattr(getattr(model, "card_data", None), "datasets", None) or []
    info.update(resolved_revision=provenance.get("commit"), model_card_datasets=[datasets] if isinstance(datasets, str) else list(datasets))
    return model


def build_backbone(name, *, sfreq, channel_names, n_times, config, pretrained=True):
    """Return a fresh differentiable (batch, channels, time) -> (batch, features) module and provenance."""
    info = validate_backbone(name, sfreq=sfreq, channel_names=channel_names, n_times=n_times, config=config, pretrained=pretrained)
    import braindecode
    from torch import nn

    info["braindecode_version"] = braindecode.__version__
    cls = getattr(braindecode.models, _SPECS[name].model)
    kwargs = dict(n_chans=len(channel_names), n_times=int(n_times), sfreq=info["sfreq"], n_outputs=2)
    if name in ("brainomni", "megxl"):
        kwargs["chs_info"] = [dict(ch, loc=np.asarray(ch["loc"])) for ch in config["chs_info"]]
    if name == "eegpt":
        # Bypass the downstream random 19-channel projection.
        kwargs.update(chs_info=[{"ch_name": ch} for ch in channel_names], chan_proj_type="none")
    if name in ("cbramod", "meggpt"):
        kwargs["on_non_divisible"] = "pad"
    if pretrained:
        model = _load_pretrained(cls, info, config, kwargs)
    else:
        model = cls(**kwargs)
        _initialize_codebooks(name, model)
    # The unused task head can be randomly initialized even for a pretrained
    # encoder. Exclude it from the optimizer and frozen-weight fingerprint.
    model.final_layer = nn.Identity()
    scale = info["scale"]
    expected = (kwargs["n_chans"], kwargs["n_times"])

    class _Embedding(nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.model = encoder

        def forward(self, x):
            if x.ndim != 3 or x.shape[1:] != expected:
                raise ValueError("Backbone inputs must match the configured channel and time dimensions.")
            return self.model(x * scale, return_features=True)["embedding"]

    return _Embedding(model), info
