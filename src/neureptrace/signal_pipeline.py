"""Opt-in, trial-local M/EEG preprocessing and training-only Braindecode augmentation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from numbers import Integral, Real
from typing import Any

import numpy as np

from neureptrace.io.dataset import EpochDataset

_EEG_KEYS = {"reference", "montage", "bad_channels", "flat_uv", "reject_uv"}
_PREPROCESSING = _EEG_KEYS | {"modality", "notch_freqs", "l_freq", "h_freq", "resample", "baseline", "moving_standardize"}

# A fixed order gives equivalent YAML mappings the same behavior and random streams.
_AUGMENTATIONS = {
    "amplitude_scale": ("AmplitudeScale", "interval"),
    "frequency_shift": ("FrequencyShift", "max_delta_freq"),
    "gaussian_noise": ("GaussianNoise", "std"),
    "channel_dropout": ("ChannelsDropout", "p_drop"),
    "smooth_time_mask": ("SmoothTimeMask", "mask_len_samples"),
}


def _options(value, name, allowed):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping.")
    unknown = set(value).difference(allowed)
    if unknown:
        raise ValueError(f"Unsupported {name} keys: {sorted(map(str, unknown))}.")
    return dict(value)


def _number(value, name, *, positive=True):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{name} must be a finite {'positive ' if positive else ''}number.")
    return float(value)


def _pair(value, name, *, positive):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be an increasing pair.")
    low, high = (_number(item, name, positive=positive) for item in value)
    if low >= high:
        raise ValueError(f"{name} must be an increasing pair.")
    return low, high


def _check_eeg(provenance):
    if any(ch_type != "eeg" for ch_type in provenance.get("channel_types", ())):
        raise ValueError("EEG preprocessing requires EEG-only channels in every recording.")
    for source in provenance.get("sources", ()):
        _check_eeg(source)


def _repair_eeg(data, info, config):
    """Group identical bad-channel masks to reuse MNE's geometry-only interpolation."""
    import mne

    montage = config.get("montage")
    if not isinstance(montage, str) or not montage:
        raise ValueError("EEG channel repair requires a named MNE montage.")
    info.set_montage(montage, on_missing="raise")
    bads = config.get("bad_channels", [])
    names = info.ch_names
    if not isinstance(bads, (tuple, list)) or not all(ch in names for ch in bads):
        raise ValueError("bad_channels must list existing EEG channel names.")
    mask = np.broadcast_to(np.isin(names, bads), data.shape[:2]).copy()
    if "flat_uv" in config or "reject_uv" in config:
        amplitude = np.ptp(data, axis=-1) * 1e6
        if "flat_uv" in config:
            mask |= amplitude < _number(config["flat_uv"], "flat_uv")
        if "reject_uv" in config:
            mask |= amplitude > _number(config["reject_uv"], "reject_uv")
        if config.get("flat_uv", 0) >= config.get("reject_uv", np.inf):
            raise ValueError("flat_uv must be less than reject_uv.")
    groups = defaultdict(list)
    for index in np.flatnonzero(mask.any(axis=1)):
        groups[tuple(np.asarray(names)[mask[index]].tolist())].append(int(index))
    repaired = {}
    for channels, indices in groups.items():
        if len(names) - len(channels) < 4:
            raise ValueError(f"Fewer than four good EEG channels remain in trial {indices[0]}.")
        epochs = mne.EpochsArray(data[indices], info, verbose=False)
        epochs.info["bads"] = list(channels)
        epochs.interpolate_bads(verbose=False)
        data[indices] = epochs.get_data(copy=False)
        repaired.update({str(index): list(channels) for index in indices})
    return repaired


def _eeg_steps(dataset, data, sfreq, config, provenance):
    import mne

    if config.get("modality") != "eeg":
        raise ValueError("EEG reference and interpolation require explicit modality: eeg.")
    _check_eeg(dataset.provenance)
    info = mne.create_info(dataset.channel_names, sfreq, ch_types="eeg")
    if {"bad_channels", "flat_uv", "reject_uv"} & config.keys():
        provenance["interpolated_channels"] = _repair_eeg(data, info, config)
    elif "montage" in config:
        raise ValueError("montage requires bad_channels, flat_uv or reject_uv.")
    if "reference" in config:
        ref = config["reference"]
        if ref != "average" and (not isinstance(ref, list) or not ref or not all(ch in info.ch_names for ch in ref) or len(set(ref)) != len(ref)):
            raise ValueError("reference must be 'average' or a nonempty list of distinct EEG channel names.")
        epochs = mne.EpochsArray(data, info, verbose=False)
        epochs.set_eeg_reference(ref_channels=ref, verbose=False)
        data = epochs.get_data(copy=False)
    return data


def _filter(data, sfreq, config):
    from mne.filter import filter_data, notch_filter

    def frequency(value, name):
        freq = _number(value, name)
        if freq >= sfreq / 2 or np.isclose(freq, sfreq / 2, rtol=1e-10):
            raise ValueError(f"{name} must lie below Nyquist.")
        return freq

    notches = config.get("notch_freqs", [])
    if not isinstance(notches, (tuple, list)):
        raise ValueError("notch_freqs must be a list of frequencies in Hz.")
    low = frequency(config["l_freq"], "l_freq") if config.get("l_freq") is not None else None
    high = frequency(config["h_freq"], "h_freq") if config.get("h_freq") is not None else None
    if low and high and low >= high:
        raise ValueError("l_freq must be smaller than h_freq.")
    for notch in notches:
        data = notch_filter(data, sfreq, [frequency(notch, "notch_freqs")], method="iir", copy=False, verbose=False)
    if low or high:
        data = filter_data(data, sfreq, low, high, method="iir", copy=False, verbose=False)
    return data


def _resample(data, times, sfreq, target):
    from scipy.signal import resample_poly

    # Use the sampling-rate ratio itself, not the ratio of rounded array lengths.
    # This keeps event timing exact even when the epoch includes both endpoints.
    ratio = Fraction(target / sfreq).limit_denominator(10_000)
    if not np.isclose(float(ratio) * sfreq, target, rtol=1e-8, atol=0) or ratio.numerator > 100_000:
        raise ValueError("resample requires a representable sampling-rate ratio.")
    count = (len(times) - 1) * ratio.numerator // ratio.denominator + 1
    if count < 2:
        raise ValueError("resample would leave fewer than two samples.")
    output = resample_poly(data, ratio.numerator, ratio.denominator, axis=-1, padtype="reflect")
    return output[..., :count], times[0] + np.arange(count) / target


def preprocess_epochs(dataset: EpochDataset, config: Mapping[str, Any] | None = None) -> EpochDataset:
    """Apply fixed offline operations independently to each trial, preserving row order.

    No fitted statistics cross trial boundaries. These operations can use samples
    outside a decoding window, so window times do not imply causal availability.
    """
    if config is None:
        return dataset
    cfg = _options(config, "preprocessing", _PREPROCESSING)
    if not cfg:
        return dataset
    if "modality" in cfg and cfg["modality"] not in ("eeg", "meg"):
        raise ValueError("modality must be 'eeg' or 'meg'.")
    sfreq = dataset.infer_sampling_frequency()
    data, times = dataset.data.copy(), dataset.times.copy()
    provenance = {**dataset.provenance, "preprocessing": deepcopy(cfg)}
    if _EEG_KEYS & cfg.keys():
        data = _eeg_steps(dataset, data, sfreq, cfg, provenance)
    if {"notch_freqs", "l_freq", "h_freq"} & cfg.keys():
        data = _filter(data, sfreq, cfg)
    if "resample" in cfg:
        data, times = _resample(data, times, sfreq, _number(cfg["resample"], "resample"))
    if "baseline" in cfg:
        from mne.baseline import rescale

        start, stop = _pair(cfg["baseline"], "baseline", positive=False)
        tol = min(1e-9, (times[1] - times[0]) * 1e-4)
        if start < times[0] - tol or stop > times[-1] + tol or not np.any((times >= start - tol) & (times <= stop + tol)):
            raise ValueError("baseline must be inside the processed epoch and contain samples.")
        data = rescale(data, times, baseline=(start - tol, stop + tol), copy=False, verbose=False)
    if "moving_standardize" in cfg:
        options = _options(cfg["moving_standardize"], "moving_standardize", {"factor_new", "eps"})
        factor = _number(options.get("factor_new"), "factor_new")
        if factor >= 1:
            raise ValueError("factor_new must be less than one.")
        eps = _number(options.get("eps"), "eps")
        from braindecode.preprocessing import exponential_moving_standardize

        for trial in data:
            trial[:] = exponential_moving_standardize(trial, factor_new=factor, eps=eps)
    return replace(dataset, data=data, times=times, provenance=provenance)


def _probability(value, name):
    number = _number(value, name, positive=False)
    if not 0 <= number <= 1:
        raise ValueError(f"{name} must be in [0, 1].")
    return number


def build_augmentations(config: Mapping[str, Any] | None, *, sfreq: float, n_times: int, seed: int) -> list:
    """Create fresh label-preserving transforms for the current training fold."""
    if config is None:
        return []
    cfg = _options(config, "augmentation", _AUGMENTATIONS)
    if not cfg:
        return []
    sfreq = _number(sfreq, "sfreq")
    seeds = np.random.SeedSequence(seed).generate_state(len(_AUGMENTATIONS))
    specs = []
    for i, (name, (transform, key)) in enumerate(_AUGMENTATIONS.items()):
        if name not in cfg:
            continue
        params = _options(cfg[name], name, {"probability", key})
        params["probability"] = _probability(params.get("probability"), "probability")
        value = params.get(key)
        if key == "interval":
            params[key] = _pair(value, key, positive=True)
        elif key == "p_drop":
            params[key] = _probability(value, key)
        elif key == "mask_len_samples":
            if isinstance(value, bool) or not isinstance(value, Integral) or not 0 < value < n_times:
                raise ValueError(f"mask_len_samples must be a positive integer below window length {n_times}.")
            params[key] = int(value)
        else:
            params[key] = _number(value, key)
            if key == "max_delta_freq":
                if params[key] >= sfreq / 2:
                    raise ValueError("max_delta_freq must be below Nyquist.")
                params["sfreq"] = sfreq
        specs.append((transform, params, int(seeds[i])))
    from braindecode import augmentation

    return [getattr(augmentation, transform)(**params, random_state=random_state) for transform, params, random_state in specs]


def augmentation_kwargs(config: Mapping[str, Any] | None, *, sfreq: float, n_times: int, seed: int) -> dict:
    """Build only EEGClassifier's training iterator options. Inference stays clean."""
    transforms = build_augmentations(config, sfreq=sfreq, n_times=n_times, seed=seed)
    if not transforms:
        return {}
    from braindecode.augmentation import AugmentedDataLoader

    return {"iterator_train": AugmentedDataLoader, "iterator_train__transforms": transforms}
