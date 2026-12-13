"""Braindecode backbones for fixed-length M/EEG epochs, loaded on demand."""

from __future__ import annotations

import math
import warnings
from importlib import import_module
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import nn


DEFAULT_BRAIN_MODELS = ("eegnet", "shallownet", "basenet")
_MODEL_CLASSES = {
    "eegnet": "EEGNet",
    "shallownet": "ShallowFBCSPNet",
    "basenet": "AttentionBaseNet",
    "eegnex": "EEGNeX",
    "eegtcnet": "EEGTCNet",
    "ctnet": "CTNet",
    "atcnet": "ATCNet",
    "fbcnet": "FBCNet",
}
BRAIN_MODELS = tuple(_MODEL_CLASSES)


def _model_kwargs(name: str, *, n_times: int, sfreq: float, attention_mode: str | None = None) -> dict[str, Any]:
    """Resolve constructor overrides without importing the optional backend."""
    if name not in BRAIN_MODELS:
        raise ValueError(f"Unknown model {name!r}. Choose from {BRAIN_MODELS}.")
    if attention_mode is not None and (name != "basenet" or attention_mode != "se"):
        raise ValueError("Only basenet supports attention_mode='se'. Otherwise use None.")
    minimum = {"atcnet": 11, "eegtcnet": 8, "fbcnet": 8}.get(name, 4)
    if not isinstance(n_times, Integral) or isinstance(n_times, bool) or n_times < minimum:
        raise ValueError(f"{name} requires n_times to be an integer >= {minimum}.")
    if not isinstance(sfreq, Real) or isinstance(sfreq, bool) or not math.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("sfreq must be finite and positive.")
    n_times = int(n_times)

    if name == "eegnet":
        # Half-second temporal filters, followed by pooling to about 32 Hz.
        kernel = min(n_times, max(1, round(sfreq / 2)))
        pool = max(1, round(kernel / 16))
        width = n_times // pool
        return dict(
            kernel_length=kernel,
            pool1_kernel_size=pool,
            depthwise_kernel_length=min(16, width),
            pool2_kernel_size=min(8, width),
            final_layer_with_constraint=True,
        )

    if name == "fbcnet":
        # Keep a fixed bank across datasets with at least 2 Hz of transition
        # space between the last passband and Nyquist.
        if sfreq < 84 and not math.isclose(sfreq, 84):
            raise ValueError("fbcnet requires sfreq >= 84 Hz for its 4–40 Hz filter bank with a 2 Hz transition margin.")
        return dict(
            n_bands=[(lo, lo + 4) for lo in range(4, 40, 4)],
            filter_parameters={"method": "fir", "phase": "zero"},
            stride_factor=4,
            temporal_layer="LogVarLayer",
        )

    if name in ("shallownet", "basenet"):
        # ShallowNet uses a valid convolution (25 + 75 - 1 samples). BaseNet
        # pads its convolutions but needs 75 + 7 * 15 samples for its two pools.
        reference_length = 100 if name == "shallownet" else 180
        scale = min(sfreq / 250, n_times / reference_length)
        kernel = max(1, round(25 * scale))
        pool = max(1, round(75 * scale))
        stride = max(1, round(15 * scale))
        if name == "shallownet":
            return dict(filter_time_length=kernel, pool_time_length=pool, pool_time_stride=stride, final_conv_length="auto")

        width = 1 + (n_times - pool) // stride
        return dict(
            temp_filter_length_inp=kernel,
            pool_length_inp=pool,
            pool_stride_inp=stride,
            temp_filter_length=min(15, width),
            pool_length=min(8, width),
            pool_stride=min(8, width),
            attention_mode=attention_mode,
        )

    kernel = min(n_times, max(1, round(64 * sfreq / 250)))
    if name == "eegtcnet":
        # The first pool is fixed at 8. Even kernels add one padded sample,
        # and the second (even) convolution adds one more after pooling.
        # Braindecode ties the second pool size to the temporal filter count.
        width = (n_times + int(kernel % 2 == 0)) // 8 + 1
        filters = min(8, width // 2, max(2, width // 4))
        return dict(kern_length=kernel, filter_1=filters)

    # Retain enough positions for a second temporal convolution. EEGNeX
    # requires pool sizes >= 2 because it pads by one on each side.
    if name == "eegnex":
        pool = min(max(2, round(4 * sfreq / 250)), max(2, n_times // 16))
        width = (n_times + 2) // pool
        return dict(
            kernel_block_1_2=kernel,
            avg_pool_block4=pool,
            avg_pool_block5=min(8, width),
            kernel_block_4=min(16, 1 + (width - 1) // 2),
            kernel_block_5=min(16, 1 + (width - 1) // 4),
        )

    pool = min(max(1, round(8 * sfreq / 250)), max(1, n_times // 16))
    width = n_times // pool
    if name == "ctnet":
        # Keep at least four tokens for self-attention.
        return dict(kernel_size=kernel, pool_size_1=pool, pool_size_2=min(8, width // 4))

    # ATCNet needs five overlapping windows of at least seven positions.
    # Braindecode reduces the branch count if the sequence is too short.
    return dict(
        conv_block_kernel_length_1=kernel,
        conv_block_kernel_length_2=min(16, width),
        conv_block_pool_size_1=pool,
        conv_block_pool_size_2=min(7, width // 11),
        n_windows=5,
    )


def build_brain_model(
    name: str,
    *,
    n_chans: int,
    n_times: int,
    n_classes: int,
    sfreq: float,
    attention_mode: str | None = None,
) -> nn.Module:
    """Create a fresh Braindecode classifier mapping (trials, channels, samples) to logits.

    Input kernels and pooling adapt to the time grid without resampling.
    Use attention_mode="se" for the squeeze-and-excitation BaseNet variant.
    """
    for label, size, minimum in (("n_chans", n_chans, 1), ("n_classes", n_classes, 2)):
        if not isinstance(size, Integral) or isinstance(size, bool) or size < minimum:
            raise ValueError(f"{label} must be an integer >= {minimum}.")
    kwargs = _model_kwargs(name, n_times=n_times, sfreq=sfreq, attention_mode=attention_mode)
    try:
        model_class = getattr(import_module("braindecode.models"), _MODEL_CLASSES[name])
    except (ImportError, AttributeError) as exc:
        raise ImportError(f"Install neureptrace[braindecode] to use {_MODEL_CLASSES[name]}.") from exc

    if name == "fbcnet" and n_times < 2 * sfreq and not math.isclose(n_times, 2 * sfreq):
        warnings.warn("FBCNet below two seconds can be dominated by filter edge effects in the lowest bands. Prefer longer epochs.", UserWarning, stacklevel=2)
    return model_class(n_chans=int(n_chans), n_times=int(n_times), n_outputs=int(n_classes), sfreq=float(sfreq), **kwargs)
