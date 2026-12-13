"""Braindecode backbones for fixed-length M/EEG epochs, loaded on demand."""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn


BRAIN_MODELS = ("eegnet", "shallownet", "basenet")


def build_brain_model(
    name: str,
    *,
    n_chans: int,
    n_times: int,
    n_classes: int,
    sfreq: float,
    attention_mode: str | None = None,
) -> nn.Module:
    """Create a fresh classifier mapping (trials, channels, samples) to logits.

    The reference settings use 128 Hz for EEGNet and 250 Hz for ShallowNet
    and BaseNet. Scale the input filters and pooling to retain their duration
    in seconds. For short epochs, shrink them together to fit the window.
    Subsequent layers see the pooled sampling rate. No data are resampled.

    Use ``attention_mode="se"`` for the squeeze-and-excitation BaseNet variant.
    The standard BaseNet comparison disables channel attention.
    """
    if name not in BRAIN_MODELS:
        raise ValueError(f"Unknown model {name!r}. Choose from {BRAIN_MODELS}.")
    if attention_mode is not None and (name != "basenet" or attention_mode != "se"):
        raise ValueError("Only basenet supports attention_mode='se'. Otherwise use None.")
    for label, size, minimum in (("n_chans", n_chans, 1), ("n_times", n_times, 4), ("n_classes", n_classes, 2)):
        if not isinstance(size, Integral) or isinstance(size, bool) or size < minimum:
            raise ValueError(f"{label} must be an integer >= {minimum}.")
    if not isinstance(sfreq, Real) or isinstance(sfreq, bool) or not math.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("sfreq must be finite and positive.")

    try:
        from braindecode.models import AttentionBaseNet, EEGNet, ShallowFBCSPNet
    except ImportError as exc:
        raise ImportError("Install neureptrace[braindecode] to use the neural epoch decoders.") from exc

    common = {"n_chans": n_chans, "n_times": n_times, "n_outputs": n_classes, "sfreq": sfreq}
    if name == "eegnet":
        # Half-second temporal filters, followed by pooling to about 32 Hz.
        kernel = min(n_times, max(1, round(sfreq / 2)))
        pool = max(1, round(kernel / 16))
        width = n_times // pool
        return EEGNet(
            **common,
            kernel_length=kernel,
            pool1_kernel_size=pool,
            depthwise_kernel_length=min(16, width),
            pool2_kernel_size=min(8, width),
            final_layer_with_constraint=True,
        )

    # ShallowNet uses a valid convolution (25 + 75 - 1 samples). BaseNet
    # pads its convolutions but needs 75 + 7 * 15 samples for its two pools.
    reference_length = 100 if name == "shallownet" else 180
    scale = min(sfreq / 250, n_times / reference_length)
    kernel = max(1, round(25 * scale))
    pool = max(1, round(75 * scale))
    stride = max(1, round(15 * scale))
    if name == "shallownet":
        return ShallowFBCSPNet(
            **common,
            filter_time_length=kernel,
            pool_time_length=pool,
            pool_time_stride=stride,
            final_conv_length="auto",
        )

    # Rounding can leave fewer than eight positions after the first pool.
    width = 1 + (n_times - pool) // stride
    return AttentionBaseNet(
        **common,
        temp_filter_length_inp=kernel,
        pool_length_inp=pool,
        pool_stride_inp=stride,
        temp_filter_length=min(15, width),
        pool_length=min(8, width),
        pool_stride=min(8, width),
        attention_mode=attention_mode,
    )
