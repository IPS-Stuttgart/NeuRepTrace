# Epoch preprocessing and training augmentation

[Neural decoding](neural-decoders.md) accepts two optional mappings under
`neural` in the dataset YAML. Omit either mapping or use `{}` to disable
it. The example assumes EEG sampled above 100 Hz, with at least 200 ms of
pre-stimulus data. Choose settings from the recording and task before
examining held-out results.

```yaml
neural:
  preprocessing:
    modality: eeg
    reference: average
    notch_freqs: [50]
    l_freq: 1
    h_freq: 40
    resample: 128
    baseline: [-0.2, 0]
  augmentation:
    gaussian_noise: {probability: 0.5, std: 0.05}
    channel_dropout: {probability: 0.2, p_drop: 0.05}
```

Use matching subjects, windows, seeds and budgets to compare the two runs.

```bash
neureptrace neural-decode eeg.yml --models eegnet --protocol loso \
    --output-dir results/augmented

neureptrace neural-decode eeg.yml --models eegnet --protocol loso \
    --set 'neural.augmentation={}' --output-dir results/clean
```

## Preprocessing order

The Python function `neureptrace.signal_pipeline.preprocess_epochs(dataset,
config)` takes an `EpochDataset` and the contents of `neural.preprocessing`.
It preserves trial indices, metadata, channel order and sensor geometry.
The returned dataset records the configuration under
`provenance["preprocessing"]`. Each trial is processed independently before
selecting time windows. No step estimates statistics over multiple trials.

1. **EEG channel repair and reference.** These options require
   `modality: eeg`. The pipeline checks MNE channel types when available.
   For untyped input, ensure all channels are EEG. Use `reference: average`
   or a list of reference channel names, such as `[M1, M2]`. For MEG,
   omit all EEG-specific keys and use `modality: meg`.
2. **Filtering.** MNE applies each frequency in `notch_freqs` in turn,
   then applies `l_freq` (high pass), `h_freq` (low pass) or both (band
   pass). All frequencies are in Hz. These are zero-phase IIR filters.
3. **Resampling.** `resample` gives the desired sampling frequency in Hz.
   SciPy polyphase filtering anchors the first sample at the original
   start time and retains samples through the original end time. The
   final sample can shift earlier by less than one output sample period.
4. **Baseline correction.** MNE subtracts the mean over the inclusive
   `baseline` interval in seconds on the processed time grid, per channel.
5. **Moving standardization.** Optionally set
   `moving_standardize: {factor_new: 0.01, eps: 1.0e-9}` for Braindecode's
   exponential moving standardization. Its history resets at each trial.
   Set `eps` in the input signal units. It is a lower bound on the standard
   deviation, so a value suitable for volts may suppress a signal in tesla.
   Check the expected input scale before using a pretrained model.

**Timing matters.** These are offline operations. Zero-phase filters,
resampling and full-epoch channel repair can use samples beyond a
decoding window and can shift apparent onsets. Use sufficiently padded
epochs and compare onset estimates with preprocessing disabled. Avoid
interpreting those window times as online detection times.

## EEG channel repair

For recordings in volts, add the relevant keys under
`neural.preprocessing`. This example uses the MNE 1.13 montage name for
the Colin27 10–20 layout. Choose the montage that matches the cap.

```yaml
modality: eeg
montage: colin27_1020
bad_channels: [Fp1]
flat_uv: 0.1
reject_uv: 150
```

MNE interpolates listed channels in every trial. Optional peak-to-peak
thresholds flag individual channels below `flat_uv` or above `reject_uv`
in microvolts, independently for each trial. The interpolation requires
a matching named montage and at least four remaining good electrodes.
`provenance["interpolated_channels"]` maps affected zero-based trial indices
to channel names. All trials remain in the evaluation. Define any fixed
bad-channel list independently of evaluation outcomes.

Braindecode's continuous EEGPrep pipeline can fit artifact statistics over
a whole recording and remove time intervals. The epoch pipeline therefore
does not concatenate trials to run EEGPrep. If using EEGPrep upstream,
respect the protocol's access to target recordings and check event times.

## Training augmentation

The decoder builds a fresh Braindecode `AugmentedDataLoader` for each fit.
Only the training iterator applies transforms. Held-out predictions,
calibration inputs and feature extraction use clean inputs. Each transform
requires a `probability` between 0 and 1 and its own magnitude. The
following example shows the fixed application order.

```yaml
neural:
  augmentation:
    amplitude_scale: {probability: 0.2, interval: [0.9, 1.1]}
    frequency_shift: {probability: 0.2, max_delta_freq: 1.0}
    gaussian_noise: {probability: 0.5, std: 0.05}
    channel_dropout: {probability: 0.2, p_drop: 0.05}
    smooth_time_mask: {probability: 0.2, mask_len_samples: 8}
```

The transform seeds derive from the training seed and are independent of
YAML key order. `interval` gives positive amplitude multipliers.
`max_delta_freq` is in Hz. Noise `std` is in model input units, which for
the conventional neural decoders are training-fold channel standard
deviations. `p_drop` is the conditional probability per channel. Mask
length uses samples after resampling and must be shorter than the window.
Test spectral shifts and masking separately when timing or frequency is
a scientific outcome.

For trainable foundation models (`finetune` and `random`), augmentation
runs before the backbone's unit conversion. Specify noise in the units of
the preprocessed epochs. A standard deviation of 0.05 in normalized units
would be excessive in volts or tesla. Frozen probes reuse clean embeddings
and reject signal augmentation.
