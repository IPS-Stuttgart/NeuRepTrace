# Neural epoch decoders

Use `neureptrace neural-decode` to compare Braindecode models on the same
held-out trials. The default comparison runs EEGNet, ShallowNet and BaseNet.
Use `--models` to select any subset of the table. All models take arrays shaped
`(trials, channels, time samples)`. The optional extra installs the neural
backend. The standard installation continues to support the classical decoders.

```bash
python -m pip install -e '.[braindecode]'
```

With Poetry, use `poetry install --with dev -E braindecode`. To run the
neural tests, use `python -m pytest tests/test_brain_models.py tests/test_neural_decode.py`
in that environment.

| Model name | Braindecode implementation |
| --- | --- |
| `eegnet` | [EEGNet](https://braindecode.org/stable/generated/braindecode.models.EEGNet.html) with a constrained final layer |
| `shallownet` | [ShallowFBCSPNet](https://braindecode.org/stable/generated/braindecode.models.ShallowFBCSPNet.html) with automatic final convolution length |
| `basenet` | [AttentionBaseNet](https://braindecode.org/stable/generated/braindecode.models.AttentionBaseNet.html) with channel attention disabled |
| `basenet-se` | AttentionBaseNet with squeeze-and-excitation |
| `eegnex` | [EEGNeX](https://braindecode.org/stable/generated/braindecode.models.EEGNeX.html) with dilated temporal convolutions |
| `eegtcnet` | [EEGTCNet](https://braindecode.org/stable/generated/braindecode.models.EEGTCNet.html) with a temporal convolutional network (TCN) |
| `ctnet` | [CTNet](https://braindecode.org/stable/generated/braindecode.models.CTNet.html) with a Transformer |
| `atcnet` | [ATCNet](https://braindecode.org/stable/generated/braindecode.models.ATCNet.html) with attention and five overlapping TCN windows |
| `fbcnet` | [FBCNet](https://braindecode.org/stable/generated/braindecode.models.FBCNet.html) with nine 4 Hz bands and log variance |

## Compare across and within subjects

The command accepts an [MNE or FieldTrip dataset config](dataset-config.md).
For example, with `BUSH_MEG_DATA_DIR` pointing to the main experiment MAT files,
run these commands from the repository root.

```bash
neureptrace neural-decode configs/bush_meg/all_protocols.yml \
    --protocol loso --tmin 0 --tmax 0.35 \
    --models eegnet eegnex eegtcnet ctnet atcnet \
    --output-dir results/neural/loso

neureptrace neural-decode configs/bush_meg/all_protocols.yml \
    --protocol within --folds 5 --tmin 0 --tmax 0.35 \
    --models eegnet eegnex eegtcnet ctnet atcnet \
    --output-dir results/neural/within
```

These are standalone comparisons. The command reads the dataset and metadata
definitions, `decoding.label_column`, `decoding.group_column` and optional
`decoding.trial_filter`. Set `--label-column` and `--group-column` to override
the class and subject columns. For mixed trial types, explicitly select the
intended rows, for example `--set 'decoding.trial_filter={"role":"main"}'`
when there is a `role` column. The command uses its own training and window
settings. It does not apply the classical preprocessing, subject whitening,
PCA or model grids from the config.

- `loso` holds out one subject at a time. Only the remaining subjects
  contribute to fitting the scaler and network.
- `within` fits a separate model per subject and stratified fold. If trials
  share a recording run or block, use `--run-column run` with the appropriate
  metadata column to hold out one whole run at a time. This replaces the
  trial-level split specified by `--folds`.
- All training folds must contain every class. Use comparable sessions,
  consistent channel order and a common class definition across subjects.
- The default window covers the entire epoch. `--tmin` and `--tmax` select
  an inclusive interval in seconds. For time-resolved decoding, add
  `--window-ms 200 --step-ms 50`. Each complete window gets a fresh model
  using the same trial split. The output time is the window center. It
  includes data up to `window_stop`, so it cannot be treated as a causal
  decision time.

## Choose a window

The factory adjusts temporal kernels and pooling without resampling the
recordings. EEGNet uses 128 Hz as its reference rate. The other temporal
models use 250 Hz. Short windows can change the model's effective capacity.
The sample counts below are implementation limits. For scientific comparisons,
match the input interval and the evaluation trials across models.

| Model | Minimum samples | How the window affects the model |
| --- | ---: | --- |
| EEGNet, ShallowNet, BaseNet and BaseNet-SE | 4 | Filters and pooling shrink to fit the input. |
| EEGNeX | 4 | Kernel lengths account for dilation and the width after pooling. |
| EEGTCNet | 8 | Braindecode ties the second pool size to `filter_1`. The factory reduces the filter count on short inputs to retain at least two TCN steps. |
| CTNet | 4 | The pooling schedule retains at least four attention tokens. |
| ATCNet | 11 | The pooling schedule preserves five internal windows of at least seven positions each. |
| FBCNet | 8 | Use at least 84 Hz and preferably two seconds or more per window. |

For example, at 600 Hz a 100 ms input contains 60 samples. CTNet receives
four tokens and EEGTCNet receives four time steps with two temporal filters.
ATCNet uses five internal windows, each spanning 16 pooled positions.
These internal windows are distinct from the input windows selected by
`--window-ms`.

For a spectral comparison, select `--models shallownet fbcnet` on longer
epochs. FBCNet uses a fixed 4–40 Hz bank of zero-phase FIR filters and
four time segments. The 84 Hz minimum leaves a 2 Hz transition margin
below Nyquist. The lowest-band filter spans about 1.65 seconds with
Braindecode 2.1. Short epochs can be dominated by edge effects, so the
decoder warns below two seconds. Reduce `--batch-size` for high-channel-count
recordings if the filter bank exceeds available memory.

## Fitting and results

MNE's `Scaler(scalings="mean")` standardizes each channel across training
trials and time points. The command checks the input length and sampling
rate for every requested model before fitting the first fold.

Braindecode's `EEGClassifier` trains with cross-entropy and AdamW for a fixed
budget. The defaults are `--epochs 30 --batch-size 32 --learning-rate 0.001
--seed 13 --device cpu`. Use `--device cuda` with a compatible PyTorch
installation. Select settings independently of test outcomes.

Each output directory contains two files.

- `summary.csv` contains one row per model, subject, fold and window with
  accuracy, balanced accuracy, negative log-likelihood (`log_loss`), multiclass
  Brier score and expected calibration error. It also records `n_chans`,
  `n_times`, `sfreq` and the Braindecode constructor overrides as JSON in
  `model_kwargs`. Unlisted options use the installed library's defaults.
- `observations.csv` contains one held-out prediction per trial, model and
  window, including original sample indices, class names and probabilities.
  These are uncalibrated softmax outputs. The file can be checked with
  `neureptrace validate-observations results/neural/loso/observations.csv --profile canonical`.

## Use frozen features

The scikit-learn compatible estimator accepts original class labels. Fit it
inside each outer training fold. Keep the same sensor order and time grid
for inference.

```python
from neureptrace.decoding import BrainDecoder

decoder = BrainDecoder("shallownet", sfreq=250, epochs=30, seed=13)
decoder.fit(X_train, y_train)
probabilities = decoder.predict_proba(X_test)  # columns follow decoder.classes_
features_train = decoder.transform(X_train)
features_test = decoder.transform(X_test)
```

`transform` returns Braindecode's pooled embedding with dropout disabled.
For a custom training loop, `neureptrace.decoding.build_brain_model` also
returns the underlying PyTorch module directly.
