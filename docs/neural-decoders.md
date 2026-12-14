# Neural epoch decoders

For a reproducible comparison on the established BUSH-MEG held-out segments,
use the [matched neural benchmark](bushmeg-neural-benchmark.md). It explicitly
matches training access and temporal information, includes classical controls,
and separates the early response from the two-second FBCNet comparison.

Use `neureptrace neural-decode` to compare Braindecode models on the same
held-out trials. The default comparison runs EEGNet, ShallowNet and BaseNet.
Use `--models` to select conventional networks or foundation encoders. All models take arrays shaped
`(trials, channels, time samples)`. The optional extra installs the neural
backend. The standard installation continues to support the classical decoders.

```bash
python -m pip install -e '.[braindecode]'
```

With Poetry, use `poetry install --with dev -E braindecode`.
The defaults remain a source-only leave-one-subject-out (LOSO) comparison
with no augmentation or temperature calibration. These extensions are opt-in.

- [Epoch preprocessing and training augmentation](signal-pipeline.md)
- [BrainOmni, MEG-XL, MEG-GPT, CBraMod and EEGPT](brain-backbones.md)
- [Frozen probes, fine-tuning, random controls and caching](brain-probe.md)

## From forecasts to evidence

Use `--models logistic` for a CPU baseline on the same held-out trials with
the standard installation. The baseline fits a feature scaler and logistic
regression inside each fold. It can also run alongside the neural models
when augmentation is off.

Pass `observations.csv` to [the evidence workflow](evidence.md) for
participant-level gain over a prior and paired temporal contrasts. Use
[whole-trial permutation refits](evidence-refits.md) when the design
justifies shuffling labels inside the specified blocks.

## Conventional models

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

The command reads the dataset and metadata
definitions, `decoding.label_column`, `decoding.group_column` and optional
`decoding.trial_filter`. Set `--label-column` and `--group-column` to override
the class and subject columns. For mixed trial types, explicitly select the
intended rows, for example `--set 'decoding.trial_filter={"role":"main"}'`
when there is a `role` column. Use a separate `neural` section for all
neural settings. The command ignores classical preprocessing, subject
whitening, PCA and model grids. CLI arguments take precedence over
`neural` options. Use underscores in YAML, as in `window_ms`, `batch_size`
and `trial_id_column`. YAML cache directories, geometry files and local
checkpoint paths beginning with `./` are relative to the config file.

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

## Compare target data budgets

For matched comparisons, use the paired protocols below. All arms reuse
the project's `build_protocol_splits` function. It reserves a stratified
third of each subject's trials or one complete run with `--run-column`.
Each subject must have every class on both sides. Specify a stable
`--trial-id-column` within each subject to reproduce splits after row
reordering. Otherwise the original row index identifies each trial.
Choose runs that keep overlapping epochs in the same partition.

| Protocol | Labeled fit data | Additional access to the held-out subject |
| --- | --- | --- |
| `p1` | All source subjects | None |
| `p2` | All source subjects | A label-blind draw of K × class count non-test epochs |
| `p2-full` | All source subjects | All unlabeled non-test epochs |
| `p3` | Sources plus K target trials per class | None beyond the labeled budget |
| `p3-target` | K target trials per class | None beyond the labeled budget |
| `p4` | All labeled target non-test trials | None beyond the fit set |

Use `--shots K` with `p2`, `p3` and `p3-target`. It controls a nested draw
at fixed seed. All paired protocols leave the same evaluation rows untouched
by model fitting, scaling, and calibration. The split planner uses labels
for stratification and checks class coverage. For each P2 arm the runner
maps test channels to the source mean and standard deviation using target
moments estimated on the unlabeled draw. P3 pools labeled epochs with equal
per-trial weight. These are neural baselines. They do not replicate the
BUSH-MEG paper's whitening or subspace estimators. P4 is a held-out
within-person reference. There is no full-access oracle in this runner.

For a matched comparison with a dataset that has `run` and `trial` columns,
run the following commands.

```bash
for arm in p1 p2-full p4
do
    neureptrace neural-decode eeg.yml --models eegnet --protocol "$arm" \
        --trial-id-column trial --run-column run --output-dir "results/$arm"
done
for arm in p2 p3 p3-target
do
    neureptrace neural-decode eeg.yml --models eegnet --protocol "$arm" --shots 4 \
        --trial-id-column trial --run-column run --output-dir "results/$arm"
done
```

## Probability calibration

`--calibration temperature` reserves a complete source subject before fitting.
This requires at least two source subjects. For target-only fits the runner
reserves a complete training run if provided, or a stratified training fold
otherwise. The reserved rows cannot contribute to network training or
fitted scalers. Insufficient groups or classes cause an error.

For P3 only, `--calibration target-temperature` instead fits the classifier
on source subjects and spends the K labeled target trials per class solely
on temperature selection. Both options minimize log loss over NeuRepTrace's
temperature grid using the reserved labels. Each emits matched raw and
calibrated predictions from the same model on the same evaluation rows.
Use `emission_mode` to separate them before fitting a temporal model.
Calibration can worsen held-out predictions. Compare log loss, Brier score
and reliability alongside accuracy.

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

For conventional models, MNE's `Scaler(scalings="mean")` standardizes
each channel across training trials and time points. The command checks the input length and sampling
rate for every requested model before fitting the first fold.

Braindecode's `EEGClassifier` trains with cross-entropy and AdamW for a fixed
budget. The defaults are `--epochs 30 --batch-size 32 --learning-rate 0.001
--seed 13 --device cpu`. Use `--device cuda` with a compatible PyTorch
installation. Select settings independently of test outcomes.

Each output directory contains two files.

- `summary.csv` contains one row per model, subject, fold, window and emission mode with
  accuracy, balanced accuracy, negative log-likelihood (`log_loss`), multiclass
  Brier score and expected calibration error. It also records `n_chans`,
  `n_times`, `sfreq` and the Braindecode constructor overrides as JSON in
  `model_kwargs`. For foundation encoders this field records checkpoint
  provenance. Inspect `n_source_labeled`, `n_target_labeled`, `n_target_unlabeled`
  and `n_calibration` to check data access. Labeled counts include reserved
  calibration rows. `n_train` excludes them. Use `evaluation_hash` to check
  for paired trials. Fit and adaptation index hashes refer to original rows.
- `observations.csv` contains one held-out prediction per trial, model and
  window and emission mode, including original sample indices, class names,
  temperature and probabilities. The file can be checked with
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
