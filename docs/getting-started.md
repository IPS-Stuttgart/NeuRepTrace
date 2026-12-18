# Getting started

Start with a simulated experiment to see how NeuRepTrace turns held-out
predictions into a report. Then use the same analysis with your own epochs.

## Install a release

Download the wheel from [GitHub Releases](https://github.com/IPS-Stuttgart/NeuRepTrace/releases).
In a Python 3.11–3.14 virtual environment, run these commands from the
download directory, substituting the version you downloaded.

```bash
python -m pip install ./neureptrace-0.9.0-py3-none-any.whl
python -m pip check
neureptrace doctor --skip-optional
```

Check the [compatibility policy](compatibility.md) when upgrading an existing workflow.

## Install from a checkout

Use Python 3.11–3.14 in an active virtual environment. Run these commands
from the repository root.

```bash
python -m pip install -e .
neureptrace doctor --skip-optional
```

With Poetry, use `poetry install --with dev` and prefix the remaining
commands with `poetry run`. The logistic baseline needs neither a GPU nor
pretrained weights. For [neural networks or foundation models](neural-decoders.md),
install the optional backend with `python -m pip install -e '.[braindecode]'`.

## Run your first experiment

Can a decoder distinguish which finger moved, beyond identifying the hand?
The [simulation](examples.md#hand-and-finger-information) generates 128
trials from four participants. It fits a separate logistic model in each
time window, always holding out one participant.

```bash
neureptrace demo --condition-on-hand --permutations 9
```

Open `results/representation_evidence/report.md`. Read the **between**
rows for hand identity and **within** rows for finger identity given
the hand. Both windows carry hand information. Only the late window
contains a simulated finger signal. The **late - early** row measures
the change in gain within each participant.

The example randomizes finger assignments within participant and hand,
then reruns training and evaluation. With nine refits, the smallest possible
p-value is 0.1. Use this quick run to check the output. Try the
[negative control](examples.md#hand-and-finger-information) to see what
happens when the decoder can predict the hand alone.

## Reuse the held-out predictions

The simulation also exports one probability vector per trial and test
time. This command reproduces the observed gains without retraining.

```bash
neureptrace evidence \
    --observations results/representation_evidence/observations.csv \
    --class-groups '{"L-index":"left","L-thumb":"left","R-index":"right","R-thumb":"right"}' \
    --window early 0.10 0.20 --window late 0.20 0.30 \
    --contrast late early --plot --output-dir results/descriptive
```

Compare `mean_effect` in the two `endpoints.csv` files. The estimates
should agree up to numerical precision. The descriptive report leaves
p-values blank because the prediction file contains no randomized refits.

A gain of 0.5 bits per forecast means the geometric mean probability
assigned to the true label is about 1.41 times the reference probability.
The default reference is uniform. When class frequencies or task cues
already predict the label, consider a [matched task-only reference](evidence.md#choose-the-comparison-before-inspecting-the-scores).

## Use your own M/EEG epochs

Suppose `study-epo.fif` contains multiple participants, with one epoch per
trial and metadata columns `participant`, `run` and `label`. This example
assumes the recording covers 0–300 ms and that all training folds contain
every class. Save this [dataset config](dataset-config.md) as `study.yml`
next to the epochs file.

```yaml
dataset:
  type: mne_epochs
  epochs: study-epo.fif
decoding:
  label_column: label
  group_column: participant
neural:
  models: [logistic]
  protocol: loso
  tmin: 0.0
  tmax: 0.30
  window_ms: 100
  step_ms: 100
```

Choose windows and a reference based on the experimental design before
examining the data. Check that complete bins fit the windows at your
sampling rate. The example uses the uniform reference for illustration.

```bash
neureptrace neural-decode study.yml --output-dir results/neural
neureptrace evidence --observations results/neural/observations.csv \
    --window early 0.10 0.20 --window late 0.20 0.30 \
    --contrast late early --plot --output-dir results/study
```

The first command writes fold metrics in `summary.csv` and trial-level
probabilities in `observations.csv`. The second reads the probabilities.
Start with `results/study/report.md`, then inspect `subject_effects.csv`
and `timecourse.csv` for variation across participants.

### Choose what should generalize

- **New participant.** Keep `protocol: loso`. Each model trains on the
  other participants. Source training sets overlap, so the resulting
  participant scores cannot automatically be treated as independent.
- **New run of a known participant.** Use `protocol: within` and
  `run_column: run` under `neural`. Use a new output directory. Each fold
  holds out one entire run within one participant.
- **A new participant with limited calibration data.** Choose a
  [paired target budget](neural-decoders.md#compare-target-data-budgets)
  and reserve a separate evaluation set.

### Decide whether a test is justified

If trial labels are exchangeable within each participant and run, repeat
the same planned analysis with [full refits](evidence-refits.md). With
999 draws this runs 1,000 decoding pipelines including the observed fit.

```bash
neureptrace evidence --refit-config study.yml --block-column run \
    --window early 0.10 0.20 --window late 0.20 0.30 \
    --contrast late early --permutations 999 --seed 42 \
    --output-dir results/study-refits
```

These p-values test label exchangeability within blocks. A late-minus-early
contrast can be extreme under this null even when the relevant scientific
question concerns two genuinely informative windows. See the
[statistical guide](evidence-statistics.md) for the assumptions needed to
test a paired difference about zero. Review the [validation checklist](validation-checklist.md)
before a paper-facing analysis.

## Other MNE entry points

For a single participant with labels in a separate events CSV, see the
[MNE session benchmark](benchmarking.md#nod-animateinanimate-pilot).
Use `neureptrace mne-time-decode` for fold-local decoding. The default
leaves epoch normalization off. With `--normalization subject_z`, the
decoder fits channel means and standard deviations on each training fold
and applies them to the corresponding held-out trials. The
[MNE command guide](api-overview.md#mne-time-decoding) covers other
backends and target adaptation.

To combine logistic regression and a linear SVM on the same kind of input,
use the ensemble command. Supply one events row per epoch in recording order.

```bash
neureptrace-mne-time-decode-ensemble \
    --epochs path/to/sub-01_epo.fif \
    --metadata-csv path/to/sub-01_events.csv \
    --label-column stim_is_animate --group-column session --subject sub-01 \
    --decoder logistic-svm-ensemble \
    --out results/nod_sub-01_animate_ensemble.csv \
    --observations-out results/nod_sub-01_animate_ensemble_observations.csv
```

## Find commands and check the environment

The [API overview](api-overview.md) gives a runnable Python equivalent
of the scoring workflow. Inspect the available commands and the active
environment with the following utilities.

```bash
neureptrace --list-commands
neureptrace --list-commands --list-format json
neureptrace doctor --dataset-config study.yml --skip-optional
```
