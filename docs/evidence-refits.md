# Testing decoder evidence by refitting under label permutations

A refit test asks whether a prespecified decoding pipeline performs unusually
well under a design where the assigned labels are exchangeable within blocks.
Every draw reruns the pipeline on the same signals. A whole trial gets one
label across all its time windows, decoders and folds, including folds in
which it helps train a different participant's model.

## Check the experimental design first

- The unit of assignment must be one original epoch per trial. Use
  `neural.trial_id_column` to check uniqueness within each participant.
  The loader's row positions serve as identities when no ID is provided.
- The permutation must respect how labels could have been assigned in the
  experiment. Subject is always a block. Add session, run, counterbalancing
  stratum or other restrictions with repeated `--block-column` arguments.
  Shuffling stays within the intersection of these columns and preserves
  each block's class counts. Blocks with one label remain fixed. At least
  one block must allow labels to change.
- If all participants saw an identically ordered stimulus sequence, check
  whether assignments across participants must be synchronized. Independent
  shuffles within participants cannot represent such a design. Likewise,
  repeated crops of one trial, overlapping recordings, linked stimulus
  repetitions, serial constraints or whole-run treatment assignments can
  require different randomization schemes. Holding out a run prevents a
  train/test split inside that run. It does **not** establish exchangeability
  of trials inside it.
- Prespecify trial selection, targets, models, windows, contrasts and
  preprocessing. Use only label-independent trial filters. Direct access to
  the label column in `decoding.trial_filter` is rejected. Review other
  metadata for proxies and check earlier exclusions or tuning yourself.
  Any supervised selection, tuning or preprocessing must be repeated
  inside each fit, using only its permitted training data.

## Run from a dataset config

Start with an [MNE or FieldTrip config](dataset-config.md). This example
assumes separate metadata columns for participant, trial ID, run and class.

```yaml
dataset:
  type: mne_epochs
  epochs: study-epo.fif
decoding:
  label_column: category
  group_column: participant
neural:
  protocol: loso
  trial_id_column: trial_id
  models: [logistic]
  seed: 13
  window_ms: 200
  step_ms: 50
```

```bash
neureptrace evidence --refit-config study.yml \
    --block-column run --permutations 999 --seed 42 \
    --output-dir results/evidence
```

Here `--seed` controls label shuffling and `neural.seed` stays fixed for the
observed fit and every refit. The example runs 1,000 pipelines. Multiply
that number by the folds, time windows and models to budget the estimator
fits. Use a small number of draws to check a config before committing to
a full run. Repeated assignments and the identity are legal independent
draws and are retained. With 999 draws the smallest possible Monte Carlo
p-value is 0.001. Plan enough draws for the desired precision.

The CPU baseline `logistic` uses the standard installation. It flattens
each channel-by-sample window and fits the project's class-balanced
logistic regression with fold-local feature standardization. It also works
with `neureptrace neural-decode --models logistic`. Neural augmentation is
unsupported in comparisons that include this baseline.

For [Braindecode networks or foundation models](neural-decoders.md),
configure the same `neural` section as for `neural-decode`, or pass a dotted
override such as `--set 'neural.models=["logistic","eegnet"]'`. Each fit
trains a fresh readout or network. A cache may reuse frozen embeddings
computed independently of labels. Check for pretraining overlap with the
evaluation data and keep supervised fitting out of that cache.

## Splitting and calibration

| Protocol | Held-out evaluation rows | Permutation blocks |
| --- | --- | --- |
| `loso` | All selected trials of one subject per fold | Subject plus optional block columns. Use `--block-column run` to condition on runs. |
| `within` | A whole run per fold per subject | Subject and required `neural.run_column`, plus optional columns |
| Paired protocols `p1` through `p4` | One complete held-out run per subject | Same as `within` |

The refit runner rejects trial-stratified evaluation splits because the
evaluation rows could change with the labels. Paired protocols choose a run
using fixed identifiers and per-run class coverage. Reassignments preserve
those counts. Labeled few-shot budgets are drawn again under each assignment.

With `neural.calibration: temperature`, scaling uses a separate whole
training subject when source data are available, or a training run in a
target-only design. Fit and calibration partitions must each retain all
classes. The runner rejects this option for `p3-target`, where a new
few-shot draw can lose a complete calibration run. In `p3`, the
`target-temperature` option reserves the labeled target budget for
calibration and fits the model on source subjects. Both calibration and
scoring use the current assignment. The runner aborts if a refit fails or
changes the evaluation rows, folds, conditions, class order or time grid.

## Custom Python pipelines

Pass an `EpochDataset` and a callable returning a canonical
`ProbabilityObservationTable`. The callback receives the whole dataset
with a fresh metadata frame and read-only signals. It must apply any
configured trial filter to **all** stages and return held-out rows with
original, zero-based `sample_index` positions. The runner checks the emitted
subjects, labels, seed and evaluation design. Only the callback can ensure
that the training, calibration and testing partitions are disjoint.

```python
from pathlib import Path

from neureptrace.evidence import analyze_evidence
from neureptrace.evidence_refits import permutation_refits
from neureptrace.neural_decode import evaluate_neural_decoders


def fit_predict(epochs, seed):
    _, forecasts = evaluate_neural_decoders(
        epochs, label_column="category", group_column="participant",
        models=["logistic"], protocol="loso", seed=seed,
    )
    return forecasts


observed, draws, manifest = permutation_refits(
    dataset, fit_predict, label_column="category", group_column="participant",
    block_columns=["run"], n_permutations=999, permutation_seed=42,
)
result = analyze_evidence(
    observed.frame, method="refit", n_permutations=999,
    refits=(draw.frame for draw in draws),
)
result.manifest["refit"] = manifest
result.write(Path("results/custom"))
```

The observed table is available immediately. Consuming the single-use
iterator runs the null fits and appends assignment hashes to the manifest.
Save the manifest after consumption, along with the input data version,
config and software environment. Hashes aid replay checks and do not
anonymize sensitive datasets.

A significant result pertains to this assignment null and this pipeline.
It can reflect nuisance signals correlated with the labels. It cannot by
itself identify a biological mechanism, establish a causal onset, or
demonstrate superiority over another decoder under an equal-performance
null. Inspect the direction and size of the observed effect as well.
See [statistical inference](evidence-statistics.md) for the family-wise
test and the interpretation of changes across time.
