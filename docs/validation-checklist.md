# Validation checklist

Use this checklist before fitting a decoder and again before interpreting
the results. A structurally valid forecast file can still come from a
leaky split or an invalid randomization.

## Before looking at test scores

- **Define the claim.** Specify the target, participant population, reference
  forecast, primary score, time windows and direction of each contrast.
  Include all tested times, models, class groupings and contrasts in the
  planned family. Reserve new data for hypotheses suggested by the plots.
- **Separate the folds.** Split by the unit you want to generalize to,
  such as a run, stimulus or participant. Keep repeated measurements that
  share the unit together. Assign trials to folds before cropping or
  augmentation. Check for overlapping raw samples across folds.
- **Trace every fitted step.** Fit scaling, feature selection and tuning
  inside training folds. Estimate calibration on disjoint calibration rows
  or out-of-fold training predictions. Check the temporal reach of filters
  before interpreting an early response or a baseline.
- **Audit transfer.** Record which target signals and labels are available
  for adaptation, fitting and calibration. Keep evaluation trials fixed
  across [protocols](neural-decoders.md) and report target budgets. Check
  pretrained encoders for overlap with test participants or recordings.

## Dataset configuration

For example, inspect the effective BUSH-MEG config before loading recordings.

```bash
neureptrace validate-dataset-config configs/bush_meg/stimulus_decoding.yml --print-effective-config
```

Use `--check-files` once paths are staged on the execution machine. This catches missing epoch files, metadata CSVs, and participant-template mistakes before a decoder allocates memory or starts cross-validation.

## Dataset specs and manifests

For a versioned dataset spec, validate and expand the spec through the grouped dataset CLI.

```bash
neureptrace dataset validate examples/configs/pymegdec_bushmeg.yml --require-files
neureptrace dataset manifest examples/configs/pymegdec_bushmeg.yml --workflow stimulus_transfer --out results/manifest.csv
```

Commit or archive the expanded manifest with the result bundle when the manifest defines a benchmark split or a paper-facing run.

## Probability observations

Validate the observation table before downstream analysis.

```bash
neureptrace-validate-observations results/observations.csv --profile canonical --report-out results/observation_validation.csv
```

Choose the profile that matches the analysis.

- `canonical` checks trial forecasts, probability normalization and reproducibility columns.
- `temporal-model` checks sequence-based temporal analyses.
- `stimulus-detection` checks continuous stream event detection.

Use `--require-normalized` for profiles that otherwise allow unnormalized
scores. If rescaling is intentional, save a separate copy with
`--normalize-out`. Investigate missing values and unexpected row sums first.
For MNE exports, an `unmatched_class_column` warning naming
`class_prior_correction` refers to model metadata. Check the numbered
class and probability pairs separately.

For [predictive evidence](evidence.md), also check that the decoder and
reference use the same class order, labels, trial IDs, folds and test bins.
Require one forecast per condition, subject, session, trial and test time.
Confirm that class imbalance or a known task cue alone cannot explain the
claimed gain. Include a matched task-only reference where appropriate.

## Before calculating a p-value

- Check the assignment design before [permutation refits](evidence-refits.md).
  Preserve run, session or task strata as required. Shuffle whole trials
  and repeat every supervised step. Synchronized stimuli across participants
  can require synchronized shuffles outside the built-in design.
- Check independence before [participant resampling](evidence-statistics.md).
  Shared source data in leave-one-subject-out folds can invalidate sign
  flips and participant bootstraps. Sign flips also require joint sign
  symmetry under the null. Keep estimates descriptive if no design fits.
- Choose enough draws to resolve the intended threshold. With 99 Monte
  Carlo draws the minimum possible p-value is 0.01. Report the tested
  family and adjusted p-values. Separate runs receive separate corrections.
- Verify an appropriate negative control. For example, to test finger
  identity beyond hand identity, preserve the hand on each trial and
  shuffle fingers within participant and hand if the assignment allows it.

## Environment diagnostics

Record the environment used for the analysis.

```bash
mkdir -p results
neureptrace-doctor --json > results/neureptrace_doctor.json
```

This records required and optional dependency status, which makes later failures easier to distinguish from data or model issues.

## Result handoff

Keep the original and effective config, split manifest, data and checkpoint
versions, code commit, exact commands, validation and doctor reports.
For an evidence run, retain `manifest.json`, `endpoints.csv`,
`subject_effects.csv`, `timecourse.csv` and `report.md`. Record the
randomization rationale alongside the block definitions, seeds, draw counts
and assignment hashes. Keep participant forecasts and identifiers in an
access-controlled location.
