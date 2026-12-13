# API Overview

## From epochs to evidence in Python

Run this example from the repository root with the standard installation.
The simulation adds hand information in both windows and finger information
only in the later window. Each participant serves as the held-out subject
once. The logistic baseline runs on the CPU.

```python
from examples.representation_evidence import CONTRASTS, HANDS, WINDOWS, simulate
from neureptrace.evidence import analyze_evidence
from neureptrace.neural_decode import evaluate_neural_decoders

summary, forecasts = evaluate_neural_decoders(
    simulate(seed=42),
    label_column="movement",
    group_column="subject",
    models=["logistic"],
    protocol="loso",
    window_ms=100,
)
result = analyze_evidence(
    forecasts.frame,
    class_groups=HANDS,
    windows=WINDOWS,
    contrasts=CONTRASTS,
)
print(result.endpoints[["component", "name", "mean_effect"]])
```

Use `summary` for fold metrics and `forecasts.frame` for trial-level
probabilities. In the example the `between` component measures gain for the
hand and `within` measures gain for the finger given the hand. Repeat with
`simulate(seed=42, hand_only=True)` to remove the finger signal. These
estimates are descriptive. For a test that preserves hand identity,
[refit the models](evidence-refits.md) with the participant as the grouping
column and `block_columns=["hand"]` when the design permits it.

## Choose an entry point

| Input and goal | Python API | Command or guide |
| --- | --- | --- |
| Labeled epochs and held-out predictions | [`evaluate_neural_decoders`](reference/neural-decode.md#epoch-evaluation) | [`neureptrace neural-decode`](neural-decoders.md) |
| A custom Braindecode training fold | [`BrainDecoder` and `BrainProbe`](reference/neural-decode.md#estimators) | [Models and checkpoints](brain-backbones.md) |
| Canonical probabilities and a planned comparison | [`analyze_evidence`](reference/evidence.md#analysis-and-reporting) | [`neureptrace evidence --observations`](evidence.md) |
| Raw trials and a label assignment null | [`neural_refits` or `permutation_refits`](reference/evidence.md#permutation-refits) | [`neureptrace evidence --refit-config`](evidence-refits.md) |
| Participant effects for a prespecified family | [`infer_evidence`](reference/evidence.md#participant-level-inference) | [Statistical assumptions](evidence-statistics.md) |
| Existing time-resolved metric summaries | [`neureptrace.inference`](reference/inference.md) | [Benchmarking](benchmarking.md) |

## Other command-line modules

- neureptrace.metadata
- neureptrace.validate_manifest
- neureptrace.mne_time_decode_foldlocal
- neureptrace.mne_time_decode
- neureptrace.mne_time_decode_ensemble
- neureptrace.benchmark
- neureptrace.continuous_stimulus_scan
- neureptrace.results
- neureptrace.report
- neureptrace.calibration
- neureptrace.plot_time_decode
- neureptrace.plot_calibration
- neureptrace.inference
- neureptrace.paired_stats
- neureptrace.onset_detection
- neureptrace.stimulus_detection
- neureptrace.onset_validation
- neureptrace.onset_workflow
- neureptrace.onset_sensitivity
- neureptrace.temporal_model
- neureptrace.temporal_smoothing
- neureptrace.emission_compare
- neureptrace.semantic_stages
- neureptrace.temporal_state_workflow

## MNE time decoding

- **Fold-local decoding.** `neureptrace mne-time-decode` and
  `neureptrace-mne-time-decode` use
  `neureptrace.mne_time_decode_foldlocal.run_time_resolved_decode`.
  The command uses scikit-learn for both `auto` and `sklearn`. It fits
  subject-level normalization statistics inside each outer training fold.
- **Base decoding.** `neureptrace mne-time-decode-base` supports the MNE
  backend, pseudo-label self-training and domain-adversarial neural networks
  (DANN). The default `auto` selects MNE's `SlidingEstimator` for ordinary
  same-time decoding and scikit-learn for target adaptation. Use
  `--normalization none` to avoid fitting subject-wide statistics before
  splitting. Both adaptation methods use held-out target features, which
  changes the transfer protocol.
- **Probability ensemble.** Use `neureptrace mne-time-decode-ensemble`
  with `--decoder logistic-svm-ensemble` for calibrated logistic and
  linear-SVM probabilities on matched folds. A single decoder uses the
  same fold-local implementation as the default command.

## Reusable table APIs

- `neureptrace.metrics` for calibration/probabilistic scoring metrics, pre/post window comparisons, and confusion-table summaries. Probability-matrix helpers include input validation, Brier score, expected calibration error, reliability bins, categorical negative log-likelihood, and top-k accuracy. `neureptrace.metrics.weighted` adds weighted variants for subject-, run-, or class-balanced aggregation.
- `neureptrace.decoding.alignment_window` for applying projections fitted on one M/EEG feature window to matching-channel features from another window.
- `neureptrace.continuous_stimulus_scan` for training an event-locked decoder on one raw run, scanning a held-out raw run, exporting long-stream class probabilities, and scoring detected events.
- `neureptrace.stimulus_detection` for detecting zero, one, or many stimulus events in long probability streams and evaluating them against annotation tables.
- `neureptrace.results` for time-decoding aggregation, participant/window result tables, and peak-window diagnostics.
- `neureptrace.temporal_smoothing` for converting held-out probability traces into sticky forward-backward temporal posterior observations and corresponding fold/time metrics.
