# From decoder probabilities to evidence

The question is how much a decoder helps predict an unseen trial's label,
relative to a specified reference, and how that advantage changes over time.
`neureptrace evidence` accepts canonical out-of-fold probabilities from
classical decoders, [Braindecode networks](neural-decoders.md) and foundation
probes. It also runs [blocked label permutations with full refitting](evidence-refits.md).
The focused command is `neureptrace-evidence`.

## Start with a controlled example

From a checkout with the standard installation, run the following simulation.

```bash
python examples/representation_evidence.py --permutations 9
python examples/representation_evidence.py --permutations 9 \
    --condition-on-hand --output-dir results/conditional
```

Four simulated participants perform four movements. The first sensor
distinguishes the hand in both windows. The second distinguishes the finger
only in the later window. A leave-one-subject-out logistic decoder trains
on the other three participants. Inspect the time courses
and late-minus-early effects in `report.md`. Expect positive hand gain in
both windows and substantial conditional finger gain only in the second.

The first test shuffles the movement labels within each participant. The
second preserves the hand and randomizes the finger within each hand.
Only the latter preserves the hand signal in the null. With nine refits,
the minimum Monte Carlo p-value is 0.1. These runs check the workflow.
Plan the actual number of refits and hypothesis family ahead of analysis.
The [hand-only negative control](examples.md#hand-and-finger-information)
keeps the same four labels while removing the finger signal.

## Score existing forecasts

Use the first simulation's output for a descriptive comparison of total
gain. For your own data, substitute the path to a matching
[`neural-decode` export](getting-started.md#use-your-own-meeg-epochs).

```bash
neureptrace evidence --observations results/representation_evidence/observations.csv \
    --window early 0.10 0.20 --window late 0.20 0.30 \
    --contrast late early --plot --output-dir results/evidence
```

Use bins short enough to fit inside the planned windows. With no
`--window`, each recorded test time is an endpoint. Named windows use all
test bins whose **entire recorded sample support** falls within the closed
bounds in seconds. A bin centered in baseline but extending into the
response is excluded from baseline. Windows are equally weighted means of
bin scores, so dense regions of an irregular grid have more influence.
Filtering or preprocessing may draw on samples beyond these recorded
bounds. Inspect their temporal support separately.

Each trial has equal weight within its participant and bin. Each
participant has equal weight in the group mean, regardless of trial count.
The paired contrast subtracts the early window from the late one **within
each participant**. Test this difference directly when asking about a
change. Different significance decisions in two windows do not test a
difference. The separate test bins remain descriptive when windows are
requested unless `--include-times` explicitly adds them to the family.

### Choose the comparison before inspecting the scores

For observed class `y`, the gain in bits per forecast is
`log2(p[y]) - log2(q[y])`. The sign is positive when the decoder assigns
more probability than the reference to the true class. This is a difference
of [logarithmic scores](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf).
A negative value records a forecasting cost. These values do not estimate
a Bayes factor, posterior probability of a brain state or mutual information.
Never multiply forecasts from overlapping time bins as independent evidence.

| Choice | Interpretation |
| --- | --- |
| Default uniform | Gain over equal class probabilities. A majority-class predictor can earn positive gain. |
| `--prior 0.7 0.3` | Gain over an externally specified class distribution in column order. Never estimate it from test labels. |
| `--reference-csv task.csv` | Gain over one matched, held-out task-only forecast per trial and bin. Use the same class order and split. |
| `--reference-decoder logistic` | Paired gain over a single condition from the same table. During refits this comparator is retrained on each draw. |

For a task-prior analysis compare a **task plus neural** predictor with a
**task only** predictor. Give both the same allowed task covariates and
held-out splits. A neural-only comparison against a task-only predictor
answers which is more predictive, without isolating incremental neural
information. Construct any learned reference using training data only. If
its forecast is time independent, emit the same prediction for every
matched bin. An external prediction file cannot be held fixed during
refits. Use a custom [refit callback](evidence-refits.md) that retrains
both pipelines and returns both conditions, with `reference_decoder` set
to the comparator. Block on task strata when required by the null.

Before scoring, probabilities below `--floor` (default `1e-12`) are raised
to the floor and each vector is renormalized. The reference receives the
same treatment. The manifest records how many entries changed. Inspect
sensitivity to this choice if confident errors dominate. The descriptive
Brier gain uses the reference loss minus the model loss, summed over classes.

### Distinguish coarse from fine content

With four classes named LI, LM, RI and RM, add the following option to
group fingers by hand.

```bash
--class-groups '{"LI":"left","LM":"left","RI":"right","RM":"right"}'
```

For the true class's group G, sum probabilities of all its members.
The total log gain splits exactly into two terms.

- **Between** equals `log2(p[G] / q[G])`. How well does the decoder identify the hand?
- **Within** equals `log2((p[y] / p[G]) / (q[y] / q[G]))`. How well does it distinguish fingers conditional on the hand?

The within term uses the true hand only at scoring time. A singleton group
contributes zero within-group gain. These are dependent components derived
from the same predictions. Grouping must be prespecified and cover every
class. Grouping a score alone does not change the randomization. To test
fine information while retaining real coarse structure, include the coarse
group as a metadata column and use it as an exchangeability block, provided
the design permits shuffling within it.

## What warrants a test?

| Design | Procedure |
| --- | --- |
| Only prediction files or uncertain independence | Default descriptive analysis. It produces no p-values. |
| Independent participants and jointly sign-symmetric differences under the null | Opt in with `--method sign_flip --alternative two-sided`. The same sign applies to all effects for one person. |
| Exchangeable trial assignments within known blocks | Use `--refit-config study.yml --permutations 999 --block-column run` in place of `--observations`. Refits repeat training and calibration. |
| Independent participants sampled from a population | Optional `--bootstrap 5000` for approximate pointwise and simultaneous intervals. |

Known shared-source split IDs (`loso`, `p1`, `p2`, `p2-full`, `p3`) disable
participant sign flips and bootstraps. Check the independence assumption
yourself for other IDs. Held-out gains need not be symmetric under no
signal. A refit tests the specified exchangeability null conditional on
the sample. For a contrast, this is **not** a general equal-performance
test when both windows or both models are informative. A small refit
p-value can coexist with a negative score relative to the reference.

All submitted conditions, times or windows, components and contrasts enter
one maximum-statistic family. The alternative defaults to greater. Fix it,
the family, reference, model selection rule and preprocessing in advance.
A new analysis chosen after inspecting the first results is outside this
correction. See [statistical assumptions and p-values](evidence-statistics.md)
for the complete-null guarantee, partial-null limitations, exact enumeration,
Monte Carlo resolution and bootstrap interpretation.

## Required inputs and audit trail

Use the canonical probability schema with a real `subject`, `sample_index`,
`fold`, `true_label`, and a consistent ordered mapping from `class_0`, ...
to `prob_class_0`, ... . Retain `session` if trial indices repeat across
sessions. Include the actual preprocessing and fit identifiers. There must
be one prediction per participant, session, trial, test time and condition.
All conditions must cover the same labeled trials, held-out folds and test
bins. Repeated seeds, model modes and emission settings are separate
endpoints. Full train-by-test matrices need a prespecified slice with one
training time per test time. This workflow targets discrete trials.

A complete table cannot certify absence of leakage. Audit splitting before
windowing, shared stimuli and sessions, feature fitting, hyperparameter
selection, calibration, preprocessing support, nuisance signals, and
foundation-model pretraining overlap. Include negative controls appropriate
to the task. The same caveat applies to fitted persistence and peak timing
in exploratory state models. Predictability alone cannot identify replay,
a causal neural source or a precise onset.

| Output | Contents |
| --- | --- |
| `report.md` | Interpretation, design limitations and first 50 endpoints in design order |
| `endpoints.csv` | All mean effects, counts, omit-one-participant ranges, optional tests and intervals |
| `subject_effects.csv` | Each participant's contribution keyed by endpoint ID |
| `timecourse.csv` | Per-participant bin scores, both absolute log losses and Brier improvement |
| `manifest.json` | Input hashes, conditions, class counts, reference, support, clipping, resampling and assignment details |
| `observations.csv` | Observed held-out forecasts for refit runs |
| `timecourse-*.png` | Optional descriptive plots with `--plot` |

Omit-one ranges remove one fixed participant score at a time. They do
not refit models or give confidence limits. Archive the original dataset
version, config, model revision, code commit and environment as well as
these outputs. Keep participant-level files in an appropriate location.
In Python, `neureptrace.evidence.analyze_evidence` returns the three tables
and manifest in an `EvidenceResult` with a `write` method.
