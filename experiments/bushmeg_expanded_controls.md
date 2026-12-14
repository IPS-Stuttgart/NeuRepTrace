# Expanded BUSH-MEG controls

## Motivation and completed evidence

The [complete matched controls](../results/bush_meg/atcnet_controls/report.md)
finished all 345 planned scalar score records. With seed 13, source-only ATCNet
reached 17.00% balanced accuracy. Matched raw logistic reached 13.59%, tuned
channel-scaled DCT logistic 13.98%, and tuned whitened DCT logistic 13.44%.
Raw logistic selected the strongest tested penalty in 21 of 23 source-only
folds and 17 of 23 within-participant folds. The DCT channel-scaling control
selected that endpoint in 21 and 20 folds respectively. The within-participant
whitened control selected the opposite endpoint, C=1, in 15 folds.

Within participants, ATCNet increased from 44.26% at 20 epochs to 55.65% at 40
and 58.15% at 80, compared with 57.40% for tuned whitened DCT. These observations
motivate a broader penalty search and a repeat of the training-duration analysis
across seeds and acquisition segments. This remains an exploratory robustness
analysis following the earlier results.

## Fixed design

All comparisons retain the 23 participants, 16 exported stimulus codes, 273
channels and the same 176 response samples at 600 Hz. P1 uses the 15,840 trials
from the other 22 people. P4 uses 576 training trials from the target person.
Every outer evaluation segment contains 144 trials, with nine trials per code.

| Part | Segments | Models and selection |
| --- | --- | --- |
| P1 | Original frozen segment | Raw, channel-scaled DCT and whitened DCT logistic; C selected on two source participants |
| P4 linear | Original plus one fixed alternative | The same three linear pipelines; C selected on an inner acquisition segment |
| P4 neural | The same two segments | ATCNet seeds 13, 29 and 47; report epochs 20, 40, 80 and the epoch selected by inner validation loss |

The alternative is the first chronological acquisition segment outside each
participant's original test segment. It is fixed without consulting scores.
Its 576 training rows use a deterministic permutation with seed
20261214 + participant number. The original training order is preserved for
the frozen segment. Both segments are reported individually and their results
are averaged within participants for a combined P4 view.

These are two outer splits of the same recordings. Their training data overlap,
and the alternative segment previously appeared in training or validation.
They assess sensitivity to the acquisition segment and do not create an
independent confirmation cohort.

### Linear tuning

P1 tests C in `{1e-5, 1e-4, 0.001, 0.01, 0.1, 1}`. The previous P1 controls
never selected the upper endpoint, so only the unresolved lower end is expanded.
P4 tests those six values plus `{10, 100}`, covering both observed endpoint
problems. These grids are fixed by protocol before the new experiment runs.

Use the existing inner splits: P1 validates on the next two source participants
in cyclic order and trains on the other 20. P4 validates on the first non-test
segment and trains on the remaining three. Select minimum validation log loss;
exact ties choose the smaller C. Refit a fresh model on all allowed outer
training trials. The outer test labels do not enter this choice.

Retain the original transformations, total balanced training weight 128,
L-BFGS tolerance 1e-6 and 20,000-iteration cap. Convergence warnings remain
errors. Every candidate now starts fresh. This preserves the objective and
makes an interrupted grid numerically equivalent to an uninterrupted grid,
without saving fitted models. Each completed C's validation loss is atomically
checkpointed on the host. A restart can skip those candidates.

### Neural duration selection

Use Braindecode's ATCNet factory and the existing AdamW settings, learning rate
0.001, weight decay 0.0001 and batch size 64. Each inner trajectory trains on
432 trials with a scaler fitted only there, and evaluates the three fixed
checkpoints on 144 validation trials. Choose minimum validation log loss;
exact ties choose the earlier epoch.

Start a fresh outer trajectory with the same seed and fit its scaler on all
576 allowed training trials. Report all three fixed checkpoints and the
training-selected checkpoint on the 144 outer test trials. Test accuracy does
not determine training duration. Save inner and outer scalar bundles only
after each complete trajectory, preventing partial reruns from mixing
checkpoint scores from different trajectories.

## Reporting and execution

The final grid contains **851 scalar score records**: 92 frozen references,
207 expanded linear fits, and 552 neural outcomes from 138 outer trajectories.
The 138 inner neural trajectories select duration. Each outer trajectory supplies
four outcomes, including the selected checkpoint.

For neural summaries, average seeds within a participant, then acquisition
segments where applicable, then participants equally. Reports include all 23
people and the 20 outside the original pilot. P1 comparisons retain both frozen
references. P4 pairs every method with the expanded whitened DCT baseline on
exactly the same segment or segment average. Accuracy and log-loss differences
receive descriptive participant bootstrap intervals. Incomplete participant,
seed or segment blocks are omitted. Selection-count tables show endpoint and
epoch choices with their denominators.

Only cohort summaries and provenance are uploaded. Signals, labels, splits and
individual scores stay on the analysis host. The private cache is keyed by
input values, fitting code, pinned software versions and the fixed design.
Documentation or report-only commits do not invalidate fit checkpoints.

The workflow separates the software environment from temporary arrays. It keeps
executable packages on the runner filesystem and selects array storage from that
filesystem, the existing data disk, or `/dev/shm`. The latter stores only arrays,
never executable packages. Preparation still requires 24 GiB available memory
and 20 GiB array-filesystem space. A shared environment/array filesystem must
have 32 GiB free before installation; a separate environment needs 6 GiB.
Each private temporary directory carries a per-run cleanup marker. The first
launch passed all 71 tests, and startup checks exposed insufficient space on the runner's
filesystem. Storage selection addresses that limit without changing fits or
relaxing the array-space and memory requirements. It uses one raw-logistic worker, at most two
DCT workers and at most two GPUs with sufficient free memory. Worker process
groups are stopped when the parent is interrupted. Independent phases continue
after a failed fit, but the final gate requires all 851 records.

The shared workflow concurrency group serializes this run with the preceding
controls. The branch is `experiment/bushmeg-expanded-controls`. CPU tests cover
selection independence, resume behavior, split disjointness and aggregation;
the real-data workflow still requires the trusted host's private data cache.

The prior single-permutation and prestimulus controls are diagnostic. No part
of this follow-up establishes photograph identity across participants or changes
the interpretation from exported stimulus-code decoding.

## December 14 recovery (function-evaluation budget)

Run 49298513708 completed 821/851 records and 34/37 blocks; all raw,
whitened-DCT and neural blocks are complete. One channel-scaled DCT worker
stopped after 14,578 iterations because SciPy's L-BFGS-B function/gradient
evaluation limit was exhausted (not the 20,000-iteration cap). The final
completeness check correctly failed, with 30 channel-scaled DCT scores missing.

The recovery workflow retains the existing private cache and all converged
candidate/outer checkpoints. Only the channel-scaled DCT step and its workers
load a scoped retry helper: if the original fit returns the exact evaluation
budget stop, restart from its original initialization with maxfun=100,000.
The objective, fresh initialization, 20,000-iteration cap, tolerance 1e-6,
other solver options, warning-as-error handling, grids, inputs and splits are
unchanged. Successful original fits are returned unmodified. Other optimizer
failures are not intercepted. The fitting-code fingerprint is deliberately
unchanged because completed checkpoints are from identical successful fits;
the recovery helper and workflow commit are separately recorded in the final
public provenance. Resource gates and final completeness checks are unchanged.
