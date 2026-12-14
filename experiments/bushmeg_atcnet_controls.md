# BUSH-MEG ATCNet controls

The completed 23-participant comparison found 17.28% source-only balanced
accuracy for ATCNet, compared with 11.59% for the paper's DCT logistic pipeline.
CTNet reached 16.25% and EEGNeX reached 14.02%. These averages use three
training seeds. Within participants, logistic regression reached 57.25%,
compared with 45.11%, 44.22% and 29.50% for the three neural models.

The [complete run](https://github.com/IPS-Stuttgart/NeuRepTrace/actions/runs/49135409737)
finished successfully. Its verified aggregate files are stored in
[results/bush_meg/neural_23](../results/bush_meg/neural_23/).
The architecture comparison also changed the feature representation,
scaling and optimization. This follow-up tests those differences and
two acquisition controls around the leading model.

## Fixed design

Use the same 23 people, 16 stimulus codes, 273 channels, 600 Hz recordings and
144 held-out trials per participant. The nominal response interval is 38–330 ms,
containing 176 samples. P1 uses all 15,840 trials from the other 22 people.
P4 uses the target's 576 trials outside the held-out segment.

| Control | Protocols | Purpose |
| --- | --- | --- |
| Raw logistic, neural channel scaler | P1 and P4 | Match the neural input samples and scaling |
| DCT logistic, neural channel scaler | P1 and P4 | Separate temporal representation from scaling |
| DCT logistic, baseline whitener and RMS | P1 and P4 | Check regularization of the original pipeline |
| ATCNet, independently permuted acquisition blocks | P1 | Test the network with recording structure preserved |
| ATCNet, matched prestimulus window | P1 | Check for predictive information before stimulus onset |
| ATCNet at epochs 20, 40 and 80 | P4 | Diagnose the effect of training duration |

The three linear controls select C from 0.001, 0.01, 0.1 and 1 using inner
validation log loss. Training weights remain class balanced and sum to 128.
P1 rotates two source participants into inner validation and trains on the
other 20. The final model refits all 22 sources. P4 uses the first non-test
segment for inner validation and refits the four non-test segments.
The held-out target segment is never used to select C.

Linear fits use L-BFGS with tolerance 1e-6 and an iteration limit of 20,000.
An unconverged fit remains an error. The initial workflow
[stopped at its 2,000-iteration limit](https://github.com/IPS-Stuttgart/NeuRepTrace/actions/runs/49209767919)
before completing a control across all participants. The recovery raises only
that numerical limit. It preserves the objective, grid, tolerance and splits,
and uses a new private cache while leaving the first cache intact.
The whitened inputs retain the original float32 feature rounding, then are
promoted to float64 for optimization, as the other linear inputs already are.

All new neural fits use seed 13, batch size 64, AdamW, learning rate 0.001
and weight decay 0.0001. The nuisance controls use 20 epochs. The budget
comparison uses one training trajectory with all three checkpoints reported.

Labels are permuted independently inside each consecutive block of 16 trials,
after verifying that each block contains every stimulus code once. The permutation
seed is 20261214. This is a diagnostic control with one permutation.
The prestimulus input mirrors the exact response sample times across zero,
without an additional temporal filter.

## References and output

The workflow checks data fingerprints against the complete previous run and
reuses its scalar hit counts and losses. ATCNet reference rows use seed 13
for pairing with these single-seed controls. DCT reference rows are deterministic.

Results average people equally and also show the 20 participants outside the
pilot. Bootstrap intervals describe paired participant differences. P1 training
sets overlap, and this analysis follows selection on the completed results,
so these intervals do not establish an independent confirmatory test.
The pilot people remain P1 sources for other targets.

Only group summaries are uploaded. Signals, labels, splits and fitted models
stay on the analysis host. Atomic local score checkpoints allow failed jobs to
resume without repeating completed fits. The temporary input windows and
environment are deleted at job completion.

Independent phases continue after a failed fit and publish only complete
23-participant comparisons. The final completeness check still fails unless
all 345 planned scalar records are present.

The code uses Braindecode and scikit-learn. The workflow pins the same package
versions used in the preceding experiment. Experiments and reports remain on
the `experiment/bushmeg-atcnet-controls` branch.
