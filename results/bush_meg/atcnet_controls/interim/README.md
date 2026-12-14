# Interim ATCNet controls

This snapshot preserves the 13 complete protocol/model combinations from run [49211317051](https://github.com/IPS-Stuttgart/NeuRepTrace/actions/runs/49211317051), attempt 1, at code commit `5ec825f012c43cb6cd8fe2d0e456e3195d63a30a`. Each combination covers all 23 participants. The aggregate files were downloaded from artifact `16727275197` and their archive SHA-256 was verified against GitHub's metadata. See [provenance.json](provenance.json).

The job received a runner shutdown signal at 07:34:44 UTC on December 14, 2026 while fitting the raw logistic control. No raw-input comparison is complete in this snapshot. The same-commit job was restarted as attempt 2 so the fingerprinted private score cache can be reused. No solver, split, label, model or selection setting was changed for this recovery.

## Findings

The complete tables and descriptive paired intervals are in [report.md](report.md), with exact values in [summary.csv](summary.csv).

- Within-participant ATCNet improves from 44.26% at 20 epochs to 55.65% at 40 and 58.15% at 80. The original DCT logistic baseline reaches 57.25%, and tuned whitened DCT reaches 57.40%. Additional training closes the original deficit. It does not establish a reliable accuracy advantage over the original baseline: the paired difference at 80 epochs is +0.91 percentage points, with descriptive 95% interval [-1.00, +2.99], and 11 wins, 1 tie and 11 losses.
- Across participants, seed-13 ATCNet reaches 17.00%. Tuned channel-scaled DCT logistic reaches 13.98%, and tuned whitened DCT reaches 13.44%, compared with 11.59% for the frozen original baseline. The leading completed linear control reduces the gap to 3.02 percentage points. The exact raw-input linear control remains necessary before assigning that remaining gap to architecture.
- Shuffled-label ATCNet reaches 5.95%, and matched prestimulus ATCNet reaches 6.13%, against 6.25% chance. These are useful diagnostic controls, with only one label permutation.
- The within-participant ATCNet result here uses seed 13. It must not be mixed with the preceding three-seed average of 45.11% at 20 epochs. Likewise, the paired P1 reference is 17.00%, rather than the three-seed 17.28%.

## Next comparisons

Finish the planned raw-input logistic comparison. Then extend the training-only regularization search where the present grid hits an endpoint. [regularization.csv](regularization.csv) records the relevant counts. Channel-scaled DCT chooses the lower endpoint C=0.001 in 21/23 P1 folds and 20/23 P4 folds. Whitened DCT chooses the upper endpoint C=1 in 15/23 P4 folds. Those are reasons to test a wider grid, not evidence that a wider grid will improve held-out accuracy.

The next neural confirmation should repeat the training-budget comparison across the other seeds and choose any training-duration rule within training data. Additional held-out acquisition segments would test segment sensitivity. All current follow-ups are exploratory, P1 source sets overlap, and the pilot subjects remain among the sources for nonpilot targets. Decoding exported stimulus codes does not establish photograph identity across people.
