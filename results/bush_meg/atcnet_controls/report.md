## BUSH-MEG ATCNet controls (final)

Completed 15 of 15 protocol and model combinations across all 23 participants. Incomplete combinations are omitted from both cohorts.

P1 trains on the other 22 participants. P4 trains on 576 target trials outside the held-out segment. Every method scores the same 144 trials per target, with nine trials for each of 16 exported stimulus codes. Chance accuracy is 6.25%.

The frozen ATCNet reference uses seed 13 and 20 epochs. It differs from the earlier three-seed mean. The frozen DCT logistic reference is deterministic. Neural controls also use seed 13, and linear controls select regularization using training data only.

### All 23 participants

| Protocol | Model | Balanced accuracy | Δ vs DCT pp [95% interval] | Δ vs ATCNet pp [95% interval] | Wins / ties / losses vs ATCNet | Log loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| P1 | dct-reference | 11.59% | +0.00 [+0.00, +0.00] | -5.40 [-7.22, -3.59] | 1 / 2 / 20 | 4.488 |
| P1 | atcnet-reference | 17.00% | +5.40 [+3.59, +7.22] | +0.00 [+0.00, +0.00] | 0 / 23 / 0 | 2.624 |
| P1 | logistic-raw | 13.59% | +1.99 [+1.00, +3.11] | -3.41 [-4.98, -1.84] | 3 / 2 / 18 | 2.691 |
| P1 | logistic-dct | 13.98% | +2.39 [+1.33, +3.50] | -3.02 [-4.47, -1.48] | 3 / 1 / 19 | 2.678 |
| P1 | logistic-dct-white | 13.44% | +1.84 [+0.72, +2.99] | -3.56 [-4.92, -2.23] | 3 / 1 / 19 | 2.679 |
| P1 | atcnet-shuffle | 5.95% | -5.65 [-7.40, -4.02] | -11.05 [-13.53, -8.51] | 1 / 1 / 21 | 2.805 |
| P1 | atcnet-prestim | 6.13% | -5.46 [-7.07, -4.14] | -10.87 [-13.16, -8.79] | 0 / 0 / 23 | 2.805 |
| P4 | dct-reference | 57.25% | +0.00 [+0.00, +0.00] | +12.98 [+10.42, +15.61] | 23 / 0 / 0 | 1.579 |
| P4 | atcnet-reference | 44.26% | -12.98 [-15.61, -10.42] | +0.00 [+0.00, +0.00] | 0 / 23 / 0 | 1.994 |
| P4 | logistic-raw | 31.61% | -25.63 [-29.47, -21.53] | -12.65 [-15.94, -9.30] | 2 / 0 / 21 | 2.212 |
| P4 | logistic-dct | 36.32% | -20.92 [-24.15, -17.48] | -7.94 [-10.60, -5.34] | 2 / 0 / 21 | 2.137 |
| P4 | logistic-dct-white | 57.40% | +0.15 [-0.15, +0.51] | +13.13 [+10.57, +15.73] | 23 / 0 / 0 | 1.526 |
| P4 | atcnet-20 | 44.26% | -12.98 [-15.61, -10.42] | +0.00 [+0.00, +0.00] | 0 / 23 / 0 | 1.994 |
| P4 | atcnet-40 | 55.65% | -1.60 [-3.71, +0.45] | +11.38 [+9.24, +13.41] | 23 / 0 / 0 | 1.587 |
| P4 | atcnet-80 | 58.15% | +0.91 [-1.00, +2.99] | +13.89 [+11.02, +16.67] | 22 / 0 / 1 | 1.413 |

Training loss at the fixed within-participant checkpoints

| Model | Mean training loss |
| --- | ---: |
| atcnet-20 | 1.7455 |
| atcnet-40 | 1.0008 |
| atcnet-80 | 0.3860 |

### 20 participants outside the pilot

| Protocol | Model | Balanced accuracy | Δ vs DCT pp [95% interval] | Δ vs ATCNet pp [95% interval] | Wins / ties / losses vs ATCNet | Log loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| P1 | dct-reference | 11.84% | +0.00 [+0.00, +0.00] | -4.97 [-6.91, -3.02] | 1 / 2 / 17 | 4.483 |
| P1 | atcnet-reference | 16.81% | +4.97 [+3.02, +6.91] | +0.00 [+0.00, +0.00] | 0 / 20 / 0 | 2.627 |
| P1 | logistic-raw | 13.68% | +1.84 [+0.73, +3.09] | -3.12 [-4.76, -1.49] | 3 / 2 / 15 | 2.690 |
| P1 | logistic-dct | 13.92% | +2.08 [+0.94, +3.33] | -2.88 [-4.51, -1.18] | 3 / 1 / 16 | 2.687 |
| P1 | logistic-dct-white | 13.33% | +1.49 [+0.28, +2.71] | -3.47 [-4.90, -2.08] | 2 / 1 / 17 | 2.675 |
| P1 | atcnet-shuffle | 5.76% | -6.08 [-7.95, -4.27] | -11.04 [-13.68, -8.30] | 1 / 1 / 18 | 2.805 |
| P1 | atcnet-prestim | 6.22% | -5.62 [-7.43, -4.10] | -10.59 [-13.06, -8.30] | 0 / 0 / 20 | 2.808 |
| P4 | dct-reference | 56.63% | +0.00 [+0.00, +0.00] | +13.40 [+10.80, +15.97] | 20 / 0 / 0 | 1.616 |
| P4 | atcnet-reference | 43.23% | -13.40 [-15.97, -10.80] | +0.00 [+0.00, +0.00] | 0 / 20 / 0 | 2.020 |
| P4 | logistic-raw | 31.46% | -25.17 [-29.51, -20.45] | -11.77 [-15.38, -7.95] | 2 / 0 / 18 | 2.235 |
| P4 | logistic-dct | 35.87% | -20.76 [-24.38, -16.80] | -7.36 [-10.21, -4.51] | 2 / 0 / 18 | 2.168 |
| P4 | logistic-dct-white | 56.81% | +0.17 [-0.21, +0.62] | +13.58 [+11.01, +16.15] | 20 / 0 / 0 | 1.541 |
| P4 | atcnet-20 | 43.23% | -13.40 [-15.97, -10.80] | +0.00 [+0.00, +0.00] | 0 / 20 / 0 | 2.020 |
| P4 | atcnet-40 | 54.37% | -2.26 [-4.34, -0.28] | +11.15 [+8.78, +13.47] | 20 / 0 / 0 | 1.622 |
| P4 | atcnet-80 | 57.29% | +0.66 [-1.28, +2.78] | +14.06 [+10.73, +17.22] | 19 / 0 / 1 | 1.459 |

Training loss at the fixed within-participant checkpoints

| Model | Mean training loss |
| --- | ---: |
| atcnet-20 | 1.7644 |
| atcnet-40 | 1.0158 |
| atcnet-80 | 0.3918 |

Differences are paired by participant and use percentage points for accuracy. Each participant contributes equally. The 95% intervals use 10,000 paired participant bootstrap draws and are descriptive because P1 training sets overlap. The CSV also reports paired log-loss differences and wins, ties and losses against each reference. Lower log loss is better, and uniform probabilities give 2.773.

The raw logistic control receives the neural response samples with the same training-only channel scaling. The DCT logistic control applies that channel scaling to the DCT coefficients. The whitened DCT control retains baseline covariance whitening. Each selects C from 0.001, 0.01, 0.1 and 1 using inner training splits. The regularization CSV reports counts without identifying participants.

The shuffle control independently permutes source labels within each complete 16-trial mini-block. This single permutation is a diagnostic control and does not provide a formal permutation p-value. The prestimulus control uses the mirrored negative-time window with the same sample count and no additional temporal filtering.

These follow-ups are exploratory. Fixed 20, 40 and 80 epoch checkpoints describe training-budget sensitivity. No checkpoint is selected using test performance. The pilot informed model selection. The 20 additional targets still include pilot participants among their P1 sources. Each target contributes one evaluation segment. Decoding exported stimulus codes does not establish cross-person photograph identity.
