# Expanded BUSH-MEG controls (final)

Validated 851 of 851 scalar score records. Completed 37 of 37 protocol, segment, model and seed blocks across all 23 participants.

A model enters the tables only after every required participant, seed and segment is complete. This rule also applies to the nonpilot cohort and the per-seed CSV. Missing reference comparisons remain pending.

P1 trains on the other 22 participants. P4 trains on 576 target trials outside each evaluation segment. Each segment contains 144 evaluation trials, with nine trials for each of 16 exported stimulus codes. Chance accuracy is 6.25%.

Neural means average seeds 13, 29 and 47 within each participant. The combined P4 view then averages the two segments within that participant. Participants contribute equally. Frozen ATCNet reference rows use seed 13 only, and the original DCT reference is deterministic.

## Checkpoint progress

| Protocol | Segment | Model | Saved records / planned |
| --- | --- | --- | ---: |
| P1 | frozen | dct-reference | 23 / 23 |
| P1 | frozen | atcnet-reference | 23 / 23 |
| P1 | frozen | logistic-dct-wide | 23 / 23 |
| P1 | frozen | logistic-dct-white-wide | 23 / 23 |
| P1 | frozen | logistic-raw-wide | 23 / 23 |
| P4 | frozen | dct-reference | 23 / 23 |
| P4 | frozen | atcnet-reference | 23 / 23 |
| P4 | frozen | logistic-dct-wide | 23 / 23 |
| P4 | frozen | logistic-dct-white-wide | 23 / 23 |
| P4 | frozen | logistic-raw-wide | 23 / 23 |
| P4 | frozen | atcnet-20 | 69 / 69 |
| P4 | frozen | atcnet-40 | 69 / 69 |
| P4 | frozen | atcnet-80 | 69 / 69 |
| P4 | frozen | atcnet-selected | 69 / 69 |
| P4 | alternate | logistic-dct-wide | 23 / 23 |
| P4 | alternate | logistic-dct-white-wide | 23 / 23 |
| P4 | alternate | logistic-raw-wide | 23 / 23 |
| P4 | alternate | atcnet-20 | 69 / 69 |
| P4 | alternate | atcnet-40 | 69 / 69 |
| P4 | alternate | atcnet-80 | 69 / 69 |
| P4 | alternate | atcnet-selected | 69 / 69 |

## All 23 participants

### P1, frozen

| Model | Balanced accuracy | Δ vs original DCT pp [95% interval] | Δ vs ATCNet pp [95% interval] | Wins / ties / losses vs ATCNet | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| dct-reference | 11.59% | +0.00 [+0.00, +0.00] | -5.40 [-7.22, -3.59] | 1 / 2 / 20 | 4.488 |
| atcnet-reference | 17.00% | +5.40 [+3.59, +7.22] | +0.00 [+0.00, +0.00] | 0 / 23 / 0 | 2.624 |
| logistic-dct-wide | 14.07% | +2.48 [+1.33, +3.68] | -2.93 [-4.44, -1.33] | 3 / 1 / 19 | 2.688 |
| logistic-dct-white-wide | 13.44% | +1.84 [+0.72, +2.99] | -3.56 [-4.92, -2.23] | 3 / 1 / 19 | 2.679 |
| logistic-raw-wide | 13.59% | +1.99 [+1.00, +3.11] | -3.41 [-4.98, -1.84] | 3 / 2 / 18 | 2.691 |

### P4, frozen

| Model | Balanced accuracy | Δ vs wide whitened DCT pp [95% interval] | Wins / ties / losses vs wide whitened DCT | Log loss |
| --- | ---: | ---: | ---: | ---: |
| dct-reference | 57.25% | -0.09 [-0.45, +0.21] | 6 / 11 / 6 | 1.579 |
| atcnet-reference | 44.26% | -13.07 [-15.70, -10.54] | 0 / 0 / 23 | 1.994 |
| logistic-dct-wide | 35.42% | -21.92 [-25.18, -18.63] | 0 / 0 / 23 | 2.101 |
| logistic-dct-white-wide | 57.34% | +0.00 [+0.00, +0.00] | 0 / 23 / 0 | 1.491 |
| logistic-raw-wide | 31.01% | -26.33 [-29.98, -22.52] | 0 / 0 / 23 | 2.197 |
| atcnet-20 | 45.07% | -12.27 [-14.58, -10.07] | 0 / 0 / 23 | 1.979 |
| atcnet-40 | 55.45% | -1.88 [-3.35, -0.36] | 7 / 0 / 16 | 1.578 |
| atcnet-80 | 58.31% | +0.98 [-0.85, +2.83] | 14 / 0 / 9 | 1.403 |
| atcnet-selected | 57.84% | +0.50 [-1.51, +2.49] | 13 / 0 / 10 | 1.401 |

### P4, alternate

| Model | Balanced accuracy | Δ vs wide whitened DCT pp [95% interval] | Wins / ties / losses vs wide whitened DCT | Log loss |
| --- | ---: | ---: | ---: | ---: |
| logistic-dct-wide | 34.84% | -18.84 [-22.31, -15.49] | 0 / 0 / 23 | 2.091 |
| logistic-dct-white-wide | 53.68% | +0.00 [+0.00, +0.00] | 0 / 23 / 0 | 1.576 |
| logistic-raw-wide | 31.88% | -21.80 [-25.63, -18.03] | 0 / 0 / 23 | 2.188 |
| atcnet-20 | 45.18% | -8.50 [-11.45, -5.42] | 4 / 0 / 19 | 1.982 |
| atcnet-40 | 54.83% | +1.15 [-1.62, +3.92] | 11 / 0 / 12 | 1.579 |
| atcnet-80 | 57.49% | +3.80 [+1.13, +6.54] | 16 / 0 / 7 | 1.427 |
| atcnet-selected | 56.98% | +3.30 [+0.32, +6.27] | 16 / 0 / 7 | 1.420 |

### P4, both

| Model | Balanced accuracy | Δ vs wide whitened DCT pp [95% interval] | Wins / ties / losses vs wide whitened DCT | Log loss |
| --- | ---: | ---: | ---: | ---: |
| logistic-dct-wide | 35.13% | -20.38 [-23.48, -17.36] | 0 / 0 / 23 | 2.096 |
| logistic-dct-white-wide | 55.51% | +0.00 [+0.00, +0.00] | 0 / 23 / 0 | 1.534 |
| logistic-raw-wide | 31.45% | -24.06 [-27.48, -20.61] | 0 / 0 / 23 | 2.193 |
| atcnet-20 | 45.12% | -10.39 [-12.71, -8.04] | 2 / 0 / 21 | 1.981 |
| atcnet-40 | 55.14% | -0.37 [-2.28, +1.55] | 9 / 0 / 14 | 1.578 |
| atcnet-80 | 57.90% | +2.39 [+0.34, +4.52] | 15 / 0 / 8 | 1.415 |
| atcnet-selected | 57.41% | +1.90 [-0.41, +4.19] | 15 / 0 / 8 | 1.410 |

## 20 participants outside the pilot

### P1, frozen

| Model | Balanced accuracy | Δ vs original DCT pp [95% interval] | Δ vs ATCNet pp [95% interval] | Wins / ties / losses vs ATCNet | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| dct-reference | 11.84% | +0.00 [+0.00, +0.00] | -4.97 [-6.91, -3.02] | 1 / 2 / 17 | 4.483 |
| atcnet-reference | 16.81% | +4.97 [+3.02, +6.91] | +0.00 [+0.00, +0.00] | 0 / 20 / 0 | 2.627 |
| logistic-dct-wide | 14.03% | +2.19 [+0.94, +3.54] | -2.78 [-4.44, -1.01] | 3 / 1 / 16 | 2.699 |
| logistic-dct-white-wide | 13.33% | +1.49 [+0.28, +2.71] | -3.47 [-4.90, -2.08] | 2 / 1 / 17 | 2.675 |
| logistic-raw-wide | 13.68% | +1.84 [+0.73, +3.09] | -3.12 [-4.76, -1.49] | 3 / 2 / 15 | 2.690 |

### P4, frozen

| Model | Balanced accuracy | Δ vs wide whitened DCT pp [95% interval] | Wins / ties / losses vs wide whitened DCT | Log loss |
| --- | ---: | ---: | ---: | ---: |
| dct-reference | 56.63% | -0.10 [-0.52, +0.24] | 6 / 8 / 6 | 1.616 |
| atcnet-reference | 43.23% | -13.51 [-16.08, -10.94] | 0 / 0 / 20 | 2.020 |
| logistic-dct-wide | 34.83% | -21.91 [-25.59, -17.99] | 0 / 0 / 20 | 2.128 |
| logistic-dct-white-wide | 56.74% | +0.00 [+0.00, +0.00] | 0 / 20 / 0 | 1.501 |
| logistic-raw-wide | 30.76% | -25.97 [-30.10, -21.53] | 0 / 0 / 20 | 2.218 |
| atcnet-20 | 44.10% | -12.64 [-14.95, -10.38] | 0 / 0 / 20 | 2.004 |
| atcnet-40 | 54.42% | -2.31 [-3.67, -1.02] | 5 / 0 / 15 | 1.610 |
| atcnet-80 | 57.31% | +0.58 [-1.22, +2.37] | 12 / 0 / 8 | 1.450 |
| atcnet-selected | 56.83% | +0.09 [-1.97, +2.04] | 11 / 0 / 9 | 1.443 |

### P4, alternate

| Model | Balanced accuracy | Δ vs wide whitened DCT pp [95% interval] | Wins / ties / losses vs wide whitened DCT | Log loss |
| --- | ---: | ---: | ---: | ---: |
| logistic-dct-wide | 34.76% | -19.65 [-23.37, -15.97] | 0 / 0 / 20 | 2.100 |
| logistic-dct-white-wide | 54.41% | +0.00 [+0.00, +0.00] | 0 / 20 / 0 | 1.556 |
| logistic-raw-wide | 31.87% | -22.53 [-26.70, -18.37] | 0 / 0 / 20 | 2.194 |
| atcnet-20 | 44.72% | -9.69 [-12.62, -6.57] | 3 / 0 / 17 | 1.990 |
| atcnet-40 | 54.72% | +0.31 [-2.65, +3.38] | 8 / 0 / 12 | 1.582 |
| atcnet-80 | 57.51% | +3.10 [+0.17, +6.12] | 13 / 0 / 7 | 1.431 |
| atcnet-selected | 56.93% | +2.52 [-0.73, +5.76] | 13 / 0 / 7 | 1.423 |

### P4, both

| Model | Balanced accuracy | Δ vs wide whitened DCT pp [95% interval] | Wins / ties / losses vs wide whitened DCT | Log loss |
| --- | ---: | ---: | ---: | ---: |
| logistic-dct-wide | 34.79% | -20.78 [-24.31, -17.22] | 0 / 0 / 20 | 2.114 |
| logistic-dct-white-wide | 55.57% | +0.00 [+0.00, +0.00] | 0 / 20 / 0 | 1.529 |
| logistic-raw-wide | 31.32% | -24.25 [-28.18, -20.16] | 0 / 0 / 20 | 2.206 |
| atcnet-20 | 44.41% | -11.16 [-13.56, -8.74] | 1 / 0 / 19 | 1.997 |
| atcnet-40 | 54.57% | -1.00 [-3.02, +1.04] | 7 / 0 / 13 | 1.596 |
| atcnet-80 | 57.41% | +1.84 [-0.37, +4.06] | 13 / 0 / 7 | 1.440 |
| atcnet-selected | 56.88% | +1.31 [-1.22, +3.70] | 13 / 0 / 7 | 1.433 |

## Interpretation and selection rules

Linear models select C using inner validation log loss. The fixed P1 grid is 0.00001, 0.0001, 0.001, 0.01, 0.1 and 1. The P4 grid additionally includes 10 and 100. These extensions were chosen from the previous training-validation boundary audit. The regularization CSV reports counts and explicit metadata denominators, including selections at either grid boundary. The selected-epoch ATCNet policy uses inner validation to choose among 20, 40 and 80 epochs. The epochs CSV counts these choices across participants, seeds and the indicated segments. Test labels do not select C or training duration.

P4 differences use the matching wide-grid whitened DCT baseline for the same segment or participant-averaged pair of segments. P1 differences use the frozen original DCT and seed-13 ATCNet references. Accuracy wins and ties compare participant means after seed and segment averaging. The per-seed CSV provides group means, without participant-level scores.

The 95% intervals use 10,000 paired participant bootstrap draws. The summary CSV also contains paired log-loss differences and their intervals. Lower log loss is better; uniform probabilities give log loss 2.773. Seeds and segments are not treated as independent participants.

These follow-ups are exploratory and follow earlier model and grid selection. Repeating held-out acquisition segments tests segment sensitivity; it is not independent confirmation on newly acquired participants or data. P1 training sets overlap. Pilot participants remain among the P1 sources for nonpilot targets. Previous shuffled-label evidence used one permutation. Decoding exported stimulus codes does not establish cross-person photograph identity.
