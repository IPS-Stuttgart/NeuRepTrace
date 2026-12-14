## BUSH-MEG neural comparison (final)

Completed 20 of 20 protocol, model and seed combinations across all 23 participants. Each average uses only the complete seeds shown. Seed 0 denotes the deterministic DCT logistic baseline.

P1 trains on the other 22 participants. P4 trains on the 576 remaining trials from the target participant. Both score the same held-out segment of 144 trials per participant. Chance accuracy is 6.25% across 16 codes.

### All 23 participants

| Protocol | Model | Seeds | Balanced accuracy | Δ pp [95% interval] | Wins / ties / losses | Log loss | Δ log loss |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| P1 | dct-logistic | 0 | 11.59% | +0.00 [+0.00, +0.00] | 0 / 23 / 0 | 4.488 | +0.000 |
| P1 | atcnet | 13,29,47 | 17.28% | +5.69 [+4.14, +7.18] | 22 / 0 / 1 | 2.619 | -1.869 |
| P1 | ctnet | 13,29,47 | 16.25% | +4.66 [+3.17, +6.16] | 20 / 1 / 2 | 2.645 | -1.843 |
| P1 | eegnex | 13,29,47 | 14.02% | +2.43 [+1.06, +3.77] | 17 / 0 / 6 | 2.654 | -1.834 |
| P4 | dct-logistic | 0 | 57.25% | +0.00 [+0.00, +0.00] | 0 / 23 / 0 | 1.579 | +0.000 |
| P4 | atcnet | 13,29,47 | 45.11% | -12.14 [-14.41, -9.90] | 0 / 0 / 23 | 1.979 | +0.400 |
| P4 | ctnet | 13,29,47 | 44.22% | -13.02 [-15.41, -10.67] | 0 / 0 / 23 | 1.888 | +0.309 |
| P4 | eegnex | 13,29,47 | 29.50% | -27.75 [-31.66, -23.63] | 0 / 0 / 23 | 2.501 | +0.923 |

### 20 participants outside the pilot

| Protocol | Model | Seeds | Balanced accuracy | Δ pp [95% interval] | Wins / ties / losses | Log loss | Δ log loss |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| P1 | dct-logistic | 0 | 11.84% | +0.00 [+0.00, +0.00] | 0 / 20 / 0 | 4.483 | +0.000 |
| P1 | atcnet | 13,29,47 | 17.35% | +5.51 [+3.80, +7.16] | 19 / 0 / 1 | 2.622 | -1.861 |
| P1 | ctnet | 13,29,47 | 16.01% | +4.17 [+2.63, +5.76] | 17 / 1 / 2 | 2.648 | -1.835 |
| P1 | eegnex | 13,29,47 | 13.89% | +2.05 [+0.53, +3.52] | 14 / 0 / 6 | 2.654 | -1.829 |
| P4 | dct-logistic | 0 | 56.63% | +0.00 [+0.00, +0.00] | 0 / 20 / 0 | 1.616 | +0.000 |
| P4 | atcnet | 13,29,47 | 44.14% | -12.49 [-14.79, -10.22] | 0 / 0 / 20 | 2.004 | +0.389 |
| P4 | ctnet | 13,29,47 | 43.52% | -13.11 [-15.61, -10.62] | 0 / 0 / 20 | 1.938 | +0.322 |
| P4 | eegnex | 13,29,47 | 28.89% | -27.74 [-32.26, -23.15] | 0 / 0 / 20 | 2.510 | +0.894 |

Differences compare each model with DCT logistic on paired participants. Accuracy differences use percentage points. Lower log loss is better. Uniform probabilities give log loss 2.773.

Scores are averaged over seeds within each participant before averaging participants equally. The intervals use 10,000 paired participant bootstrap draws. They are descriptive because source training sets overlap. The pilot informed model selection. Excluding pilot targets still leaves them among P1 sources. Each target contributes one held-out sample-counter segment. Results apply to repeated stimulus codes.
