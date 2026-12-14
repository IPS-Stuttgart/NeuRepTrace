# Verified real-data Actions pilot, 14 December 2026

[Successful Actions run](https://github.com/IPS-Stuttgart/NeuRepTrace/actions/runs/49238571225) · [Executed source](https://github.com/IPS-Stuttgart/NeuRepTrace/tree/bcf8320036132447d559d63aa637b20b50433527)

All **26 planned real-data fits completed**, including **14 neural fits**. The CPU verification job passed **170 tests**, with no failures or skips. The public export records zero failed, missing, unattempted or excluded fits/pairs. These are real private-data results, separate from the earlier synthetic checks.

## Scope and input verification

The predeclared pilot used two targets, five neural epochs, model seed 13 and the original held-out segment. Each fit used 576 labeled target trials and evaluated the same 144 held-out trials, with 16 balanced classes (chance balanced accuracy 6.25%). No source trials entered any fit. All 23 original file fingerprints matched the published aggregate; the two used files also matched that verified inventory. The original held-out identities were checked by the benchmark.

Training-only baseline whitening was common across methods. Raw logistic and neural models shared training-channel normalization. DCT and bandpower comparators retained their documented training-only feature normalization. The neural CLI was not used as a preprocessing shortcut.

The measured data had 273 channels at 600 Hz. The early track contained 176 samples from 38.333 through 330 ms; the spectral track contained 1,200 actual samples over the half-open interval [-0.5, 1.5) s. The final spectral sample was at 1.498333 s. No padding or resampling supplied missing temporal support.

Participant A and B below are display labels for the two fresh public pseudonyms, shared across tracks. They do not reveal the original participant mapping.

| Display label | Public pseudonym |
| --- | --- |
| A | `p_5c7810508d9da00f5b3f9037` |
| B | `p_6eff9be26236f876b6bb26e5` |

## Early-window balanced accuracy

| Model | Participant A (%) | Participant B (%) | Mean (%) | Paired mean difference from raw logistic (pp) |
| --- | ---: | ---: | ---: | ---: |
| DCT logistic | 70.83 | 51.39 | 61.11 | +8.33 |
| DCT OAS LDA | 64.58 | 52.08 | 58.33 | +5.56 |
| Raw logistic | 60.42 | 45.14 | 52.78 | +0.00 |
| ATCNet | 45.83 | 42.36 | 44.10 | -8.68 |
| CTNet | 45.83 | 40.97 | 43.40 | -9.38 |
| EEGNeX | 26.39 | 31.94 | 29.17 | -23.61 |
| EEGNet | 29.86 | 18.06 | 23.96 | -28.82 |
| EEGTCNet | 8.33 | 6.25 | 7.29 | -45.49 |

## Two-second balanced accuracy

| Model | Participant A (%) | Participant B (%) | Mean (%) | Paired mean difference from raw logistic (pp) |
| --- | ---: | ---: | ---: | ---: |
| Raw logistic | 52.08 | 34.03 | 43.06 | +0.00 |
| ShallowNet | 11.81 | 9.03 | 10.42 | -32.64 |
| FBCNet | 6.25 | 10.42 | 8.33 | -34.72 |
| Bandpower logistic | 4.86 | 9.72 | 7.29 | -35.76 |
| Bandpower OAS LDA | 4.17 | 7.64 | 5.90 | -37.15 |

## Probability scores and compute

These means weight the two participants equally. NLL is in nats; Brier sums squared errors across all 16 classes; ECE uses 10 confidence bins. Lower is better for these three probability metrics. Fit timing includes the estimator-specific normalization/features but excludes the common raw-data preparation and whitening.

| Track | Model | Mean NLL | Mean Brier | Mean ECE | Mean fit seconds | Maximum allocated CUDA MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| evoked | ATCNet | 2.2151 | 0.8408 | 0.2977 | 11.75 | 210.2 |
| evoked | CTNet | 1.8023 | 0.7102 | 0.0820 | 3.47 | 247.4 |
| evoked | DCT OAS LDA | 10.4579 | 0.8079 | 0.4030 | 0.47 | 0.0 |
| evoked | DCT logistic | 1.3437 | 0.5579 | 0.1273 | 2.72 | 0.0 |
| evoked | EEGNet | 2.6071 | 0.9144 | 0.1505 | 2.81 | 139.2 |
| evoked | EEGNeX | 2.5067 | 0.8994 | 0.1905 | 12.05 | 398.8 |
| evoked | EEGTCNet | 2.7758 | 0.9379 | 0.0106 | 2.63 | 111.6 |
| evoked | Raw logistic | 1.7421 | 0.6986 | 0.2464 | 5.33 | 0.0 |
| spectral | Bandpower OAS LDA | 27.1490 | 1.8034 | 0.8911 | 3.47 | 0.0 |
| spectral | Bandpower logistic | 3.0334 | 0.9833 | 0.1720 | 3.82 | 0.0 |
| spectral | FBCNet | 2.8734 | 0.9508 | 0.0670 | 23.50 | 408.2 |
| spectral | Raw logistic | 2.1798 | 0.8323 | 0.2707 | 54.82 | 0.0 |
| spectral | ShallowNet | 2.7544 | 0.9353 | 0.0549 | 13.20 | 271.8 |

The self-hosted GPU job took 11 min 8 s, including 5 min 1 s to install its isolated CUDA environment. The early and spectral execution stages took 1 min 43 s and 3 min 43 s respectively, including track preparation. Maximum measured allocated CUDA tensor memory was 408.2 MiB; this excludes CUDA context, reserved memory and other processes. The measured device was NVIDIA RTX 6000 Ada Generation with PyTorch 2.6.0+cu124 and Braindecode 2.1.0.

## Interpretation and limits

DCT logistic led the early pilot at 61.11% mean balanced accuracy. ATCNet and CTNet achieved 44.10% and 43.40%, respectively, and both were below the matched raw-logistic and DCT-logistic baselines on each participant. FBCNet reached 8.33% on the measured two-second window, compared with 7.29% for bandpower logistic and 43.06% for raw logistic on that same window. These are descriptive pilot observations, not evidence that the architectures have reached their attainable performance.

The spectral track is a distinct temporal-information condition. Its scores must not be used as an architecture-only comparison against the early track. Five epochs, one initialization and two participants are insufficient for a population ranking or a convergence claim. Small paired bootstrap intervals in the CSVs are descriptive and are not significance tests. The full 23-participant design, few-shot conditions, source-only transfer, longer training and repeated seeds remain unexecuted by this matched benchmark.

No hyperparameters were selected using the evaluation scores in this run. Any decisions made after inspecting these two participants should be treated as development choices; confirmatory claims need a predeclared analysis on untouched evaluation participants or the already frozen full design without result-driven tuning.

## Evidence and retained files

- `verify_status.json`: GPU/backend information, full-cohort input-identity result, fixed pilot scope and executed commit.
- `evoked_status.json` and `spectral_status.json`: actual input grids and successful/planned counts.
- `report_status.json`: 26/26 completion and successful export.
- `actions_evidence.json`: run/artifact identifiers, verified archive digest, tests and job/step timings from GitHub.
- `summaries/participant_metrics.csv`: all 26 participant/model metric rows.
- `summaries/paired_participants.csv`: 330 paired participant-metric rows.
- `summaries/paired_contrasts.csv`: 165 aggregate metric contrasts, with paired N and exclusions.
- `summaries/failure_counts.csv`: headers only, because no fit or pair failed.
- `summaries/public_manifest.json` and `summaries/report.md`: export audit and machine-generated comparison report.

The downloaded 17,905-byte artifact matched SHA-256 `ab03b961a7ecf911f28b54d57233e14035fb860a76abb8e2c4d41c9d60c93473`. Its 10 original public files are retained unchanged here. Original identifiers, private input hashes, trial membership, predictions, recordings and error logs are not included. The Actions cleanup step succeeded.
