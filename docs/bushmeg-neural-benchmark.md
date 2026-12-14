# Matched BUSH-MEG neural benchmark

This benchmark evaluates the five additions in [PR #2182](https://github.com/IPS-Stuttgart/NeuRepTrace/pull/2182)
against classical decoders and existing neural controls on the established
BUSH-MEG held-out segments. It loads the original main-task FieldTrip arrays.
It uses the original paper splitter and explicitly fits every preprocessing
step on the permitted training rows.

**Execution status:** the [2026-12-14 GitHub Actions pilot](https://github.com/IPS-Stuttgart/NeuRepTrace/actions/runs/49238571225)
completed all 26 real-data fits (14 neural) on an RTX 6000 Ada GPU, with 170
passing regression tests and no failed or missing fits. It verified all 23
input fingerprints and trained on two targets, using five epochs and one
seed. [Paired participant results and execution receipts](benchmarks/neural-actions-pilot-2026-12-14/README.md)
are preserved separately from the earlier
[synthetic verification record](benchmarks/neural-benchmark-verification.json).
The full 23-participant, longer-training, few-shot and source-transfer grids
have not been executed by this matched benchmark. The earlier 6,972-pass test
report establishes software tests, not participant accuracy.

## Frozen design

The reference configuration pins the requested decoder documentation at
`fcf004cfa23c5ed1919c6b55475ae877d7852187` and the paper protocol at
`2b3f886f9027d038325eeb5f441fe88060477ad5`. The implementation is based on
NeuRepTrace `b792d885f736705125ad857f976eb55e7bb1de33`; each run records its actual
commit, module hashes, resolved configuration and installed package versions.
Check out the benchmark commit before installing it and retain that checkout.

The cohort contains 23 participants, each with 720 main trials, 16 exported
stimulus codes, 45 trials per code and 273 ordered sensor channels. Their five
inferred sample-clock segments each contain 144 trials, with nine per code.
One complete segment supplies evaluation set E. The other 576 trials supply
the non-test pool. The original E remains fixed across models, calibration
draws, optimization seeds and label budgets.

The benchmark calls `bushmeg_protocol_splits.build_protocol_splits` with the
original integer participant IDs, original labels, trial IDs
`{participant}:main:{zero_based_original_row}`, inclusive sample bounds, and
evaluation seed `20261210`. It requires the clock segments and rejects a
trial-level fallback. The original cohort's evaluation digest is checked
against the published reference:

```text
9b60f44f0359fc82f710975997cf295c41f076a28ff4f2ca8e9ffbf8f288d54c
```

The reference regression test reproduces this digest from registry structure
without participant signals. Actual data are separately hashed. With all 23
files present, their aggregate SHA-256 set must reproduce the published input
receipt. A pilot subset records its file hashes; use `--expected-inputs` with
the private original inventory to establish exact input identity for that
subset. This option takes a JSON object mapping participant IDs to MAT SHA-256
digests. `--reference-manifest-dir` additionally replays the original private
`part-{participant}.json` manifests, including calibration identities.

Sources: [experiment plan](https://github.com/FlorianPfaff/2026-12-NeuRepTrace-BushMEG/blob/2b3f886f9027d038325eeb5f441fe88060477ad5/EXPERIMENTS.md),
[access audit](https://github.com/FlorianPfaff/2026-12-NeuRepTrace-BushMEG/blob/2b3f886f9027d038325eeb5f441fe88060477ad5/results/bushmeg/ACCESS.md),
[original receipt](https://github.com/FlorianPfaff/2026-12-NeuRepTrace-BushMEG/blob/2b3f886f9027d038325eeb5f441fe88060477ad5/results/bushmeg/run_manifest.json).

### Trial access

| Benchmark arm | Labeled source trials | Labeled target trials | Evaluation |
| --- | ---: | ---: | --- |
| `source_only` | All 720 from each of the other 22 participants: 15,840 | 0 | Fixed E, 144 target trials |
| `target_k` | 0 | Exactly the original C(k): 16 × k | Same E |
| `target_full` | 0 | Entire non-test pool: 576 | Same E |
| `pooled_k` (optional) | 15,840 | Exactly C(k) | Same E |

`source_only` is strict P1 and `target_full` is genuine P4 same-person
generalization. `target_k` is the matched target-only control. `pooled_k` is
ordinary supervised concatenation using a common training whitener; it is an
optional P3 pooling comparison, with no domain reweighting or alignment.
Its source/target loss contribution follows their trial counts. The paper's
Procrustes, equal-domain pooling, P2 adaptation and full-access oracle are
separate experiments. Historical scores from those conditions are not inserted
into this architecture comparison.

Whitening, normalization, classification and network fitting consume only the
labeled training rows in this table. No additional target trials are used for
normalization, batch-normalization adaptation, checkpoint selection or
probability calibration. The networks train from scratch for a fixed number
of epochs. `BrainDecoder` disables an internal validation split. All evaluation
labels enter the model path only after predictions exist.

The default budget comparison uses k=8 and k=16, with the original five
calibration seeds 0–4. Other original budgets 1, 2 and 4 can be requested.
Within each seed, C(k) is a nested prefix of the original class-wise shuffle.
Network seeds 13, 29 and 47 are separate from calibration seeds; changing
network initialization cannot change the trial split. OAS LDA requires
estimable within-class variance, so one-shot LDA is recorded as a failed fit
rather than given fabricated uncertainty probabilities.

### Two temporal comparisons

| Track | Measured input supplied to every model | Models and comparators |
| --- | --- | --- |
| `evoked` | Exact contiguous sample union of the five historical 100 ms windows centered at 88, 136, 184, 232 and 280 ms; nominal support 38–330 ms | EEGNeX, EEGTCNet, CTNet, ATCNet; EEGNet, ShallowNet and BaseNet controls; raw logistic, DCT logistic and DCT OAS LDA |
| `spectral` | Complete half-open interval −0.5 to +1.5 s, requiring at least two seconds of actual samples | FBCNet and ShallowNet; raw logistic and classical 4–40 Hz log-bandpower logistic/OAS LDA |

At a verified 600 Hz grid, the evoked union has 176 samples and the spectral
crop has 1,200. The runner measures the actual grid; it does not assume 600 Hz,
upsample, concatenate repetitions, stretch epochs or pad a missing interval.
Spectral preparation fails if the original arrays do not cover the complete
two-second interval or their sampling frequency is below 84 Hz. The real pilot
verified 1,200 samples at 600 Hz, from -0.5 through 1.498333 seconds, for both
tested participants. Coverage for the other targets is checked when they are
prepared; file-fingerprint verification alone is not a measured-window audit.

FBCNet's factory uses nine adjacent 4 Hz FIR bands spanning 4–40 Hz, zero-phase
filtering and four log-variance segments. Its lowest-band filter spans roughly
1.65 seconds in Braindecode 2.1. The two-second experiment avoids the documented
short-epoch regime, although boundary behavior still matters. Its performance
must be compared with the same long-input controls. The long track includes
prestimulus and later response information, so a difference from the early
track cannot isolate architecture. Zero-phase filtering also precludes an
early causal decision-time claim.

Source: [pinned neural decoder documentation](https://github.com/IPS-Stuttgart/NeuRepTrace/blob/fcf004cfa23c5ed1919c6b55475ae877d7852187/docs/neural-decoders.md).

### Explicit preprocessing and classical baselines

Every fit starts by estimating the established shrinkage whitener from
per-trial channel means over −350 to −50 ms, using only that arm's training
rows. It subtracts the fitted training baseline mean and applies the fitted
channel matrix to both training and evaluation arrays. The shrinkage rule and
covariance floor are reused from the paper implementation. No additional
filter, resampling, PCA, augmentation or channel selection is applied.

| Decoder | Features after the common whitener | Training scale and classifier |
| --- | --- | --- |
| Neural models | Channels × all samples of the track's measured crop | MNE channel scaler fitted across training trials and time; cross-entropy/AdamW, learning rate 0.001, weight decay 0.0001 |
| `raw_logistic` | Same samples, flattened once per trial | **Same MNE channel scaler** as the networks; no second per-time-feature scaler |
| `dct_logistic` | Four orthonormal DCT-II terms per sensor and historical window, concatenated in window/order/sensor order | One training RMS; paper logistic rule |
| `dct_lda` | Same DCT features | One training RMS; equal-prior pooled OAS covariance |
| `bandpower_logistic` / `bandpower_lda` | Nine half-open 4 Hz bands from the same two-second input; Welch PSD with one-second Hann segments, 50% overlap, constant detrending and mean spectra | Log integrated bandpower, training feature scaler; logistic or pooled OAS LDA |

Logistic fits use C=1, `lbfgs`, tolerance 1e-9, maximum 2,000 iterations and
class-balanced weights with a fixed total of 128, reusing `_fit_decoder`.
Nonconvergence becomes a recorded failure. OAS probabilities retain the
inverse-covariance scale; their class predictions match the historical OAS
control. All reported probabilities are uncalibrated. A common epoch count is
a fixed training schedule, not equal compute across different architectures
or training-set sizes.

The DCT baseline retains the historical representation, but the neural
comparison deliberately supplies all samples within its union. It therefore
compares predictive pipelines with matched temporal and trial access, rather
than identical feature capacity. `raw_logistic` is the closest control for the
same raw inputs and normalization. Fit against the baselines anew; the paper's
anonymous effect-sorted participant ranks cannot be used to join new scores.
The neural cache stores raw samples as float32, whereas the older feature
cache computes its DCT before that cast. Small roundoff differences are
possible; the regression test checks numerical parity rather than claiming
bitwise reproduction of a historical score.

## Install a reproducible environment

Use Python 3.12. The checked-in `neural_requirements.lock` pins the resolved
packages used for the CPU execution checks, including Braindecode 2.1.0 and
the compatible PyTorch/torchaudio 2.6.0 pair. It intentionally does not reuse
the repository-wide optional dependency lock as a CUDA environment claim.

```bash
python3.12 -m venv .venv-neural-benchmark
source .venv-neural-benchmark/bin/activate
python -m pip install --upgrade pip

# CPU verification backend:
python -m pip install torch==2.6.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cpu

python -m pip install -r configs/bush_meg/neural_requirements.lock
python -m pip install --no-deps -e .
python -c 'from braindecode import EEGClassifier; import torch; print(torch.__version__)'
```

On a compatible CUDA host, use the matching CUDA backend in place of the CPU
installation command, for example:

```bash
python -m pip install torch==2.6.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
```

The lock's public versions accept the corresponding CPU/CUDA local-version
suffix. The CUDA installation and driver compatibility must be checked on the
execution host. The benchmark refuses a requested CUDA device if unavailable.
It records device, CUDA/cuDNN, deterministic flags, actual backend versions,
model constructor overrides and training loss history. Deterministic kernels
are requested; unsupported operations fail visibly. Bitwise equality across
different hardware or package versions is not promised.

## Affordable private GPU pilots

Run the following from the repository root on the authorized data host. These
commands do not download data or provision a GPU. Use a single existing GPU,
one process at a time, and retain every fit failure. Start with two targets
and five epochs to measure actual time and memory before committing to the
cohort. This is an engineering pilot, not a basis for selecting models using E.

```bash
export BUSH_MEG_DATA_DIR=/absolute/private/path/to/main_mat_files
export BENCHMARK_WORK=/absolute/private/path/to/neural_benchmark
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
```

First prepare the short-input pilot and freeze every planned cell. This step
can run on a CPU data host without importing the neural backend. Supply the
private `--expected-inputs` and `--reference-manifest-dir` paths here and on
the subsequent run when available.

```bash
python -m neureptrace.bushmeg_neural_benchmark \
  --config configs/bush_meg/neural_evoked.json \
  --data-dir "$BUSH_MEG_DATA_DIR" --cache-dir "$BENCHMARK_WORK/cache" \
  --output-dir "$BENCHMARK_WORK/pilot-evoked" \
  --targets 1 2 --protocols target_full \
  --models raw_logistic dct_logistic dct_lda eegnet eegnex eegtcnet ctnet atcnet \
  --epochs 5 --model-seeds 13 --batch-size 16 --prepare-only
```

Run the identical command with `--prepare-only` removed and optionally add
`--max-seconds 1800`. The 16 fits comprise two targets × eight models;
10 are neural fits. The fit uses all 576 permitted target training trials,
with no sources. The time limit is checked between fits and lets the current
fit finish; it is not a hard wall-time guarantee. Remaining cells retain
`not_run` status, and the command exits with status 2 for an incomplete run.
Repeating an identical command resumes successful cells without retraining.

The long-input pilot has ten fits: two targets × five models. Its four neural
fits exercise both FBCNet and its ShallowNet comparator on the same interval.

```bash
python -m neureptrace.bushmeg_neural_benchmark \
  --config configs/bush_meg/neural_spectral.json \
  --data-dir "$BUSH_MEG_DATA_DIR" --cache-dir "$BENCHMARK_WORK/cache" \
  --output-dir "$BENCHMARK_WORK/pilot-spectral" \
  --targets 1 2 --protocols target_full \
  --epochs 5 --model-seeds 13 --batch-size 4 --max-seconds 1800
```

FBCNet's nine-band tensor at 273 channels × 1,200 samples is approximately
45 MiB for batch size four before activations, gradients and filter workspaces.
This arithmetic estimate is not a measured GPU peak. The runner records
actual CUDA peak allocated memory. Full source-pool training also needs ample
host RAM: the early-input float32 source array alone is about 2.8 GiB, with
additional scaling and solver allocations. Start source experiments on a host
with at least 32 GiB RAM and inspect observed use. Long-input source training
is outside the affordable default spectral schedule.

Generate the paired reports locally:

```bash
python -m neureptrace.bushmeg_neural_report \
  --input-dir "$BENCHMARK_WORK/pilot-evoked" \
  --output-dir "$BENCHMARK_WORK/pilot-evoked-report" \
  --baselines raw_logistic dct_logistic dct_lda --bootstrap 10000 --seed 20261210

python -m neureptrace.bushmeg_neural_report \
  --input-dir "$BENCHMARK_WORK/pilot-spectral" \
  --output-dir "$BENCHMARK_WORK/pilot-spectral-report" \
  --baselines raw_logistic bandpower_logistic bandpower_lda --bootstrap 10000 --seed 20261210
```

Two artificial or real pilot participants provide very limited uncertainty
information. The reports display the paired sample size and label bootstrap
intervals descriptive; performance conclusions require the planned cohort.

### Scale after the execution pilot

Freeze the chosen scientific schedule before inspecting further E scores.
Use `--epochs 30`, the predeclared optimization seeds, and all 23 targets for
the main evaluation. To estimate compute before fitting, use `--prepare-only`
and read `expected_cell_count` in `run_manifest.json`. The complete default
evoked configuration has 8,280 fits; it is a specification, not an affordable
first launch. Protocol and model subsets can be declared before evaluation.

For example, the following source-only engineering pilot keeps all 22 sources
for each target while comparing the two inexpensive neural controls and the
matched logistic controls. It does not silently reduce the source cohort:

```bash
python -m neureptrace.bushmeg_neural_benchmark \
  --config configs/bush_meg/neural_evoked.json \
  --data-dir "$BUSH_MEG_DATA_DIR" --cache-dir "$BENCHMARK_WORK/cache" \
  --output-dir "$BENCHMARK_WORK/pilot-source" \
  --targets 1 2 --protocols source_only \
  --models raw_logistic dct_logistic eegnet eegtcnet \
  --epochs 5 --model-seeds 13 --batch-size 16 --max-seconds 3600
```

Use `--protocols target_k --budgets 8 16` for the matched label-budget
comparison. `--segments all` rotates through all five established clock
segments. The report keeps the originally reserved segment, the four
additional segments and their five-segment mean separate.

Jobs can be divided by `--targets` and `--models`, then supplied together to
`--input-dir`. All other design settings, package versions and module hashes
must match. Keep the same configured `--device cuda` even for a classical-only
shard; its estimator still executes on CPU. This conservative compatibility
rule prevents combining unlike runs. Changing epochs, seeds, preprocessing,
data bytes, code, prediction-save policy or configuration requires a fresh
output directory. `--retry-errors` retries recorded failed fits under the
same receipt, while already successful cells remain frozen.

## Paired participant-level outputs

`cell_metrics.csv` contains one planned row per model, participant, segment,
protocol, budget, calibration draw and optimization seed. It records status,
error, fit time, prediction time, CUDA peak memory, access counts, actual time
endpoints, sampling frequency, model options and evaluation/access/temporal
hashes. Unattempted, infeasible and failed fits remain in the table.

The reporter writes these local files:

| File | Meaning |
| --- | --- |
| `participant_metrics.csv` | Repeated-fit metrics averaged within each segment, then within participant; completeness counts included |
| `paired_participants.csv` | Each participant's matched model score, baseline score and difference, separately for every metric and segment scope |
| `paired_contrasts.csv` | Equal-participant means and differences, wins/ties/losses, paired N, exclusions and 95% descriptive bootstrap interval |
| `failures.csv` | Every failed/unattempted/missing fit and each participant excluded from a contrast |
| `report.md` | Human-readable status, balanced-accuracy comparisons and limitations |
| `run_manifest.json` / `report_manifest.json` | Frozen design, inputs, software provenance, planned cells and report settings |

All CSV exports explicitly identify `data_kind`. Accuracy and balanced-accuracy
contrasts use percentage points. Log loss is categorical NLL in nats;
multiclass Brier score sums squared errors over classes; ECE uses ten
equal-width top-confidence bins. Probability metrics are computed for each
held-out fit, then averaged; they are not computed by pooling repeated copies
of a test trial into an enlarged sample.

The reporter joins private participant IDs and exact repetition keys. It
requires identical test rows, training access, actual time samples, whitening
hashes and test counts for each model pair. A participant contributes only if
both models completed every planned repetition for that contrast. It then
averages seeds within segment and segments within participant before forming
paired differences. Bootstrap resampling draws participants, preserving the
paired values; seeds and segments never become independent participants.
An incomplete cohort is reported, not silently turned into a successful
benchmark. Overlapping source cohorts limit independent-sample inference.

Trial probabilities and original IDs are stored under `private_predictions/`
unless `--no-predictions` is selected; exact splits stay in
`private_manifests/`. Keep these, the MAT files, caches and identifiable
participant tables on the private host. Export only reviewed anonymized
participant summaries and aggregate contrasts to the paper repository. No
benchmark runner sends files or messages externally.

## Executable synthetic check

This command creates fresh, explicitly marked artificial files. It does not
download or approximate the empirical BUSH-MEG recordings.

```bash
python scripts/bushmeg/make_neural_benchmark_fixture.py \
  --output-dir outputs/neural-fixture

python -m neureptrace.bushmeg_neural_benchmark \
  --config outputs/neural-fixture/synthetic_evoked.json \
  --data-dir outputs/neural-fixture --cache-dir outputs/neural-cache \
  --output-dir outputs/synthetic-evoked

python -m neureptrace.bushmeg_neural_benchmark \
  --config outputs/neural-fixture/synthetic_spectral.json \
  --data-dir outputs/neural-fixture --cache-dir outputs/neural-cache \
  --output-dir outputs/synthetic-spectral

python -m neureptrace.bushmeg_neural_report \
  --input-dir outputs/synthetic-evoked --output-dir outputs/synthetic-report \
  --baselines raw_logistic dct_logistic dct_lda --bootstrap 10000 --seed 20261210
```

Run the relevant regression tests after explicitly checking the optional
backend import, so an all-skipped test selection cannot appear successful:

```bash
python -m pip install pytest==9.2.0
python -c 'from braindecode import EEGClassifier'
python -m pytest -q \
  tests/test_brain_models.py tests/test_neural_decode.py \
  tests/test_bushmeg_neural_data.py tests/test_bushmeg_neural_reference.py \
  tests/test_bushmeg_neural_benchmark.py tests/test_bushmeg_neural_report.py
```

The `bushmeg-neural-benchmark-smoke.yml` workflow runs these synthetic checks
and uploads synthetic reports. A separate bounded private-data workflow is
described below. Physical photograph identity across participants and certification of
the inferred clock segments as acquisition runs remain the paper's existing
provenance questions; the benchmark does not resolve them by renaming codes.

## Bounded GitHub Actions GPU pilot

`.github/workflows/bushmeg-matched-neural-pilot.yml` runs the focused regression
checks on a hosted CPU runner, then queues a real-data pilot on the established
self-hosted runner labels `[self-hosted, Linux, X64, nvidia-smi,
data-katja-button-press-v1]`. It has its own concurrency group and a 120-minute
job timeout. It does not cancel the separate ATCNet controls workflow. A push
touching its listed benchmark paths on `feat/bushmeg-matched-neural-benchmark`
starts the workflow; `workflow_dispatch` is also declared.

The checked-in pilot entry point fixes the following settings before seeing
held-out scores:

| Setting | Evoked | Spectral |
| --- | --- | --- |
| Targets / access | Participants 1 and 2, `target_full` | Same |
| Original segment split | 576 training / 144 evaluation trials each | Same |
| Models | Raw logistic, DCT logistic, DCT LDA, EEGNet, EEGNeX, EEGTCNet, CTNet, ATCNet | Raw logistic, bandpower logistic, bandpower LDA, ShallowNet, FBCNet |
| Planned fits | 16, including 10 neural | 10, including 4 neural |
| Epochs / model seed | 5 / 13 | 5 / 13 |
| Batch / CPU threads | 16 / 4 | 4 / 4 |
| Between-fit time limit | 1800 seconds | 1800 seconds |

This is an execution and cost pilot. Two participants and five epochs do not
establish a population accuracy ranking or a converged neural result. The
normal full-cohort configurations remain separate. Logistic optimization
uses float64 with the original C=1, total weight=128, tol=1e-9 and 2000-iteration
limit; convergence warnings remain errors and are counted as failed fits.

The GPU job uses the existing private data cache, an isolated virtual
environment, the pinned Python dependencies, and the matching PyTorch 2.6.0 /
torchaudio 2.6.0 CUDA 12.4 wheels. CUDA availability and backend versions must
pass preflight. It chooses the GPU with the most free memory at setup; this is
not a reservation mechanism for non-Actions workloads.

Before training, the wrapper hashes all 23 original files and checks the
published aggregate fingerprint. Reading those bytes verifies identity only:
source arrays and source labels do not enter either pilot fit. The benchmark
then verifies each target file against that inventory and reproduces the
frozen held-out segment. The strict measured two-second window remains
mandatory for the spectral track. A missing interval is an explicit failed
preflight, with no synthetic padding or shorter replacement.

On an already provisioned GPU host, the workflow phases can be reproduced as:

```bash
umask 077
pilot_dir=$(mktemp -d "${TMPDIR:-/tmp}/bush-neural-pilot.XXXXXXXX")
python scripts/bushmeg/run_neural_actions_pilot.py --work-dir "$pilot_dir" --phase verify
python scripts/bushmeg/run_neural_actions_pilot.py --work-dir "$pilot_dir" --phase evoked
python scripts/bushmeg/run_neural_actions_pilot.py --work-dir "$pilot_dir" --phase spectral
python scripts/bushmeg/run_neural_actions_pilot.py --work-dir "$pilot_dir" --phase report
```

Each phase writes a sanitized status receipt. The report phase produces paired
metrics even when only one track completed, and returns a failing exit status
unless all 26 planned fits and both reports completed. Artifact presence alone
is not a completion claim. The Actions job uploads only its explicitly
constructed `public/` directory: status receipts and strict allowlisted
participant summaries with fresh, shared pseudonyms across both tracks.
Original IDs, trial predictions, input hashes, source paths and error traces
are excluded. The pseudonym mapping is not exported. Full local reports and
diagnostic logs stay private; Actions deletes its owned temporary directory
at the end. A hard runner shutdown can prevent that cleanup step.

Public artifacts expire after 14 days. The source commit and execution receipt
identify the run; download the compact artifact when preserving results for
the paper. Actual private-data and GPU execution must be established from the
specific Actions run and its status receipts, not from these configuration
files or the previous CPU synthetic tests.
