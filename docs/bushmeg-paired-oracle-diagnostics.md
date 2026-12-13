# BUSH-MEG oracle diagnostics

Run `neureptrace bushmeg-oracle --help` to choose an experiment. The focused
command `neureptrace-bushmeg-oracle` and `python -m neureptrace.bushmeg_oracle`
accept the same subcommands. Each requires an explicit mode.

| Mode | Question | Target data used for fitting | Output |
| --- | --- | --- | --- |
| `full_access` | How well does the source classifier score after seeing all labeled target trials for alignment? | All 720 trials for whitening, RMS scaling and class means, including the 144 scored trials | Manuscript O, one balanced accuracy per participant |
| [`alignment_debug`](protocol4-bushmeg-oracle.md) | How do different alignment methods behave with access to scored labels? | Labels or anchors from scored target rows in a configurable source-LOSO run | Per-method scores and predictions |
| `matched_overlap` | How much does reusing the same trials change the score at a fixed budget? | A separate 128-trial calibration draw for whitening and RMS, then E1 or E2 for labeled anchors | A 2×2 accuracy matrix and a difference in percentage points |

All three modes deliberately use evaluation labels. New outputs carry
`protocol=O`, `oracle_mode` and `generalization_estimate=false`. Only
`full_access` gives the manuscript's O score. Exclude all three from method
selection and generalization rankings.

**P4** in the [manuscript](https://github.com/FlorianPfaff/2026-12-NeuRepTrace-BushMEG/blob/2b3f886f9027d038325eeb5f441fe88060477ad5/results/bushmeg/ACCESS.md#L27)
trains the classifier and fits preprocessing on the target's 576 non-test
trials. It scores the other 144 trials. Run that comparison with
`python -m neureptrace.bushmeg_protocol_controls`. The legacy all-protocols
selector `4` still requests the oracle alignment diagnostic.

## Reproduce the full-access oracle

The [verified run](https://github.com/FlorianPfaff/2026-12-NeuRepTrace-BushMEG/blob/2b3f886f9027d038325eeb5f441fe88060477ad5/results/bushmeg/task-controls/REPORT.md#L45-L61)
at [NeuRepTrace 08dd101](https://github.com/IPS-Stuttgart/NeuRepTrace/commit/08dd101988314760e610bd6fb3231b814092d57c)
achieved **97.80% mean balanced accuracy** across 23 participants
(descriptive 95% bootstrap interval 96.50–98.85%). The
[archived manuscript script](https://github.com/FlorianPfaff/2026-12-NeuRepTrace-BushMEG/blob/2b3f886f9027d038325eeb5f441fe88060477ad5/reproducibility/review/full_access_oracle.py)
produced identical participant scores, trial lists and interval endpoints.
Keep that snapshot frozen for archival replay. Maintain the implementation
in NeuRepTrace's `bushmeg_full_access_oracle` module.

Set `PAPER_CHECKOUT` to the manuscript checkout containing the
[published primary manifest](https://github.com/FlorianPfaff/2026-12-NeuRepTrace-BushMEG/blob/2b3f886f9027d038325eeb5f441fe88060477ad5/results/bushmeg/run_manifest.json)
and `BUSH_PRIVATE_RUN` to the private run directory. Use a fresh output directory.

```bash
rerun=$(mktemp -d "$BUSH_PRIVATE_RUN/full-access-replay.XXXXXX")
neureptrace bushmeg-oracle full_access \
  --cache-dir "$BUSH_PRIVATE_RUN/features" \
  --primary "$BUSH_PRIVATE_RUN/budgets/report-inputs/primary-k8-verified" \
  --primary-manifest "$PAPER_CHECKOUT/results/bushmeg/run_manifest.json" \
  --private "$rerun/receipts" \
  --output "$rerun/full_access_oracle.json"
```

For each target the other 22 people supply 15,840 labeled trials to fit the
source template, projections and classifier. The target's 45 trials per code
determine its alignment means. All nine scored trials per code contribute to
these means. The source classifier stays fixed throughout.

The runner checks input hashes, regenerated splits and evaluation indices
against the private run and the three published digest sets. It replays all
115 original aligned-source scores (five k=8 draws per person) to absolute
tolerance 1e-12. A failed replay stops the run before any new results are
written. Each participant contributes one score to the percentile bootstrap
(10,000 participant resamples, seed 20261210). Use the original cache because
the recorded MAT hashes cannot detect independent edits to the NPZ files.

Only the aggregate JSON is suitable for sharing. Keep the feature cache,
primary records and `full-access-oracle-<participant>.json` receipts private.
The runner refuses to overwrite an existing aggregate or receipt.

## Matched-budget overlap

```bash
neureptrace bushmeg-oracle matched_overlap \
  --cache-dir "$BUSH_PRIVATE_RUN/features" \
  --output-dir "$BUSH_PRIVATE_RUN/controls"
```

Two balanced subsets E1 and E2 share no raw samples. Use the same source
classifier and target preprocessing in all four cells. Fit anchors on each
subset and score on both. The diagonal reuses trials. Subtract the mean of
the off-diagonal cells from the mean of the diagonal cells to measure the
[effect of reuse at fixed budget](https://github.com/FlorianPfaff/2026-12-NeuRepTrace-BushMEG/blob/2b3f886f9027d038325eeb5f441fe88060477ad5/results/bushmeg/task-controls/REPORT.md#L63-L74).
Keep the participant-level outputs private.

## Compatibility

| Existing command | Equivalent mode |
| --- | --- |
| `python -m neureptrace.bushmeg_full_access_oracle` | `full_access` |
| `neureptrace-bushmeg-protocol4-oracle` with `--include-oracle` | `alignment_debug` with `--include-oracle` |
| `python -m neureptrace.bushmeg_task_controls --stage oracle` or `--stage matched_overlap` | `matched_overlap` |

Historical overlap runs keep the Python alias `oracle_record`, the filename
`oracle-<participant>.json` and `stage=oracle`. Use `oracle_mode` to identify
the experiment in new results.

## Synthetic checks

```bash
python -m pytest -q tests/test_bushmeg_full_access_oracle.py \
  tests/test_bushmeg_protocol4_oracle.py tests/test_bushmeg_task_controls.py \
  tests/test_bushmeg_paired_protocols.py tests/test_bushmeg_protocol_controls.py
```
