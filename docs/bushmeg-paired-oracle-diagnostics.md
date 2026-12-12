# Paired BUSH-MEG diagnostics: full-access O versus matched overlap

Both diagnostics deliberately allow evaluation-label access. Neither estimates
generalization; do not add them to P1–P4 rankings or use them for method selection.

| Fit / evaluation | Full-access oracle O | Historical matched-budget overlap |
| --- | --- | --- |
| Source template, projections, classifier | All 720 labeled trials from each of the 22 other participants; no target rows | Same fixed aligned-source readout |
| Target whitening and RMS | All 720 trials | Separate non-test k=8 calibration (128 trials) |
| Target labeled anchors | All 720 trials, 45 per code | E1 or E2, k examples per code |
| Score | Exactly the primary E (144 trials, 9/code); all 144 reused | Four cells, E1/E2 anchor fit versus E1/E2 score; diagonal reuses trials |
| Output | One BA per participant, aggregate in percent | 2×2 BA matrix and matched overlap effect in percentage points |
| Status | Private-data execution pending | Historical diagnostic; not the full-access score |

The full-access calculation uses the source classifier, not a classifier refit
on target trials. The 23-person primary comparison is fixed: 16 codes,
720 trials/person, 144 evaluation trials/person, five k=8 seeds. P4 uses
only the target non-test pool and is distinct from O. The old
`bushmeg_protocol4_oracle` entry point is also not this experiment.

## Reproduce the full-access oracle

Ported from [the manuscript script](https://github.com/FlorianPfaff/2026-12-NeuRepTrace-BushMEG/blob/9e1b1d96ed0b84f4c9f44782327689b80ff5b9e9/reproducibility/review/full_access_oracle.py)
(blob `e1a02de1ae5dbaf36efe9f0a6c41303f7d6288f5`).
Use the frozen [published primary manifest](https://github.com/FlorianPfaff/2026-12-NeuRepTrace-BushMEG/blob/9e1b1d96ed0b84f4c9f44782327689b80ff5b9e9/results/bushmeg/run_manifest.json)
(blob `a812c71814903e26723575143c3b41c35fcc0e7e`) from the manuscript
checkout. This runner imports the PR's paired-protocol helpers (the manuscript
bundle called that module `bushmeg_protocol_pilot`). The paper's historical
summary helper is not present in the PR; the participant percentile bootstrap is
implemented here with the same documented 10,000 draws and seed 20261210,
using the `n/mean/lower95/upper95` summary schema.

From a NeuRepTrace package environment, with `PAPER_CHECKOUT` and
`BUSH_PRIVATE_RUN` set to the corresponding absolute paths:

```bash
python -m neureptrace.bushmeg_full_access_oracle \
  --cache-dir "$BUSH_PRIVATE_RUN/features" \
  --primary "$BUSH_PRIVATE_RUN/primary-k8" \
  --primary-manifest "$PAPER_CHECKOUT/results/bushmeg/run_manifest.json" \
  --private "$BUSH_PRIVATE_RUN/full-access-oracle" \
  --output "$PAPER_CHECKOUT/results/bushmeg/task-controls/full_access_oracle.json"
```

The runner validates source MAT digests stored in the cache against private
primary provenance, regenerates and checks the exact split manifests and
evaluation digests, and checks their three published digest sets. The private
primary fold receipts must contain all 115 original aligned-source scores;
each is replayed to absolute tolerance 1e-12 before its fold's O calculation.
A failure aborts without writing new receipts or an aggregate. A successful
calculation fits O only once per target, with the same source-only classifier
as its five replays, and writes the aggregate only after all folds complete.
The bootstrap resamples participants, not calibration seeds or individual
trials. The source-digest check verifies the recorded MAT hashes, not the
contents of an independently modified NPZ; use the verified original cache.
Replay is a numerical check, not a claim that the PR and archived bundle are
byte-identical. Use the paper's pinned environment for archival replay.

The aggregate contains no participant IDs or row-level receipts. The private
directory holds `full-access-oracle-<participant>.json` files (the manuscript
script used the shorter `oracle-<participant>.json` prefix); only the aggregate
belongs in the manuscript repository. Use new paths for a rerun; the runner
will not overwrite an existing aggregate or matching receipt. Do not commit
private receipts, feature caches, or participant-linked primary records.
No private-data execution or score is asserted by this implementation.

## Historical overlap reproducibility

```bash
python -m neureptrace.bushmeg_task_controls --stage matched_overlap \
  --cache-dir "$BUSH_PRIVATE_RUN/features" --output-dir "$BUSH_PRIVATE_RUN/controls"
```

The old `--stage oracle` alias, `oracle_record` Python function alias,
`oracle-<participant>.json` filenames, JSON stage field and matched-overlap
score formula are retained for archived scripts. The new spelling
`matched_overlap` invokes exactly the same computation.

## Synthetic checks

```bash
python -m pytest -q tests/test_bushmeg_full_access_oracle.py \
  tests/test_bushmeg_task_controls.py tests/test_bushmeg_paired_protocols.py
```

The tests use only generated features, real trial counts and three synthetic
participants; they build actual primary fold receipts, verify source exclusion,
trace target whitening and labeled anchor rows, enforce identical evaluation
indices, verify replay failure and provenance tampering, check aggregate
privacy and bootstrap semantics, and exercise the historical CLI stage alias.
