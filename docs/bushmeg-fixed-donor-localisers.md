# Fixed-donor BUSH-MEG localiser study

This retrospective experiment asks whether five extensively recorded donors
improve decoding for eighteen recipients with one or two localiser trials per
stimulus. It distinguishes **benefit over the same small target-only budget**
from **the performance gap relative to a full target localiser**. A transfer gain
alone does not establish that the full localiser can be replaced.

The executable specification is
[`fixed_donor_localisers.json`](https://github.com/IPS-Stuttgart/NeuRepTrace/blob/bea4f99c2ca5f0e582e7f69f4bfb784d316e2fde/configs/bush_meg/fixed_donor_localisers.json).
The runner is [`bushmeg_localiser_run.py`](https://github.com/IPS-Stuttgart/NeuRepTrace/blob/bea4f99c2ca5f0e582e7f69f4bfb784d316e2fde/experiments/bushmeg_localiser_run.py);
the cohort and trial-selection logic are in
[`bushmeg_localiser_design.py`](https://github.com/IPS-Stuttgart/NeuRepTrace/blob/bea4f99c2ca5f0e582e7f69f4bfb784d316e2fde/experiments/bushmeg_localiser_design.py).
No numerical result is implied by these instructions.

## Frozen design

The donor bank is participants **1, 9, 24, 26 and 27**; its eighteen-person
complement is the recipient cohort. The bank was selected using design seed
20261214 without consulting new scores. Each donor contributes 45 trials for
each of 16 exported stimulus codes: 720 trials per donor, 3,600 in total.

For each recipient, the final exported sample-clock group, ordinal 4, supplies
144 fixed evaluation trials, nine per code. The other four groups supply
576 potential fitting trials, 36 per code. Every method and budget scores the
same evaluation rows. Donor data never include recipient trials.

Classical budgets are **1, 2, 4, 8, 16, 24 and 36 trials per code**. The primary
calibration policy takes the first complete sixteen-stimulus mini-blocks in
export order. That order is a chronology proxy until original acquisition order
is independently checked. The sensitivity policy uses five nested random draws,
seeds 0–4, from the same non-test pool. It is not a short initial acquisition.
The primary contrast is equal-domain pooling minus target-only logistic at
the chronological two-trial budget; the one-trial contrast is secondary.

### Protocol and access table

| Fit | Source access | Recipient fitting access | Role |
| --- | --- | --- | --- |
| P1, strict source-only logistic | The fixed five donors; source-fitted common whitening and scale | None | Benefit without recipient calibration |
| P2, matched unlabelled whitening | The same fitted P1 classifier and source scale | 16k non-test baseline records; a label-blind draw for the random policy | Unlabelled adaptation control |
| P3, equal-domain pooling | All five donors with their permitted transforms | The same `C(k)` signals and labels as `T(k)`; half the total classifier loss weight | Primary transfer procedure |
| P3, Procrustes source readout | Donor class anchors, source template and labelled source readout training | `C(k)` determines recipient whitening, scale and class-mean alignment | Alignment comparator |
| `T(k)`, full-feature target logistic | None | Only `C(k)` for preprocessing and classifier fitting | Matched small-budget reference |
| Target-only shrinkage LDA | None | Only `C(k)`; the nearest-centroid fallback is retained at one trial per code | Stronger target-only alternative |
| P4, full-target logistic | None | All 576 non-test target trials, 36 per code | Full-budget reference on the same test rows |

The target-only class-mean-span model is a mechanism control; full-target
shrinkage LDA is a further reference. At budget 36, target logistic and P4 use
the same fitting rows and must agree numerically. The separate full-access
oracle O uses scored labels and is excluded from replacement-performance claims.
P4 here always means the independent full-target reference, regardless of
[legacy oracle command numbering](bushmeg-paired-oracle-diagnostics.md).

The classical response features use four DCT coefficients in each of five
100 ms windows centred at 88, 136, 184, 232 and 280 ms. Classical whitening
additionally uses baseline means from **−350 to −50 ms**, from permitted rows
only. Target preprocessing, scaling and alignment never use evaluation rows.
Logistic fitting retains a free intercept, `C=1`, balanced effective total
weight 128; source and target receive weight 64 each for equal-domain pooling.

The exploratory neural extension uses the **Braindecode ATCNet backend** at
chronological budgets one and two, with model seed 13. It fits the donor model,
independently fine-tunes a clone for each recipient/budget, and trains matched
target-only ATCNet models from scratch. The fixed settings are **20 source,
20 adaptation and 80 target-only epochs**. They are exploratory settings,
without target validation, early stopping or an implemented donor-only tuning
procedure. Transfer keeps the donor channel scaler frozen; target-only scaling
uses only its calibration trials. The raw input is the union of the five
response supports: 176 samples, approximately 38–330 ms at 600 Hz.
Because classical methods additionally use prestimulus information for
whitening, these comparisons concern complete fitted procedures; they do not
isolate architecture effects.

## Run on the private data host

Use the pinned environment in
[`bushmeg-fixed-donor-localisers.yml`](https://github.com/IPS-Stuttgart/NeuRepTrace/blob/bea4f99c2ca5f0e582e7f69f4bfb784d316e2fde/.github/workflows/bushmeg-fixed-donor-localisers.yml).
It checks the installed packages, CUDA and CuPy before execution. The workflow
shares the existing neural-control concurrency group without cancelling running
work. CPU execution is available with `--device cpu`; production neural fits are
intended for the configured GPU host.

Set these paths to appropriate locations on that host. `BUSH_MEG_DATA_DIR`
must contain the complete main cohort's `Part*Data.mat` recordings; optional
cue recordings use `Part*CueData.mat`. Without an explicit path, discovery
checks the established runner dataset roots. A bad explicit path fails instead
of silently selecting a different dataset.

```bash
export BUSH_MEG_DATA_DIR=/private/datasets/bushmeg
export BUSH_LOCALISER_PRIVATE=/private/analysis/fixed-donor-localisers
export BUSH_LOCALISER_PUBLIC=/shareable/analysis/fixed-donor-localisers
export BUSH_LOCALISER_REGISTRY=/private/analysis/localiser-provenance
export PYTHONPATH=src:experiments

localiser_args=(--device cuda --private-dir "$BUSH_LOCALISER_PRIVATE" --output-dir "$BUSH_LOCALISER_PUBLIC")

python -m pytest -q experiments/test_bushmeg_localiser_*.py
python experiments/bushmeg_localiser_run.py prepare "${localiser_args[@]}"
python experiments/bushmeg_localiser_provenance.py \
  --registry-dir "$BUSH_LOCALISER_REGISTRY" \
  --output "$BUSH_LOCALISER_PUBLIC/provenance.json"

python experiments/bushmeg_localiser_run.py classical --policies chronological "${localiser_args[@]}"
python experiments/bushmeg_localiser_run.py report --policies chronological --stages classical "${localiser_args[@]}"
python experiments/bushmeg_localiser_run.py neural --policies chronological "${localiser_args[@]}"
python experiments/bushmeg_localiser_run.py report --policies chronological "${localiser_args[@]}"
python experiments/bushmeg_localiser_run.py classical --policies random "${localiser_args[@]}"
python experiments/bushmeg_localiser_run.py finish "${localiser_args[@]}"
```

Run these commands from the repository root. Add `--endpoints passive` to the
shared argument array for a passive-only run. By default, passive and eligible
cue endpoints are reported separately. Both endpoints receive predictions from
the same fitted model; cue labels do not enter fitting or model selection.
Visible-cue performance does not itself establish replay or covert decoding.

Private storage contains feature caches, trial memberships, raw memmaps and
model checkpoints. The raw loader holds one MAT recording at a time; the neural
runner concatenates only the five donors, not all 23 people. The raw cache and
neural checkpoints use input/code/environment identities and private atomic
writes. Keep private directories separate from the public output path. Never
upload raw arrays, populated registries, trial indices, probability tables or
model weights as public artifacts.

## Provenance checks

The optional registries and their field definitions are documented alongside
the [header-only templates](https://github.com/IPS-Stuttgart/NeuRepTrace/blob/bea4f99c2ca5f0e582e7f69f4bfb784d316e2fde/configs/bush_meg/localiser_provenance/README.md).
Copy those templates to private storage before entering actual records.

The photograph audit expects 23×16 person/code cells and rejects missing,
duplicate or conflicting mappings. A stable provider image ID is registry
evidence, not independent verification. Supplied SHA-256 values are reported
separately; optional `--asset-root` checks actual local asset bytes. Even byte
identity does not verify which image was displayed at each event.

The session audit requires actual ISO acquisition dates and distinct session
IDs before counting repeated localisers for a person. Two files, main/cue tasks
in one visit, and two session IDs on one date do not suffice. The separate
nine-object archive must have a different stimulus-set key and cannot establish
repeat sessions for the sixteen-code study. Subset evidence is reported with
its participant count; source documents and recording linkage remain separate
checks. No longitudinal decoder is run by this audit.

Absent or header-only registries produce `unknown` and exit successfully so
exploratory code-level evaluation can proceed with its limitations visible.
Incomplete or inconsistent supplied evidence produces an aggregate diagnostic
and exit code 2. Public audit JSON contains status strings, aggregate counts and
registry hashes, without participant IDs, dates, image IDs or evidence references.

## Reporting and remaining gates

`report` can emit a completeness-only receipt while fits remain missing;
`finish` requires every planned score. A missing method, budget, calibration
seed, recipient or endpoint cannot silently disappear from the denominator.
The report contains `curves.csv`, `participant_metrics.csv`,
`participant_effects.csv`, `paired_contrasts.csv`, `margin_sensitivity.csv`,
`trial_savings.csv`, `cost_estimates.csv`, `REPORT.md`, `completeness.json` and
`report_metadata.json`. Completed reports also render learning curves, paired
recipient effects and acquisition-cost illustrations as PNG, PDF and SVG.

Random draws are averaged within recipients before paired contrasts and
10,000-draw recipient bootstrap intervals. Inference is conditional on the
fixed donor bank. The complete reference is **36 fitting trials/code plus nine
separate evaluation trials**, rather than a model trained on all 45 and tested
on overlapping rows. Trial-savings brackets use measured budgets without
extrapolating. Cost illustrations count donors and recipient evaluation data
explicitly and do not claim measured scanner-time savings.

The remaining interpretation gates are shared photograph mapping, original
acquisition chronology, raw-to-export preprocessing access, and timing/retention
evidence for conversion to scanner minutes. The authors have not approved an
acceptable-loss margin: **2/5/10 percentage points are descriptive sensitivity
values**, not a pass/fail criterion or an equivalence/noninferiority claim.
Longitudinal work needs its own verified session/stimulus/recording manifest and
separate design. Record an actual execution receipt and complete paired results
before marking the fixed-donor experiment complete.
