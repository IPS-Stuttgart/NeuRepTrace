# Private provenance registry templates

These CSV files intentionally contain only column headers. Copy them to a private
directory before adding participant-linked mappings, acquisition dates or evidence
references. Do not commit populated registries or upload them as workflow artifacts.
The audit publishes aggregate counts, fixed status strings and whole-file hashes.

## Photograph mapping

`photograph_mapping.csv` needs exactly one row for each of the 23 planned
participants and each of the 16 exported stimulus codes: 368 rows. Required columns
are `participant,code,physical_image_id,evidence_ref`. Participant and code values
must be the identifiers in the prepared study; the CLI defaults to codes 1–16 and
accepts an explicit `--codes` list if the export uses another set.

Use a stable provider identifier or a SHA-256 digest for `physical_image_id`.
The same code must identify the same image across people; one image must not be
assigned to multiple codes. An evidence reference identifies the source used to
populate the row. Its presence does not mean that source was independently read
or verified by this program.

The optional `asset_sha256` column supplies an explicit file digest. A bare
64-character hexadecimal digest or `sha256:<digest>` in `physical_image_id` also
counts as a supplied digest. Supplied digests are stronger registry evidence than
provider IDs alone, but remain unverified declarations until actual asset bytes
are checked. For that check, supply `asset_path` relative to a private
`--asset-root`; the audit recomputes SHA-256 and rejects paths outside that root.
Byte identity does not by itself verify the stimulus presentation log.

## Recording sessions

`sessions.csv` requires
`participant,session_id,acquisition_date,task,stimulus_set_id,evidence_ref`.
Dates use the exact form `YYYY-MM-DD`. One row describes one session/task, so
main and cue files from the same visit share a session ID and acquisition date.
Within a participant, one session ID cannot have conflicting dates.

Use `main` for the localiser task unless passing `--localiser-task`. The default
sixteen-code study key is `bushmeg_16_codes`; this is a local registry label, not a
claimed provider identifier. Override it with `--study-stimulus-set-id` when using
another explicit registry key. Label the separate nine-object archive with a
different key. Rows belonging to any other stimulus set are counted separately
and cannot establish repeat visits for the sixteen-code study.

A repeated-localiser candidate requires the same person, task and study stimulus
set on at least two distinct session IDs and two distinct actual dates. Two files,
two tasks in one session, or two session IDs on one date are insufficient. Valid
rows for a subset of people are reported as a subset, never as cohort-wide
longitudinal evidence. Recording linkage, source documents and cross-session
stimulus identity still need their own checks before a longitudinal experiment.

## Audit status

Missing files and valid header-only templates return `unknown` with exit code 0.
A complete, internally consistent registry returns `consistent`; this status
does not mean all sources or recording claims were independently verified.
Incomplete photograph coverage returns `incomplete`. Conflicting, malformed or
invalid supplied study rows return `inconsistent`. The latter two statuses write
the public diagnostic report and return exit code 2.

```bash
python experiments/bushmeg_localiser_provenance.py \
  --registry-dir /private/study/provenance \
  --output /shareable/study/provenance.json
```
