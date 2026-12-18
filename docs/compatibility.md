# Compatibility and upgrades

Version 1.0.0 adopts the stable interfaces identified in 0.9.0. Pin the
version and record the environment when reproducing an analysis.

## Upgrading from 0.9.0

The supported commands, Python entry points and probability table format
are unchanged. Dataset checks and time-decoding validation now run in the
modules that implement them. Remove any imports of private patch modules.
If you use benchmark resume, allow for a first run with the new version to
rebuild cached stages.

## Supported commands

Use `neureptrace --list-commands` to see the support level of every command.
The JSON form, `neureptrace --list-commands --list-format json`, adds a
`stability` field to each command record. The main `neureptrace` executable
and `python -m neureptrace` expose the same dispatcher. Existing standalone
`neureptrace-<name>` scripts have the status of the corresponding command.

| Purpose | Stable names |
| --- | --- |
| Installation and examples | `doctor`, `check`, `env`, `demo` |
| Data preparation and checks | `dataset`, `dataset-config`, `validate-dataset-config`, `validate-manifest` |
| Fitting | `neural-decode`, `mne-time-decode`, `benchmark` |
| Forecast validation and inference | `validate-observations`, `observation-schema`, `evidence` |

Every other command is experimental. This includes the dataset-specific
research protocols, legacy decoder variants, foundation-model experiments
and temporal state workflows. They remain available, but flags, defaults
and outputs can change between minor versions. An optional backend's
checkpoint format and third-party model catalogue can change independently
of our command syntax.

## Supported Python interfaces

The following imports and their documented keyword arguments form the
Python compatibility commitment. See the [API overview](api-overview.md)
for a runnable example.

| Module under `neureptrace` | Stable entry points |
| --- | --- |
| `decoding` | `make_decoder`, `predict_emission_probabilities` |
| `neural_decode` | `evaluate_neural_decoders` |
| `observations` | `ProbabilityObservationTable.from_decoded_fold`, `ProbabilityObservationTable.to_csv` |
| `observation_schema` | `read_validated_probability_observations`, `validate_probability_observations` |
| `evidence_scores` | `score_evidence` |
| `evidence_refits` | `permutation_refits`, `neural_refits` |
| `evidence_statistics` | `infer_evidence` |
| `evidence` | `analyze_evidence` and the result's `write` method |

During 1.x, existing documented arguments, required observation fields,
class-column ordering and the meaning of reported gain components will
remain supported. New optional arguments, commands and output columns may
be added. Select columns by name and ignore unknown manifest keys. We
will announce deprecations in release notes, warn for at least one minor
release and defer removals to a major release. Invalid inputs may be
rejected immediately when necessary for correct results. Corrections
that can change numerical results will be documented.

Private helpers, other Python symbols, the legacy `reptrace` compatibility
namespace, exact text reports, plot formatting, cached files and pickled
estimators are outside this guarantee. A stable interface does not ensure
bitwise agreement across different libraries, hardware or random seeds.

## Migrating from 0.1.x

- **Invalid forecasts.** A classifier must return one row per trial and
  one column per class. Check the original predictions if a row is
  nonfinite, has negative mass or fails to sum to one. The standard
  emission helper accepts floating-point error up to `1e-6` and
  renormalizes within that tolerance. A failed row now raises an error.
  In particular, Gaussian naïve Bayes can fail in a completely constant
  training window. Inspect the input or choose a prespecified alternative
  model before repeating the analysis.
- **Identifiers.** Treat participant, trial and class identifiers as text
  when reading observation files. `001`, `1` and `NA` name distinct values.
  Use an empty cell for missing identifiers. If an earlier export has
  already merged IDs, regenerate it from the original metadata. The
  same rules apply to custom label, group, run, trial and permutation
  block columns. Use exact group names for `outer_test_groups`. A shorthand
  that could select two different participants now raises an error.
- **Custom refits.** Retain the same data preparation, task, feature and
  normalization settings on every draw. Refit learned transformations
  inside the allowed training fold. Their fitted hashes can change.
  The software checks supplied fields. It cannot verify undeclared
  steps in a custom callback.
- **Benchmark resume.** The first run after upgrading recomputes legacy
  outputs. Keep the completion records with their CSVs. A missing,
  changed or incomplete stage is recomputed. See
  [benchmarking](benchmarking.md) for the inputs to this check.
- **Installed example.** Run `neureptrace demo --condition-on-hand --permutations 9`
  from a writable directory. The source example continues to work.
  Nine draws check installation and have a minimum attainable p-value
  of 0.1.
