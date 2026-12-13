# Predictive evidence

Use the [Python example](../api-overview.md#from-epochs-to-evidence-in-python)
to start with a fitted decoder. The [evidence guide](../evidence.md) explains
what each comparison measures and how to check its assumptions.

## Analysis and reporting

Pass a canonical trial-level DataFrame as `observations`. The default
analysis reports descriptive log-score gain in bits per forecast against
a uniform reference. Supply the scoring arguments below directly as keyword
arguments to `analyze_evidence`.

The returned `EvidenceResult` contains the endpoint table, individual
participant effects, descriptive time courses and a manifest. Join
`subject_effects` to `endpoints` on `endpoint` to recover each contrast's
definition. The `write` method takes an output directory as a
`pathlib.Path`. Set `plot=True` to include the time courses in the report.

::: neureptrace.evidence.analyze_evidence
    options:
      heading_level: 3

::: neureptrace.evidence.EvidenceResult
    options:
      heading_level: 3
      members: [write]
      show_if_no_docstring: true

## Scoring options

Choose at most one comparator. Use `prior` for externally specified class
probabilities, `reference` for matched held-out predictions, or
`reference_decoder` for a single comparator condition in the input.
`windows` takes triples of name, start and stop in seconds.
`contrasts` takes ordered pairs of names, with the second window subtracted
from the first. Individual test bins join the family by default when no
windows are specified, or explicitly with `include_times=True`.

::: neureptrace.evidence_scores.score_evidence
    options:
      heading_level: 3

::: neureptrace.evidence_scores.EvidenceScores
    options:
      heading_level: 3

## Permutation refits

Both functions return an observed probability table, a single-use iterator
of refitted probability tables and a mutable manifest. Use `neural_refits`
for a dataset config or `permutation_refits` for a custom fit and predict
function. With `method="refit"`, pass `observed.frame` to `analyze_evidence`
and `refits=(draw.frame for draw in draws)` with the same permutation count.
After consumption, set `result.manifest["refit"] = manifest` before writing
the report to preserve the assignment hashes and block definitions.

See [trial exchangeability and calibration](../evidence-refits.md) before
choosing the block columns.

::: neureptrace.evidence_refits.neural_refits
    options:
      heading_level: 3

::: neureptrace.evidence_refits.permutation_refits
    options:
      heading_level: 3

## Participant-level inference

Use `scores.effects` from `score_evidence` for the participant-by-endpoint
matrix. The returned rows follow the order of `scores.endpoints`. Here
`null_effects` takes already scored matrices. Check the
[assumptions](../evidence-statistics.md) yourself when supplying this
lower-level function with a matrix that lacks split metadata.

::: neureptrace.evidence_statistics.infer_evidence
    options:
      heading_level: 3
