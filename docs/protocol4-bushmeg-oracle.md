# BUSH-MEG alignment diagnostics

Use `alignment_debug` to compare source-LOSO projections with access to
scored target labels or label-derived anchors. The available methods are
Procrustes, hyperalignment, MCCA and contrastive alignment. The
[`full_access` mode](bushmeg-paired-oracle-diagnostics.md) reproduces the
manuscript's O experiment on its frozen split.

## Run the comparison

```bash
export BUSH_MEG_DATA_DIR=/path/to/Bush_MEG-Data/MEG-Data

neureptrace bushmeg-oracle alignment_debug \
  configs/bush_meg/protocol4_oracle_response_window_c.yml \
  --include-oracle \
  --methods procrustes,hyperalignment,mcca,contrastive \
  --out-dir results/bush_meg/alignment_debug
```

The `--include-oracle` flag is required. The legacy command
`neureptrace-bushmeg-protocol4-oracle` accepts the same options. The Python
name `run_bushmeg_protocol4_oracle` remains an alias of `run_alignment_debug`.

## Read the results

The command writes one directory per method and the aggregate files
`summary.csv`, `predictions.csv`, `inner_cv.csv`, `method_metadata.csv` and
`provenance.json`. Keep participant-level results private.

Rows carry `protocol=O`, `oracle_mode=alignment_debug` and
`generalization_estimate=false`. Existing readers can still use
`protocol_category=4`, `protocol_name=oracle_target_calibrated_alignment`,
`uses_target_labels_for_fitting=true` and `debug_upper_bound=true`.
The legacy numeric selector identifies a diagnostic. The paper's P4 uses
a separate target-only training pool.

In the all-protocols runner, use `--protocols O --methods oracle_alignment_debug --include-oracle`
with the bundled all-protocols configuration for the three registered
class-mean methods. Older scripts can still use `--protocols 4` and the
`protocol4_oracle_debug` group. Reports keep the raw diagnostic scores in
`summary.csv` and exclude them from benchmark rankings and plots.
