"""Export reviewed BUSH-MEG report tables without private identifiers or trial data.

Run once for all track reports so each participant receives one random pseudonym
within that export. The mapping exists only in memory and is never persisted.
Only report CSVs are read; raw recordings, predictions and source manifests are
never copied. Missing or invalid reports produce fixed, nonidentifying status
codes. This is pseudonymization, not a claim that published scores are anonymous.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


METRICS = ("balanced_accuracy", "accuracy", "log_loss", "brier", "ece")
TIMINGS = ("fit_seconds", "predict_seconds", "peak_cuda_mib")
CONDITION = ("track", "protocol", "k", "scope")
PERSON_KEY = (*CONDITION, "participant", "model")
PAIR_KEY = (*PERSON_KEY, "baseline", "metric")
CONTRAST_KEY = (*CONDITION, "model", "baseline", "metric")
PERSON_COLUMNS = (
    "data_kind", *PERSON_KEY, "status", "n_expected_cells", "n_available_cells",
    "n_ok_cells", "n_segments", *METRICS, *TIMINGS,
)
PAIR_COLUMNS = (
    "data_kind", *PAIR_KEY, "unit", "n_cells", "n_segments", "model_value",
    "baseline_value", "difference",
)
CONTRAST_COLUMNS = (
    "data_kind", *CONTRAST_KEY, "unit", "n_expected_participants", "n_paired",
    "n_excluded", "mean_model", "mean_baseline", "mean_difference",
    "median_difference", "ci95_low", "ci95_high", "wins", "ties", "losses",
)
FAILURE_KEYS = ("data_kind", "kind", *CONDITION, "model", "baseline", "status")
FAILURE_COLUMNS = (*FAILURE_KEYS, "n_records")
TABLE_COLUMNS = {
    "participant_metrics": PERSON_COLUMNS,
    "paired_participants": PAIR_COLUMNS,
    "paired_contrasts": CONTRAST_COLUMNS,
}
OUTPUT_FILES = {
    *(f"{name}.csv" for name in TABLE_COLUMNS), "failure_counts.csv",
    "public_manifest.json", "report.md",
}
MODELS = {
    "raw_logistic", "dct_logistic", "dct_lda", "bandpower_logistic", "bandpower_lda",
    "eegnet", "eegnex", "eegtcnet", "ctnet", "atcnet", "shallownet", "basenet", "fbcnet",
}
ENUMS = {
    "data_kind": {"real", "synthetic"},
    "track": {"evoked", "spectral"},
    "protocol": {"source_only", "target_k", "target_full", "pooled_k"},
    "scope": {"original", "additional", "all"},
    "model": MODELS,
    "baseline": MODELS,
    "metric": set(METRICS),
    "unit": {"percentage_points", "native"},
}
COUNT_COLUMNS = {
    "k", "participant", "n_expected_cells", "n_available_cells", "n_ok_cells",
    "n_segments", "n_cells", "n_expected_participants", "n_paired", "n_excluded",
    "wins", "ties", "losses",
}


def _require(condition):
    if not bool(condition):
        # A fixed message ensures even direct API errors never quote source data.
        raise ValueError("Report validation failed")


def _numeric(frame, columns, *, empty=False):
    for column in columns:
        values = pd.to_numeric(frame[column].replace("", np.nan), errors="raise")
        _require((values.isna() | np.isfinite(values)).all())
        if not empty:
            _require(values.notna().all())
        frame[column] = values


def _read_table(directory, name, columns, kind):
    frame = pd.read_csv(directory / f"{name}.csv", keep_default_na=False)
    _require(set(columns).issubset(frame.columns))
    # Discard unknown columns before evaluating any of their contents.
    frame = frame.loc[:, list(columns)].copy()
    for column, choices in ENUMS.items():
        if column in frame:
            _require(frame[column].isin(choices).all())
    _require(frame.data_kind.eq(kind).all())
    integers = [column for column in frame if column in COUNT_COLUMNS]
    _numeric(frame, integers)
    for column in integers:
        values = frame[column]
        _require(((values >= 0) & (values <= 1_000_000_000) & (values % 1 == 0)).all())
        frame[column] = values.astype("int64")
    if "participant" in frame:
        _require(frame.participant.gt(0).all())
    return frame


def _validate_people(frame):
    _require(not frame.empty and not frame.duplicated(list(PERSON_KEY)).any())
    _require(frame.status.isin({"complete", "incomplete"}).all())
    _require(frame.n_expected_cells.gt(0).all())
    _require((frame.n_ok_cells <= frame.n_available_cells).all())
    _require((frame.n_available_cells <= frame.n_expected_cells).all())
    _require(((frame.n_segments > 0) & (frame.n_segments <= 5) & (frame.n_segments <= frame.n_expected_cells)).all())
    complete = frame.status.eq("complete")
    _require((complete == frame.n_ok_cells.eq(frame.n_expected_cells)).all())
    _numeric(frame, (*METRICS, *TIMINGS), empty=True)
    for column in METRICS:
        _require(frame.loc[complete, column].notna().all())
        _require(frame.loc[~complete, column].isna().all())
        maximum = 2 if column == "brier" else (np.inf if column == "log_loss" else 1)
        present = frame[column].dropna()
        _require(((present >= 0) & (present <= maximum)).all())
    for column in TIMINGS:
        _require(frame.loc[~complete, column].isna().all())
        _require(frame[column].dropna().ge(0).all())


def _same_number(left, right):
    if pd.isna(left) or pd.isna(right):
        return bool(pd.isna(left) and pd.isna(right))
    return math.isclose(float(left), float(right), rel_tol=1e-8, abs_tol=1e-9)


def _validate_pairs(people, pairs, contrasts):
    _require(not pairs.duplicated(list(PAIR_KEY)).any())
    _require(not contrasts.duplicated(list(CONTRAST_KEY)).any())
    _numeric(pairs, ("model_value", "baseline_value", "difference"))
    _numeric(contrasts, ("mean_model", "mean_baseline", "mean_difference", "median_difference", "ci95_low", "ci95_high"), empty=True)
    person_lookup = {tuple(row[key] for key in PERSON_KEY): row for row in people.to_dict("records")}
    for row in pairs.to_dict("records"):
        _require(row["model"] != row["baseline"])
        multiplier = 100 if row["metric"] in {"accuracy", "balanced_accuracy"} else 1
        _require(row["unit"] == ("percentage_points" if multiplier == 100 else "native"))
        for model_field, value_field in (("model", "model_value"), ("baseline", "baseline_value")):
            key = tuple(row[name] if name != "model" else row[model_field] for name in PERSON_KEY)
            person = person_lookup.get(key)
            _require(person is not None and person["status"] == "complete")
            _require(person["n_ok_cells"] == row["n_cells"] and person["n_segments"] == row["n_segments"])
            _require(_same_number(row[value_field], multiplier * person[row["metric"]]))
        _require(_same_number(row["difference"], row["model_value"] - row["baseline_value"]))

    contrast_identities = set(contrasts[list(CONTRAST_KEY)].itertuples(index=False, name=None))
    _require(set(pairs[list(CONTRAST_KEY)].itertuples(index=False, name=None)).issubset(contrast_identities))
    for row in contrasts.to_dict("records"):
        _require(row["model"] != row["baseline"])
        selected = people
        matched = pairs
        for name in CONDITION:
            selected = selected[selected[name].eq(row[name])]
        for name in CONTRAST_KEY:
            matched = matched[matched[name].eq(row[name])]
        planned = set(selected.participant)
        left = selected[selected.model.eq(row["model"])]
        right = selected[selected.model.eq(row["baseline"])]
        _require(bool(planned) and set(left.participant) == planned and set(right.participant) == planned)
        complete = set(left.loc[left.status.eq("complete"), "participant"]) & set(right.loc[right.status.eq("complete"), "participant"])
        _require(set(matched.participant) == complete)
        _require(row["n_expected_participants"] == len(planned))
        _require(row["n_paired"] == len(complete) and row["n_excluded"] == len(planned - complete))
        accuracy = row["metric"] in {"accuracy", "balanced_accuracy"}
        _require(row["unit"] == ("percentage_points" if accuracy else "native"))
        differences = matched.difference.to_numpy(dtype=float)
        beneficial = differences if accuracy else -differences
        ties = np.isclose(beneficial, 0, atol=1e-10, rtol=0)
        _require(row["wins"] == int(((beneficial > 0) & ~ties).sum()))
        _require(row["ties"] == int(ties.sum()))
        _require(row["losses"] == int(((beneficial < 0) & ~ties).sum()))
        expected = {
            "mean_model": matched.model_value.mean(), "mean_baseline": matched.baseline_value.mean(),
            "mean_difference": matched.difference.mean(), "median_difference": matched.difference.median(),
        }
        for name, value in expected.items():
            _require(_same_number(row[name], value))
        low, high = row["ci95_low"], row["ci95_high"]
        if len(complete) < 2:
            _require(pd.isna(low) and pd.isna(high))
        else:
            _require(np.isfinite(low) and np.isfinite(high) and low <= high)
            _require(low >= differences.min() - 1e-8 and high <= differences.max() + 1e-8)


def _read_failures(directory, kind):
    required = (*FAILURE_KEYS, "participant")
    frame = pd.read_csv(directory / "failures.csv", keep_default_na=False)
    _require(set(required).issubset(frame.columns))
    frame = frame.loc[:, list(required)].copy()
    _require(frame.data_kind.eq(kind).all())
    for name in ("track", "protocol", "model"):
        _require(frame[name].isin(ENUMS[name]).all())
    _require(frame.kind.isin({"fit", "pair_exclusion"}).all())
    fit = frame.kind.eq("fit")
    _require(frame.loc[fit, "status"].isin({"error", "infeasible", "not_run", "missing"}).all())
    _require(frame.loc[fit, "scope"].eq("").all() and frame.loc[fit, "baseline"].eq("").all())
    _require(frame.loc[~fit, "status"].eq("incomplete").all())
    _require(frame.loc[~fit, "scope"].isin(ENUMS["scope"]).all())
    _require(frame.loc[~fit, "baseline"].isin(MODELS).all())
    _numeric(frame, ("k", "participant"))
    _require(((frame.k >= 0) & (frame.k % 1 == 0) & (frame.k <= 1_000_000_000)).all())
    _require(((frame.participant > 0) & (frame.participant % 1 == 0) & (frame.participant <= 1_000_000_000)).all())
    frame[["k", "participant"]] = frame[["k", "participant"]].astype("int64")
    return frame


def _validate_failures(people, contrasts, failures):
    """Reconcile failure counts without reading or retaining private reasons."""
    _require(set(failures.participant).issubset(set(people.participant)))
    # The all-segment scope repeats the same fits already summarized under
    # original/additional; exclude it when counting actual scheduled fits.
    disjoint = people[people.scope.ne("all")].copy()
    _require(not disjoint.empty)
    keys = ["track", "protocol", "k", "participant", "model"]
    disjoint["failed_count"] = disjoint.n_available_cells - disjoint.n_ok_cells
    expected = disjoint.groupby(keys).failed_count.sum().to_dict()
    observed = failures[failures.kind.eq("fit")].groupby(keys).size().to_dict()
    _require(all(expected.get(key, 0) == value for key, value in observed.items()))
    _require(all(observed.get(key, 0) == value for key, value in expected.items()))

    exclusions = failures[failures.kind.eq("pair_exclusion")]
    exclusion_keys = [*PERSON_KEY, "baseline"]
    _require(not exclusions.duplicated(exclusion_keys).any())
    expected_exclusions = set()
    comparisons = contrasts[[*CONDITION, "model", "baseline"]].drop_duplicates()
    for row in comparisons.to_dict("records"):
        scoped = people
        for name in CONDITION:
            scoped = scoped[scoped[name].eq(row[name])]
        left = scoped[scoped.model.eq(row["model"])]
        right = scoped[scoped.model.eq(row["baseline"])]
        incomplete = set(left.loc[left.status.ne("complete"), "participant"]) | set(right.loc[right.status.ne("complete"), "participant"])
        for participant in incomplete:
            identity = {**row, "participant": participant}
            expected_exclusions.add(tuple(identity[name] for name in exclusion_keys))
    _require(set(exclusions[exclusion_keys].itertuples(index=False, name=None)) == expected_exclusions)


def _load_report(directory, kind):
    required_files = {"report_manifest.json", "failures.csv", *(f"{name}.csv" for name in TABLE_COLUMNS)}
    if not directory.is_dir() or not (directory / "report_manifest.json").is_file():
        return None, "missing_report"
    if not all((directory / name).is_file() for name in required_files):
        return None, "incomplete_report_files"
    try:
        # Inspect only the kind. Other manifest fields contain private paths and
        # hashes and are deliberately neither returned nor written to outputs.
        manifest = json.loads((directory / "report_manifest.json").read_text(encoding="utf-8"))
        _require(manifest.get("data_kind") == kind)
        tables = {name: _read_table(directory, name, columns, kind) for name, columns in TABLE_COLUMNS.items()}
        _validate_people(tables["participant_metrics"])
        _validate_pairs(tables["participant_metrics"], tables["paired_participants"], tables["paired_contrasts"])
        failures = _read_failures(directory, kind)
        people = tables["participant_metrics"]
        _validate_failures(people, tables["paired_contrasts"], failures)
        incomplete = people.status.ne("complete").any()
        _require(incomplete == bool(len(failures)))
        tables["failures"] = failures
        return tables, "usable_partial" if incomplete else "usable_complete"
    except Exception:
        # Never stringify a source/parser exception: it may contain an ID,
        # filename, path, participant hash, CSV payload, or private traceback.
        return None, "invalid_report"


def _markdown(manifest, contrasts):
    lines = [
        "# BUSH-MEG public benchmark results", "",
        f"Export status: **{manifest['status']}**. Data kind: **{manifest['data_kind']}**.", "",
        f"Usable reports: {manifest['reports_usable']} / {manifest['reports_requested']}. "
        f"Participants represented: {manifest['participants_represented']}. "
        f"Failed, infeasible, unattempted or missing fits: {manifest['fit_failure_records']}.", "",
        "Participant labels are random pseudonyms shared across these track reports. "
        "The mapping is not saved. Scores remain participant-level data; pseudonymization is not a guarantee of anonymity.", "",
        "Only complete repetition sets enter paired comparisons. The private reporter checks identical evaluation, "
        "access and temporal hashes before this exporter audits the participant means, pair counts and contrasts. "
        "Private hashes and source error text are excluded. Missing reports are explicit and cannot establish execution.", "",
        "## Balanced accuracy", "",
        "| Track | Protocol | k | Scope | Model | Baseline | Paired / planned | Difference (pp) | 95% descriptive interval (pp) |",
        "|---|---|---:|---|---|---|---:|---:|---|",
    ]
    def number(value):
        return f"{value:.3f}" if pd.notna(value) else "unavailable"

    for row in contrasts[contrasts.metric.eq("balanced_accuracy")].itertuples(index=False):
        lines.append(
            f"| {row.track} | {row.protocol} | {row.k} | {row.scope} | {row.model} | {row.baseline} | "
            f"{row.n_paired} / {row.n_expected_participants} | {number(row.mean_difference)} | "
            f"{number(row.ci95_low)} to {number(row.ci95_high)} |"
        )
    if contrasts.empty:
        lines += ["", "No audited paired contrasts are available."]
    lines += [
        "", "Intervals are descriptive participant bootstrap intervals. Repetitions and windows are not independent "
        "participants. Small pilot cohorts establish execution and cost, not a dependable architecture ranking.", "",
        "Participant score means use native scales. Paired accuracy and balanced accuracy use percentages and "
        "percentage-point differences; log loss, multiclass Brier score and ECE use native units. "
        "An empty value means unavailable, never zero.", "",
        "The artifact contains no original participant identifiers, mapping, trial membership, labels, predictions, "
        "raw arrays, input hashes, source paths or private exception messages.", "",
    ]
    if manifest["data_kind"] == "synthetic":
        lines += ["**Synthetic execution checks do not measure real-participant accuracy.**", ""]
    return "\n".join(lines)


def export_public(input_dirs: Sequence[Path | str], output_dir: Path | str, *, expected_data_kind="real"):
    """Export complete or failed-fit reports; safely describe unavailable inputs.

    An input missing any report file is unavailable as a whole: incomplete files
    cannot establish pairing. Complete report files may contain incomplete fits,
    which remain explicit. Unknown existing output files are refused so a broad
    artifact upload cannot accidentally include private leftovers.
    """
    _require(expected_data_kind in {"real", "synthetic"} and bool(input_dirs))
    directories = [Path(value).resolve() for value in input_dirs]
    output = Path(output_dir)
    _require(not output.is_symlink())
    resolved_output = output.resolve()
    _require(len(set(directories)) == len(directories))
    _require(all(resolved_output != source and source not in resolved_output.parents and resolved_output not in source.parents for source in directories))
    if output.exists():
        _require(output.is_dir() and all(item.name in OUTPUT_FILES and item.is_file() and not item.is_symlink() for item in output.iterdir()))

    loaded, reports = [], []
    for directory in directories:
        tables, status = _load_report(directory, expected_data_kind)
        reports.append({"report": len(reports) + 1, "status": status})
        if tables is not None:
            loaded.append(tables)
    tables = {
        name: pd.concat([report[name] for report in loaded], ignore_index=True) if loaded else pd.DataFrame(columns=columns)
        for name, columns in TABLE_COLUMNS.items()
    }
    # Input directories are complete reports, not overlapping result shards.
    # Refuse duplicated scientific rows without printing their private keys.
    for name, keys in (("participant_metrics", PERSON_KEY), ("paired_participants", PAIR_KEY), ("paired_contrasts", CONTRAST_KEY)):
        _require(not tables[name].duplicated(list(keys)).any())
    people = tables["participant_metrics"]
    private_ids = set(people.participant)
    # No order-preserving label, participant hash, user-provided seed or mapping
    # file: even row order is subsequently sorted by the new random labels.
    mapping = {participant: f"p_{secrets.token_hex(12)}" for participant in private_ids}
    _require(len(set(mapping.values())) == len(mapping))
    for name in ("participant_metrics", "paired_participants"):
        frame = tables[name]
        frame["participant"] = frame.participant.map(mapping)
        frame = frame.rename(columns={"participant": "participant_pseudonym"})
        sort_keys = ["track", "protocol", "k", "scope", "participant_pseudonym", "model"]
        if name == "paired_participants":
            sort_keys += ["baseline", "metric"]
        tables[name] = frame.sort_values(sort_keys).reset_index(drop=True)
    tables["paired_contrasts"] = tables["paired_contrasts"].sort_values(list(CONTRAST_KEY)).reset_index(drop=True)
    failures = pd.concat([report["failures"] for report in loaded], ignore_index=True) if loaded else pd.DataFrame(columns=(*FAILURE_KEYS, "participant"))
    if len(failures):
        counts = failures.groupby(list(FAILURE_KEYS), dropna=False, sort=True).size().reset_index(name="n_records")
    else:
        counts = pd.DataFrame(columns=FAILURE_COLUMNS)
    tables["failure_counts"] = counts
    fits = failures[failures.kind.eq("fit")]
    all_usable = len(loaded) == len(directories)
    all_complete = all(row["status"] == "usable_complete" for row in reports)
    disjoint = people[people.scope.ne("all")]
    manifest = {
        "schema_version": 1,
        "data_kind": expected_data_kind,
        "source_access": "real_private" if expected_data_kind == "real" else "synthetic",
        "status": "complete" if all_complete else ("partial" if loaded else "unavailable"),
        "reports_requested": len(directories), "reports_usable": len(loaded),
        "reports_unavailable": len(directories) - len(loaded), "reports": reports,
        "all_reports_structurally_usable": all_usable,
        "all_reported_fits_complete": bool(loaded) and all_complete,
        "participants_represented": len(private_ids),
        "participant_model_rows": len(people),
        "complete_participant_model_rows": int(people.status.eq("complete").sum()),
        "incomplete_participant_model_rows": int(people.status.eq("incomplete").sum()),
        "paired_metric_rows": len(tables["paired_participants"]),
        "contrast_metric_rows": len(tables["paired_contrasts"]),
        "fit_cells_expected_in_usable_reports": int(disjoint.n_expected_cells.sum()),
        "fit_cells_available_in_usable_reports": int(disjoint.n_available_cells.sum()),
        "fit_cells_ok_in_usable_reports": int(disjoint.n_ok_cells.sum()),
        "fit_cells_absent_in_usable_reports": int((disjoint.n_expected_cells - disjoint.n_available_cells).sum()),
        "fit_failure_records": len(fits),
        "fit_status_counts": {status: int(fits.status.eq(status).sum()) for status in ("error", "infeasible", "not_run", "missing")},
        "pair_exclusion_records": int(failures.kind.eq("pair_exclusion").sum()),
        "participant_identifiers": "random_pseudonyms_shared_within_this_export",
        "pseudonym_mapping_saved": False, "trial_data_included": False,
        "private_hashes_paths_and_errors_included": False,
        "pairing_audit": "private_reporter_hash_checks_then_public_count_and_score_consistency_checks",
        "real_participant_scores_available": expected_data_kind == "real" and bool(people.status.eq("complete").any()),
        "artifacts": sorted(OUTPUT_FILES),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="public-export-", dir=output.parent) as stage_name:
        stage = Path(stage_name)
        for name, frame in tables.items():
            frame.to_csv(stage / f"{name}.csv", index=False)
        (stage / "report.md").write_text(_markdown(manifest, tables["paired_contrasts"]), encoding="utf-8")
        (stage / "public_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        output.mkdir(exist_ok=True)
        # Replace links/files atomically; never follow an existing destination.
        for name in sorted(OUTPUT_FILES - {"public_manifest.json"}) + ["public_manifest.json"]:
            os.replace(stage / name, output / name)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, action="append", nargs="+", required=True, help="One or more private report directories; this option may be repeated")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-data-kind", choices=("real", "synthetic"), default="real")
    args = parser.parse_args(argv)
    try:
        manifest = export_public([path for group in args.input_dir for path in group], args.output_dir, expected_data_kind=args.expected_data_kind)
    except Exception:
        print("Public export failed validation; private diagnostics were withheld.", flush=True)
        return 2
    print(f"Public export status={manifest['status']}; usable_reports={manifest['reports_usable']}/{manifest['reports_requested']}; fit_failures={manifest['fit_failure_records']}", flush=True)
    return 0 if manifest["all_reports_structurally_usable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
