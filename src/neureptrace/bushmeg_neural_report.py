"""Summarize frozen BUSH-MEG neural benchmark cells without treating repeats as people.

This module reads local benchmark outputs. It never loads recordings, fits a
decoder, or publishes participant identifiers. Bootstrap intervals describe the
observed participants; overlapping source-training folds prevent an independent-
sample interpretation of cross-participant transfer results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

CONDITION_KEYS = ["track", "protocol", "k"]
REPEAT_KEYS = ["participant", "segment", "calibration_seed", "model_seed"]
CELL_KEYS = [*CONDITION_KEYS, *REPEAT_KEYS, "model"]
PAIR_CHECKS = ["evaluation_sha256", "access_sha256", "temporal_sha256", "n_test", "split_role"]
OPTIONAL_PAIR_HASHES = ("whitening_sha256",)
METRICS = ("balanced_accuracy", "accuracy", "log_loss", "brier", "ece")
TIMINGS = ("fit_seconds", "predict_seconds", "peak_cuda_mib")
STATUSES = {"ok", "error", "infeasible", "not_run", "missing"}
DEFAULT_BASELINES = ("raw_logistic", "dct_logistic")
SCORE_COLUMNS = [
    *CONDITION_KEYS,
    "scope",
    "participant",
    "model",
    "status",
    "n_expected_cells",
    "n_available_cells",
    "n_ok_cells",
    "n_segments",
    *METRICS,
    *TIMINGS,
]
PAIRED_COLUMNS = [
    *CONDITION_KEYS,
    "scope",
    "participant",
    "model",
    "baseline",
    "metric",
    "unit",
    "n_cells",
    "n_segments",
    "model_value",
    "baseline_value",
    "difference",
]
CONTRAST_COLUMNS = [
    *CONDITION_KEYS,
    "scope",
    "model",
    "baseline",
    "metric",
    "unit",
    "n_expected_participants",
    "n_paired",
    "n_excluded",
    "mean_model",
    "mean_baseline",
    "mean_difference",
    "median_difference",
    "ci95_low",
    "ci95_high",
    "wins",
    "ties",
    "losses",
]
FAILURE_COLUMNS = [
    "kind",
    *CONDITION_KEYS,
    "scope",
    *REPEAT_KEYS,
    "model",
    "baseline",
    "status",
    "n_expected_cells",
    "n_missing_model",
    "n_failed_model",
    "n_missing_baseline",
    "n_failed_baseline",
    "reason",
]


@dataclass(frozen=True)
class BenchmarkReport:
    """Tables ready for local CSV export; accuracy contrasts use percentage points."""

    participant_metrics: pd.DataFrame
    paired_participants: pd.DataFrame
    paired_contrasts: pd.DataFrame
    failures: pd.DataFrame
    data_kind: str
    unavailable_baselines: tuple[str, ...]


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    if isinstance(value, Integral):
        result = int(value)
    elif isinstance(value, Real) and math.isfinite(value) and float(value).is_integer() and abs(value) < 2**53:
        result = int(value)
    elif isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value):
        result = int(value)
    else:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    if result < minimum or result > np.iinfo(np.int64).max:
        raise ValueError(f"{name} must be an integer >= {minimum} within int64 range")
    return result


def _normalize_keys(frame):
    data = frame.copy()
    missing = set(CELL_KEYS) - set(data.columns)
    if missing:
        raise ValueError(f"Missing benchmark cell columns: {sorted(missing)}")
    for column in ("track", "protocol", "model"):
        if not data[column].map(lambda v: isinstance(v, str) and bool(v.strip()) and v == v.strip()).all():
            raise ValueError(f"{column} must contain nonempty, unpadded strings")
    for column, minimum in (("k", 0), ("participant", 1), ("segment", 0), ("calibration_seed", -1), ("model_seed", 0)):
        data[column] = data[column].map(lambda value: _integer(value, column, minimum)).astype("int64")
    if data.duplicated(CELL_KEYS).any():
        raise ValueError("Duplicate benchmark cells: each model may have only one row for a participant and repetition")
    return data


def validate_cells(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate complete cell identities, statuses, score ranges and pairing metadata."""
    if frame.empty:
        raise ValueError("No benchmark cells were supplied")
    data = _normalize_keys(frame)
    required = {"status", "split_role", *PAIR_CHECKS, *METRICS}
    if missing := required - set(data.columns):
        raise ValueError(f"Missing benchmark result columns: {sorted(missing)}")
    if not data["status"].isin(STATUSES).all():
        raise ValueError(f"Cell status must be one of {sorted(STATUSES)}")
    if not data["split_role"].isin({"original", "rotation"}).all():
        raise ValueError("split_role must be original or rotation")
    roles = data.groupby(["participant", "segment"], sort=False)["split_role"].nunique()
    if (roles != 1).any():
        raise ValueError("A participant segment has conflicting split_role values")
    originals = data[data["split_role"] == "original"].groupby("participant")["segment"].nunique()
    if (originals > 1).any():
        raise ValueError("A participant has more than one original held-out segment")
    if "error" not in data:
        data["error"] = ""
    data["error"] = data["error"].fillna("").astype(str)
    successful = data["status"] == "ok"
    for column in PAIR_CHECKS[:3]:
        data[column] = data[column].fillna("")
        valid = data[column].map(lambda v: isinstance(v, str) and bool(re.fullmatch(r"[0-9a-f]{64}", v)))
        if not valid[successful].all():
            raise ValueError(f"Successful cells must contain a complete lowercase {column}")
        if not (valid | data[column].eq("")).all():
            raise ValueError(f"Invalid {column} in an incomplete cell")
    for column in OPTIONAL_PAIR_HASHES:
        if column in data:
            data[column] = data[column].fillna("")
            valid = data[column].map(lambda v: isinstance(v, str) and (v == "" or bool(re.fullmatch(r"[0-9a-f]{64}", v))))
            if not valid.all():
                raise ValueError(f"Invalid optional preprocessing digest {column}")
    data["n_test"] = pd.to_numeric(data["n_test"], errors="coerce")
    if not np.isfinite(data.loc[successful, "n_test"]).all():
        raise ValueError("Successful cells need finite n_test")
    known_n = data["n_test"].notna()
    data.loc[known_n, "n_test"] = data.loc[known_n, "n_test"].map(lambda value: _integer(value, "n_test", 1))
    for column in METRICS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        values = data.loc[successful, column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Successful cells must contain finite {column}")
        upper = 2 if column == "brier" else (np.inf if column == "log_loss" else 1)
        if np.any(values < -1e-12) or np.any(values > upper + 1e-12):
            raise ValueError(f"Successful cells have out-of-range {column}")
    for column in TIMINGS:
        if column not in data:
            data[column] = np.nan
        data[column] = pd.to_numeric(data[column], errors="coerce")
        values = data.loc[successful, column].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"Expected finite nonnegative {column}, or an empty unavailable value")
    return data.sort_values(CELL_KEYS).reset_index(drop=True)


def _complete_plan(frame, manifest):
    """Recover wholly absent result rows when the runner saved a key-only plan."""
    data = _normalize_keys(frame)
    plan = manifest.get("planned_cells")
    count = manifest.get("expected_cell_count")
    count = None if count is None else _integer(count, "expected_cell_count", 1)
    if plan is None:
        if count is not None and len(data) != count:
            raise ValueError("Incomplete result file without planned_cells: cannot identify all missing scheduled fits")
        return data
    if not isinstance(plan, list) or not plan:
        raise ValueError("planned_cells must be a nonempty list of scheduled cell keys")
    planned = _normalize_keys(pd.DataFrame(plan))
    if count is not None and len(planned) != count:
        raise ValueError("expected_cell_count disagrees with planned_cells")
    expected = {tuple(row[key] for key in CELL_KEYS): row for row in planned.to_dict("records")}
    observed = {tuple(row[key] for key in CELL_KEYS): row for row in data.to_dict("records")}
    if set(observed) - set(expected):
        raise ValueError("Result file contains unplanned benchmark cells")
    recovered = []
    for key, row in expected.items():
        if key in observed:
            if "split_role" in row and row["split_role"] != observed[key].get("split_role"):
                raise ValueError("Result split_role disagrees with planned_cells")
            continue
        row = dict(row)
        if "split_role" not in row:
            roles = data.loc[(data.participant == row["participant"]) & (data.segment == row["segment"]), "split_role"].unique()
            if len(roles) != 1:
                raise ValueError("planned_cells must include split_role to recover an entirely missing segment")
            row["split_role"] = roles[0]
        row.update(status="missing", error="Scheduled cell has no result row")
        for column in PAIR_CHECKS[:3]:
            row.setdefault(column, "")
        for column in ("n_test", *METRICS, *TIMINGS):
            row.setdefault(column, np.nan)
        recovered.append(row)
    return pd.concat([data, pd.DataFrame(recovered)], ignore_index=True) if recovered else data


def load_runs(input_dirs: Sequence[Path | str]):
    """Load shards, retaining planned failures and refusing mixed synthetic/real data."""
    if not input_dirs:
        raise ValueError("At least one input directory is required")
    frames, inputs, kinds, condition_specs = [], [], set(), {}
    for directory in input_dirs:
        directory = Path(directory)
        manifest_path = directory / "run_manifest.json"
        metrics_path = directory / "cell_metrics.csv"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        kind = manifest.get("data_kind")
        if kind not in {"synthetic", "real"}:
            raise ValueError(f"{manifest_path} must declare data_kind as synthetic or real")
        kinds.add(kind)
        frame = _complete_plan(pd.read_csv(metrics_path, keep_default_na=False), manifest)
        frames.append(frame)
        specification = manifest.get("condition_sha256")
        if specification is not None:
            if not isinstance(specification, str) or not re.fullmatch(r"[0-9a-f]{64}", specification):
                raise ValueError("condition_sha256 must be a complete lowercase SHA256 digest")
            for key in frame[CONDITION_KEYS].drop_duplicates().itertuples(index=False, name=None):
                condition_specs.setdefault(key, set()).add(specification)
        inputs.append(
            {
                "directory": str(directory.resolve()),
                "run_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "cell_metrics_sha256": hashlib.sha256(metrics_path.read_bytes()).hexdigest(),
            }
        )
    if len(kinds) != 1:
        raise ValueError("Synthetic execution checks and real-participant results must be reported separately")
    if any(len(specs) > 1 for specs in condition_specs.values()):
        raise ValueError("Run shards have incompatible condition_sha256 values for the same comparison")
    return validate_cells(pd.concat(frames, ignore_index=True)), kinds.pop(), inputs


def _scopes(frame):
    if (frame.split_role == "original").any():
        yield "original", frame[frame.split_role == "original"]
    if (frame.split_role == "rotation").any():
        yield "additional", frame[frame.split_role == "rotation"]
    if (frame.groupby("participant").segment.nunique() > 1).any():
        yield "all", frame


def _repeat_set(frame):
    return set(frame[["segment", "calibration_seed", "model_seed"]].itertuples(index=False, name=None))


def _participant_mean(frame, column):
    # Give a segment equal weight even when an explicitly planned run contains
    # different numbers of repeated seeds per segment.
    return float(frame.groupby("segment", sort=True)[column].mean().mean())


def _checked_pair(left, right, context):
    matched = left.merge(right, on=["segment", "calibration_seed", "model_seed"], suffixes=("_model", "_baseline"), validate="one_to_one")
    for column in PAIR_CHECKS:
        a, b = matched[f"{column}_model"], matched[f"{column}_baseline"]
        available = a.notna() & b.notna()
        if column.endswith("sha256"):
            available &= a.ne("") & b.ne("")
        if (a[available] != b[available]).any():
            raise ValueError(f"Unpaired {column} for {context}; comparison refused")
    for column in OPTIONAL_PAIR_HASHES:
        if column not in left and column not in right:
            continue  # Older result schemas did not record the fitted whitener.
        a = matched.get(f"{column}_model", pd.Series("", index=matched.index)).fillna("")
        b = matched.get(f"{column}_baseline", pd.Series("", index=matched.index)).fillna("")
        successful = matched.status_model.eq("ok") & matched.status_baseline.eq("ok")
        # A failed fit may not have reached fitted preprocessing. Successful
        # pairs must either both declare this digest or both use the older
        # schema; a one-sided digest is not evidence of matched preprocessing.
        available = (successful & (a.ne("") | b.ne(""))) | (a.ne("") & b.ne(""))
        if (a[available] != b[available]).any():
            raise ValueError(f"Unpaired {column} for {context}; comparison refused")


def _bootstrap(differences, count, seed, identity):
    if len(differences) < 2:
        return np.nan, np.nan
    # The stream depends on comparison identity, not CSV input order or on
    # which other contrasts were requested in the same report.
    stream = int(hashlib.sha256(json.dumps([seed, *identity], sort_keys=True).encode()).hexdigest()[:32], 16)
    rng = np.random.default_rng(stream)
    indices = rng.integers(0, len(differences), size=(count, len(differences)))
    draws = differences[indices].mean(axis=1)
    lower, upper = np.quantile(draws, (0.025, 0.975))
    return float(lower), float(upper)


def summarize_cells(
    frame: pd.DataFrame,
    *,
    baselines: Sequence[str] = DEFAULT_BASELINES,
    bootstrap: int = 10_000,
    seed: int = 20261214,
    data_kind: str,
) -> BenchmarkReport:
    """Pair complete repeated measurements, then bootstrap participant means.

    A participant is excluded from a particular model/baseline comparison if
    either arm lacks any scheduled repetition, fails, or was not run. Successful
    repeats are never used to conceal a failed repeat. Model-level participant
    means are also empty when that model has an incomplete repetition set.
    """
    data = validate_cells(frame)
    bootstrap = _integer(bootstrap, "bootstrap", 1)
    seed = _integer(seed, "seed", 0)
    if data_kind not in {"real", "synthetic"}:
        raise ValueError("data_kind must be real or synthetic")
    if isinstance(baselines, str) or not baselines or len(set(baselines)) != len(baselines):
        raise ValueError("baselines must be a nonempty sequence of distinct model names")
    if not all(isinstance(value, str) and value.strip() == value and value for value in baselines):
        raise ValueError("baselines must be nonempty, unpadded strings")
    if not set(baselines).intersection(data.model):
        raise ValueError("None of the requested baselines has a planned result row")

    participant_rows, paired_rows, contrast_rows, failure_rows, unavailable = [], [], [], [], []
    for row in data.loc[data.status != "ok"].to_dict("records"):
        failure_rows.append({"kind": "fit", **{key: row[key] for key in CELL_KEYS}, "scope": "", "baseline": "", "status": row["status"], "reason": row["error"] or row["status"]})

    for condition, condition_frame in data.groupby(CONDITION_KEYS, sort=True):
        context = dict(zip(CONDITION_KEYS, condition))
        models = sorted(condition_frame.model.unique())
        available_baselines = [model for model in baselines if model in models]
        for baseline in baselines:
            if baseline not in models:
                unavailable.append(f"{condition}: {baseline}")
        for scope, scoped in _scopes(condition_frame):
            scope_context = {**context, "scope": scope}
            people = sorted(scoped.participant.unique())
            summaries = {}
            for participant, person_frame in scoped.groupby("participant", sort=True):
                expected = _repeat_set(person_frame)
                n_segments = person_frame.segment.nunique()
                for model in models:
                    model_frame = person_frame[person_frame.model == model]
                    missing = expected - _repeat_set(model_frame)
                    failed = model_frame[model_frame.status != "ok"]
                    complete = not missing and failed.empty
                    summaries[participant, model] = (model_frame, missing, failed, complete)
                    record = {
                        **scope_context,
                        "participant": participant,
                        "model": model,
                        "status": "complete" if complete else "incomplete",
                        "n_expected_cells": len(expected),
                        "n_available_cells": len(model_frame),
                        "n_ok_cells": int((model_frame.status == "ok").sum()),
                        "n_segments": n_segments,
                    }
                    for column in (*METRICS, *TIMINGS):
                        record[column] = _participant_mean(model_frame, column) if complete else np.nan
                    if complete:
                        record["peak_cuda_mib"] = model_frame.peak_cuda_mib.max()
                    participant_rows.append(record)

            for baseline in available_baselines:
                for model in models:
                    if model == baseline:
                        continue
                    complete_pairs = []
                    for participant in people:
                        candidate, missing_model, failed_model, model_complete = summaries[participant, model]
                        reference, missing_base, failed_base, base_complete = summaries[participant, baseline]
                        _checked_pair(candidate, reference, {**scope_context, "participant": int(participant), "model": model, "baseline": baseline})
                        if not model_complete or not base_complete:
                            failure_rows.append(
                                {
                                    "kind": "pair_exclusion",
                                    **scope_context,
                                    "participant": participant,
                                    "model": model,
                                    "baseline": baseline,
                                    "status": "incomplete",
                                    "n_expected_cells": len(_repeat_set(scoped[scoped.participant == participant])),
                                    "n_missing_model": len(missing_model),
                                    "n_failed_model": len(failed_model),
                                    "n_missing_baseline": len(missing_base),
                                    "n_failed_baseline": len(failed_base),
                                    "reason": "Entire participant pair excluded because at least one scheduled repetition is missing, failed, infeasible or not run",
                                }
                            )
                            continue
                        complete_pairs.append((participant, candidate, reference))

                    for metric in METRICS:
                        multiplier = 100.0 if metric in {"accuracy", "balanced_accuracy"} else 1.0
                        unit = "percentage_points" if multiplier == 100 else "native"
                        a, b = [], []
                        for participant, candidate, reference in complete_pairs:
                            candidate_mean = multiplier * _participant_mean(candidate, metric)
                            reference_mean = multiplier * _participant_mean(reference, metric)
                            a.append(candidate_mean)
                            b.append(reference_mean)
                            paired_rows.append(
                                {
                                    **scope_context,
                                    "participant": participant,
                                    "model": model,
                                    "baseline": baseline,
                                    "metric": metric,
                                    "unit": unit,
                                    "n_cells": len(candidate),
                                    "n_segments": candidate.segment.nunique(),
                                    "model_value": candidate_mean,
                                    "baseline_value": reference_mean,
                                    "difference": candidate_mean - reference_mean,
                                }
                            )
                        a, b = np.asarray(a), np.asarray(b)
                        differences = a - b
                        interval = _bootstrap(differences, bootstrap, seed, [*condition, scope, model, baseline, metric])
                        beneficial = differences if metric in {"accuracy", "balanced_accuracy"} else -differences
                        ties = np.isclose(beneficial, 0, atol=1e-10, rtol=0)
                        contrast_rows.append(
                            {
                                **scope_context,
                                "model": model,
                                "baseline": baseline,
                                "metric": metric,
                                "unit": unit,
                                "n_expected_participants": len(people),
                                "n_paired": len(differences),
                                "n_excluded": len(people) - len(differences),
                                "mean_model": float(a.mean()) if len(a) else np.nan,
                                "mean_baseline": float(b.mean()) if len(b) else np.nan,
                                "mean_difference": float(differences.mean()) if len(differences) else np.nan,
                                "median_difference": float(np.median(differences)) if len(differences) else np.nan,
                                "ci95_low": interval[0],
                                "ci95_high": interval[1],
                                "wins": int(((beneficial > 0) & ~ties).sum()),
                                "ties": int(ties.sum()),
                                "losses": int(((beneficial < 0) & ~ties).sum()),
                            }
                        )
    return BenchmarkReport(
        pd.DataFrame(participant_rows, columns=SCORE_COLUMNS),
        pd.DataFrame(paired_rows, columns=PAIRED_COLUMNS),
        pd.DataFrame(contrast_rows, columns=CONTRAST_COLUMNS),
        pd.DataFrame(failure_rows, columns=FAILURE_COLUMNS),
        data_kind,
        tuple(unavailable),
    )


def _number(value):
    return f"{value:.3f}" if np.isfinite(value) else "—"


def _markdown(report, bootstrap):
    kind = "synthetic execution check" if report.data_kind == "synthetic" else "real-participant paired results"
    lines = [f"# BUSH-MEG neural benchmark: {kind}", ""]
    if report.data_kind == "synthetic":
        lines += ["**These are synthetic execution checks. They do not measure real-participant MEG accuracy.**", ""]
    else:
        lines += ["These tables summarize completed real-data cells. The number of paired participants and all exclusions are shown for every comparison.", ""]
    lines += [
        "## Pairing and averaging",
        "",
        "Each pair uses identical evaluation trials, permitted fitting/adaptation rows, temporal information and test counts. "
        "Fitted common-whitening hashes must also match when recorded; one-sided preprocessing evidence is refused. "
        "Any mismatched hash stops the report. A participant is excluded from a comparison when either arm is missing even one "
        "scheduled repetition, failed, was infeasible, or was not run. Successful repetitions cannot replace a failed repetition.",
        "",
        "Scores are averaged over calibration draws and optimization seeds within each segment, then equally over segments within each participant. "
        "Participants receive equal weight. `original` is the established held-out segment, `additional` averages the other requested segments, "
        "and `all` averages all requested segments when more than one is present. The CSV files record the number of segments and repetitions.",
        "",
        f"Intervals are descriptive 95% paired participant bootstrap intervals ({bootstrap:,} resamples). "
        "Seeds, windows and segments are not independent participants. Source-training folds overlap across targets, so these intervals "
        "do not establish independent-sample population inference. An interval is left empty with fewer than two paired participants. "
        "A small pilot can check execution and cost; it cannot establish a dependable architecture ranking.",
        "",
        "## Balanced accuracy",
        "",
        "Differences below are model minus baseline in percentage points. Wins and losses refer to participant-mean balanced accuracy.",
        "",
        "| Track | Protocol | k | Scope | Model | Baseline | Paired / planned | Model % | Baseline % | Difference (pp) | 95% interval (pp) | W / T / L |",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|---|---:|",
    ]
    table = report.paired_contrasts[report.paired_contrasts.metric == "balanced_accuracy"]
    for row in table.itertuples(index=False):
        cells = [
            row.track,
            row.protocol,
            str(row.k),
            row.scope,
            row.model,
            row.baseline,
            f"{row.n_paired} / {row.n_expected_participants}",
            _number(row.mean_model),
            _number(row.mean_baseline),
            _number(row.mean_difference),
            f"[{_number(row.ci95_low)}, {_number(row.ci95_high)}]",
            f"{row.wins} / {row.ties} / {row.losses}",
        ]
        lines.append("| " + " | ".join(str(value).replace("|", r"\|").replace("\n", " ") for value in cells) + " |")
    if table.empty:
        lines += ["", "No model/baseline contrasts were available."]
    lines += [
        "",
        "## Files and limitations",
        "",
        "- `participant_metrics.csv`: one row per model, participant, condition and segment scope; incomplete rows have no score means.",
        "- `paired_participants.csv`: participant means and paired differences for each complete comparison.",
        "- `paired_contrasts.csv`: balanced accuracy, accuracy, log loss, multiclass Brier score and ECE contrasts, including sample sizes and exclusions.",
        "- `failures.csv`: every incomplete fit and every excluded participant pair, including missing and unattempted cells.",
        "- `report_manifest.json`: input hashes, report-code hash, package versions and report settings.",
        "",
        "Participant score means retain the native metric scale. Paired accuracy and balanced-accuracy values are multiplied by 100; "
        "their differences are percentage points. Probability-score differences use native units, and lower values count as wins. "
        "ECE is the mean of per-fit ECE values, not the ECE of pooled or ensembled predictions. All intervals are descriptive; no p-values "
        "or multiple-comparison significance claims are produced. These local files contain participant identifiers.",
    ]
    if report.unavailable_baselines:
        lines += ["", "Requested baselines with no planned rows in a condition were not compared:", ""]
        lines.extend(f"- {value}" for value in report.unavailable_baselines)
    return "\n".join(lines) + "\n"


def write_report(
    input_dirs: Sequence[Path | str],
    output_dir: Path | str,
    *,
    baselines: Sequence[str] = DEFAULT_BASELINES,
    bootstrap: int = 10_000,
    seed: int = 20261214,
) -> BenchmarkReport:
    """Validate inputs, then write the five report files and their provenance."""
    cells, kind, inputs = load_runs(input_dirs)
    report = summarize_cells(cells, baselines=baselines, bootstrap=bootstrap, seed=seed, data_kind=kind)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("participant_metrics", "paired_participants", "paired_contrasts", "failures"):
        exported = getattr(report, name).copy()
        exported.insert(0, "data_kind", kind)
        exported.to_csv(output / f"{name}.csv", index=False)
    (output / "report.md").write_text(_markdown(report, bootstrap), encoding="utf-8")
    manifest = {
        "data_kind": kind,
        "inputs": inputs,
        "baselines": list(baselines),
        "bootstrap_resamples": _integer(bootstrap, "bootstrap", 1),
        "bootstrap_seed": _integer(seed, "seed", 0),
        "averaging": "repeats within segment, segments within participant, equal participant weights",
        "incomplete_pairs": "exclude the whole participant from that comparison",
        "interval_interpretation": "descriptive paired participant bootstrap; overlapping source folds",
        "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
    }
    (output / "report_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, nargs="+", required=True, help="One or more completed or partial local benchmark run directories")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baselines", nargs="+", default=list(DEFAULT_BASELINES))
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args(argv)
    result = write_report(args.input_dir, args.output_dir, baselines=args.baselines, bootstrap=args.bootstrap, seed=args.seed)
    print(f"Saved {result.data_kind} report with {len(result.paired_contrasts)} metric contrasts and {len(result.failures)} failure/exclusion records", flush=True)


if __name__ == "__main__":
    main()
