"""Artifact privacy, missing-report accounting and paired-score export checks."""

import json

import numpy as np
import pandas as pd
import pytest

from neureptrace.bushmeg_neural_public import OUTPUT_FILES, export_public, main
from neureptrace.bushmeg_neural_report import write_report


PRIVATE_IDS = (17283901, 29817364)
PRIVATE_TEXT = "/private/participant-name/Part17283901Data.mat secret-error-token"
PRIVATE_HASH = "f3a5" * 16


def _report(tmp_path, name, *, track="evoked", failed=False, kind="real", only_failed=False):
    run = tmp_path / f"{name}-private-run"
    run.mkdir()
    rows = []
    neural = "eegnet" if track == "evoked" else "fbcnet"
    for participant, score in zip(PRIVATE_IDS, (0.6, 0.4)):
        for model in (neural, "raw_logistic"):
            for seed in (13, 29):
                fail = only_failed or (failed and participant == PRIVATE_IDS[1] and model == neural and seed == 29)
                rows.append({
                    "track": track, "protocol": "target_full", "k": 0,
                    "participant": participant, "segment": 0, "split_role": "original",
                    "calibration_seed": -1, "model_seed": seed, "model": model,
                    "status": "error" if fail else "ok", "error": PRIVATE_TEXT if fail else "",
                    "evaluation_sha256": "a" * 64, "access_sha256": PRIVATE_HASH,
                    "temporal_sha256": "c" * 64, "whitening_sha256": "d" * 64,
                    "n_test": 144,
                    "accuracy": np.nan if fail else (score if model == neural else 0.3),
                    "balanced_accuracy": np.nan if fail else (score if model == neural else 0.3),
                    "log_loss": np.nan if fail else 2.0, "brier": np.nan if fail else 0.8,
                    "ece": np.nan if fail else 0.1, "fit_seconds": np.nan if fail else 1.0,
                    "predict_seconds": np.nan if fail else 0.1, "peak_cuda_mib": np.nan,
                })
    pd.DataFrame(rows).to_csv(run / "cell_metrics.csv", index=False)
    (run / "run_manifest.json").write_text(json.dumps({"data_kind": kind, "private_path": PRIVATE_TEXT}), encoding="utf-8")
    directory = tmp_path / f"{name}-private-report"
    write_report([run], directory, baselines=["raw_logistic"], bootstrap=20, seed=13)
    # These are deliberately hostile extra columns/files, not trusted fields.
    # A safe exporter must neither copy them nor preserve them in its receipt.
    for name in ("participant_metrics", "paired_participants", "paired_contrasts", "failures"):
        path = directory / f"{name}.csv"
        frame = pd.read_csv(path, keep_default_na=False)
        frame["private_input_path"] = PRIVATE_TEXT
        frame["private_subject_hash"] = PRIVATE_HASH
        frame.to_csv(path, index=False)
    manifest_path = directory / "report_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["private_path"] = PRIVATE_TEXT
    manifest["private_subject_hash"] = PRIVATE_HASH
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (directory / "private_predictions.csv").write_text(PRIVATE_TEXT, encoding="utf-8")
    (directory / "report.md").write_text(PRIVATE_TEXT, encoding="utf-8")
    return directory


def _public_text(directory):
    return "\n".join(path.read_text(encoding="utf-8") for path in directory.iterdir())


def _assert_private_values_absent(directory):
    contents = _public_text(directory)
    for value in (PRIVATE_TEXT, PRIVATE_HASH, *map(str, PRIVATE_IDS), "private_input_path", "private_subject_hash", "private_predictions.csv"):
        assert value not in contents
    for path in directory.glob("*.csv"):
        columns = pd.read_csv(path, nrows=0).columns
        assert "participant" not in columns
        assert not any("sha256" in column or "path" in column or "reason" in column or "error" == column for column in columns)


def test_real_reports_keep_scores_and_pairs_with_one_ephemeral_mapping(tmp_path):
    evoked = _report(tmp_path, "early")
    spectral = _report(tmp_path, "long", track="spectral")
    output = tmp_path / "public"
    manifest = export_public([evoked, spectral], output)
    assert set(path.name for path in output.iterdir()) == OUTPUT_FILES
    assert manifest["status"] == "complete"
    assert manifest["source_access"] == "real_private"
    assert manifest["reports_usable"] == 2
    assert manifest["real_participant_scores_available"] is True
    assert manifest["participants_represented"] == 2
    assert manifest["pseudonym_mapping_saved"] is False
    assert manifest["trial_data_included"] is False
    _assert_private_values_absent(output)

    people = pd.read_csv(output / "participant_metrics.csv")
    pairs = pd.read_csv(output / "paired_participants.csv")
    contrasts = pd.read_csv(output / "paired_contrasts.csv")
    assert people.participant_pseudonym.str.fullmatch(r"p_[0-9a-f]{24}").all()
    assert people.participant_pseudonym.nunique() == 2
    # Unequal neural scores let us test identity consistency without exporting
    # or exposing the private mapping in the implementation.
    neural = people[people.model.isin({"eegnet", "fbcnet"})]
    assert neural.groupby("balanced_accuracy").participant_pseudonym.nunique().eq(1).all()
    assert set(pairs.participant_pseudonym) == set(people.participant_pseudonym)
    assert set(pairs.n_cells) == {2}
    balanced = contrasts[contrasts.metric.eq("balanced_accuracy")]
    assert balanced.n_paired.eq(2).all()
    assert balanced.mean_difference.tolist() == pytest.approx([20.0, 20.0])
    assert balanced.n_excluded.eq(0).all()

    second = tmp_path / "second-public"
    export_public([spectral, evoked], second)
    new_people = pd.read_csv(second / "participant_metrics.csv")
    assert not set(people.participant_pseudonym).intersection(new_people.participant_pseudonym)


def test_partial_fits_preserve_exact_exclusions_and_safe_failure_counts(tmp_path):
    report = _report(tmp_path, "partial", failed=True)
    output = tmp_path / "public"
    manifest = export_public([report], output)
    assert manifest["status"] == "partial"
    assert manifest["reports_usable"] == 1
    assert manifest["all_reports_structurally_usable"] is True
    assert manifest["all_reported_fits_complete"] is False
    assert manifest["fit_failure_records"] == 1
    assert manifest["fit_status_counts"] == {"error": 1, "infeasible": 0, "not_run": 0, "missing": 0}
    assert manifest["pair_exclusion_records"] == 1
    assert manifest["fit_cells_expected_in_usable_reports"] == 8
    assert manifest["fit_cells_ok_in_usable_reports"] == 7
    people = pd.read_csv(output / "participant_metrics.csv")
    incomplete = people[people.status.eq("incomplete")]
    assert len(incomplete) == 1
    assert incomplete.n_expected_cells.tolist() == [2]
    assert incomplete.n_ok_cells.tolist() == [1]
    assert incomplete.balanced_accuracy.isna().all()
    contrasts = pd.read_csv(output / "paired_contrasts.csv")
    assert contrasts.n_expected_participants.eq(2).all()
    assert contrasts.n_paired.eq(1).all()
    assert contrasts.n_excluded.eq(1).all()
    assert contrasts.ci95_low.isna().all()
    counts = pd.read_csv(output / "failure_counts.csv")
    assert counts.query("kind == 'fit'").n_records.sum() == 1
    assert counts.query("kind == 'pair_exclusion'").n_records.sum() == 1
    _assert_private_values_absent(output)


def test_entirely_failed_report_retains_zero_pair_contrasts(tmp_path):
    report = _report(tmp_path, "all-failed", only_failed=True)
    output = tmp_path / "public"
    manifest = export_public([report], output)
    assert manifest["status"] == "partial"
    assert manifest["reports_usable"] == 1
    assert manifest["real_participant_scores_available"] is False
    assert manifest["fit_failure_records"] == 8
    assert pd.read_csv(output / "paired_participants.csv").empty
    contrasts = pd.read_csv(output / "paired_contrasts.csv")
    assert contrasts.n_paired.eq(0).all()
    assert contrasts.n_excluded.eq(2).all()
    assert contrasts.mean_model.isna().all()


@pytest.mark.parametrize("kind", ["fit", "pair_exclusion"])
def test_missing_failure_records_invalidate_incomplete_report(tmp_path, kind):
    report = _report(tmp_path, "unreconciled", failed=True)
    path = report / "failures.csv"
    failures = pd.read_csv(path, keep_default_na=False)
    failures[failures.kind.ne(kind)].to_csv(path, index=False)
    manifest = export_public([report], tmp_path / "public")
    assert manifest["reports"][0]["status"] == "invalid_report"


def test_missing_track_is_explicit_and_does_not_discard_usable_track(tmp_path, capsys):
    report = _report(tmp_path, "early")
    missing = tmp_path / "private-spectral-data-owner"
    output = tmp_path / "public"
    assert main(["--input-dir", str(report), "--input-dir", str(missing), "--output-dir", str(output)]) == 2
    manifest = json.loads((output / "public_manifest.json").read_text())
    assert manifest["status"] == "partial"
    assert manifest["reports_requested"] == 2
    assert manifest["reports_usable"] == 1
    assert manifest["reports_unavailable"] == 1
    assert manifest["reports"][1]["status"] == "missing_report"
    assert set(pd.read_csv(output / "participant_metrics.csv").track) == {"evoked"}
    assert str(missing) not in _public_text(output)
    assert str(missing) not in capsys.readouterr().out


def test_no_report_does_not_claim_real_participant_execution(tmp_path):
    output = tmp_path / "public"
    manifest = export_public([tmp_path / "missing"], output)
    assert manifest["status"] == "unavailable"
    assert manifest["participants_represented"] == 0
    assert manifest["real_participant_scores_available"] is False
    assert manifest["all_reported_fits_complete"] is False
    assert pd.read_csv(output / "participant_metrics.csv").empty
    assert "No audited paired contrasts are available" in (output / "report.md").read_text()


def test_partial_report_files_are_unavailable_not_completed(tmp_path):
    report = _report(tmp_path, "partial-files")
    (report / "paired_participants.csv").unlink()
    output = tmp_path / "public"
    manifest = export_public([report], output)
    assert manifest["status"] == "unavailable"
    assert manifest["reports"][0]["status"] == "incomplete_report_files"
    assert pd.read_csv(output / "participant_metrics.csv").empty


@pytest.mark.parametrize("table,column,payload", [
    ("participant_metrics", "model", PRIVATE_TEXT),
    ("participant_metrics", "track", PRIVATE_TEXT),
    ("participant_metrics", "status", PRIVATE_TEXT),
    ("participant_metrics", "fit_seconds", PRIVATE_TEXT),
    ("paired_participants", "unit", PRIVATE_TEXT),
    ("paired_contrasts", "metric", PRIVATE_TEXT),
    ("paired_contrasts", "mean_difference", "Infinity"),
])
def test_unsafe_values_in_allowlisted_columns_are_refused(tmp_path, capsys, table, column, payload):
    report = _report(tmp_path, "hostile")
    path = report / f"{table}.csv"
    frame = pd.read_csv(path, keep_default_na=False)
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = payload
    frame.to_csv(path, index=False)
    output = tmp_path / "public"
    assert main(["--input-dir", str(report), "--output-dir", str(output)]) == 2
    manifest = json.loads((output / "public_manifest.json").read_text())
    assert manifest["reports"][0]["status"] == "invalid_report"
    assert pd.read_csv(output / "participant_metrics.csv").empty
    assert PRIVATE_TEXT not in capsys.readouterr().out
    _assert_private_values_absent(output)


@pytest.mark.parametrize("table,column,new_value", [
    ("paired_participants", "difference", 99.0),
    ("paired_participants", "n_cells", 1),
    ("paired_contrasts", "n_paired", 1),
    ("paired_contrasts", "wins", 0),
    ("paired_contrasts", "mean_difference", 99.0),
    ("participant_metrics", "n_ok_cells", 1),
])
def test_pairing_and_completeness_claims_are_audited(tmp_path, table, column, new_value):
    report = _report(tmp_path, "inconsistent")
    path = report / f"{table}.csv"
    frame = pd.read_csv(path, keep_default_na=False)
    frame.loc[0, column] = new_value
    frame.to_csv(path, index=False)
    manifest = export_public([report], tmp_path / "public")
    assert manifest["reports"][0]["status"] == "invalid_report"


def test_synthetic_requires_explicit_kind_and_never_appears_real(tmp_path):
    report = _report(tmp_path, "synthetic", kind="synthetic")
    refused = export_public([report], tmp_path / "wrong-kind")
    assert refused["reports_usable"] == 0
    output = tmp_path / "synthetic-public"
    manifest = export_public([report], output, expected_data_kind="synthetic")
    assert manifest["status"] == "complete"
    assert manifest["source_access"] == "synthetic"
    assert manifest["real_participant_scores_available"] is False
    assert "Synthetic execution checks do not measure real-participant accuracy" in (output / "report.md").read_text()


def test_output_refuses_private_leftovers_and_input_overlap(tmp_path):
    report = _report(tmp_path, "early")
    output = tmp_path / "public"
    output.mkdir()
    leftover = output / "raw_predictions.csv"
    leftover.write_text(PRIVATE_TEXT, encoding="utf-8")
    with pytest.raises(ValueError, match="Report validation failed"):
        export_public([report], output)
    assert leftover.read_text() == PRIVATE_TEXT
    for directory in (report, report / "public", tmp_path):
        with pytest.raises(ValueError, match="Report validation failed"):
            export_public([report], directory)


def test_owned_output_can_be_regenerated_without_stale_results(tmp_path):
    report = _report(tmp_path, "early")
    output = tmp_path / "public"
    export_public([report], output)
    export_public([tmp_path / "missing"], output)
    assert pd.read_csv(output / "participant_metrics.csv").empty
    assert json.loads((output / "public_manifest.json").read_text())["status"] == "unavailable"


def test_duplicate_report_inputs_are_rejected_without_private_diagnostics(tmp_path, capsys):
    report = _report(tmp_path, "early")
    assert main(["--input-dir", str(report), str(report), "--output-dir", str(tmp_path / "public")]) == 2
    log = capsys.readouterr().out
    assert str(report) not in log
    assert PRIVATE_TEXT not in log
