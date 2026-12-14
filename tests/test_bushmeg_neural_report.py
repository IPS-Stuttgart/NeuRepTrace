"""Scientific pairing and incomplete-run checks for the BUSH neural benchmark."""

import json

import numpy as np
import pandas as pd
import pytest

from neureptrace.bushmeg_neural_report import CELL_KEYS, load_runs, summarize_cells, validate_cells, write_report


def _row(participant=1, model="eegnet", seed=13, score=0.6, **kwargs):
    row = {
        "track": "evoked",
        "protocol": "target_k",
        "k": 8,
        "participant": participant,
        "segment": 0,
        "split_role": "original",
        "calibration_seed": 0,
        "model_seed": seed,
        "model": model,
        "status": "ok",
        "error": "",
        "evaluation_sha256": "a" * 64,
        "access_sha256": "b" * 64,
        "temporal_sha256": "c" * 64,
        "n_test": 144,
        "balanced_accuracy": score,
        "accuracy": score,
        "log_loss": 2.0 - score,
        "brier": 1.0 - score,
        "ece": 0.1,
        "fit_seconds": 1.0,
        "predict_seconds": 0.1,
        "peak_cuda_mib": np.nan,
    }
    row.update(kwargs)
    return row


def _summary(rows, **kwargs):
    return summarize_cells(pd.DataFrame(rows), baselines=["raw_logistic"], bootstrap=1_000, seed=13, data_kind="synthetic", **kwargs)


def _contrast(report, metric="balanced_accuracy", scope="original"):
    selected = report.paired_contrasts.query("metric == @metric and scope == @scope")
    assert len(selected) == 1
    return selected.iloc[0]


def _save_run(directory, rows, *, kind="synthetic", plan=None, **extra):
    directory.mkdir()
    pd.DataFrame(rows).to_csv(directory / "cell_metrics.csv", index=False)
    manifest = {"data_kind": kind, **extra}
    if plan is not None:
        manifest.update(planned_cells=plan, expected_cell_count=len(plan))
    (directory / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


def test_participants_not_seeds_are_the_sampling_unit():
    rows = []
    for participant, seeds, neural, classical in ((1, range(13, 18), 0.9, 0.5), (2, [13], 0.2, 0.4)):
        for seed in seeds:
            rows.extend([_row(participant, "eegnet", seed, neural), _row(participant, "raw_logistic", seed, classical)])
    report = _summary(rows)
    contrast = _contrast(report)
    assert contrast.n_paired == 2
    assert contrast.mean_difference == pytest.approx(10.0)
    assert contrast.mean_model == pytest.approx(55.0)
    assert contrast.mean_baseline == pytest.approx(45.0)
    assert contrast.ci95_low == pytest.approx(-20.0)
    assert contrast.ci95_high == pytest.approx(40.0)
    assert (contrast.wins, contrast.ties, contrast.losses) == (1, 0, 1)
    assert sorted(report.participant_metrics.query("model == 'eegnet'").n_ok_cells.tolist()) == [1, 5]
    # File order cannot change bootstrap streams or participant pairing.
    reordered = _summary(list(reversed(rows)))
    pd.testing.assert_frame_equal(report.paired_contrasts, reordered.paired_contrasts)


def test_segments_are_equal_weight_and_original_is_separate():
    rows = []
    for segment, seeds, role, score in ((0, range(13, 18), "original", 0.8), (1, [13], "rotation", 0.2)):
        for seed in seeds:
            rows.extend(
                [
                    _row(model="eegnet", seed=seed, score=score, segment=segment, split_role=role),
                    _row(model="raw_logistic", seed=seed, score=0.4, segment=segment, split_role=role),
                ]
            )
    report = _summary(rows)
    assert _contrast(report, scope="original").mean_difference == pytest.approx(40)
    assert _contrast(report, scope="additional").mean_difference == pytest.approx(-20)
    assert _contrast(report, scope="all").mean_difference == pytest.approx(10)
    # A degenerate one-person bootstrap is not presented as uncertainty.
    assert np.isnan(_contrast(report, scope="all").ci95_low)


@pytest.mark.parametrize("status", ["error", "infeasible", "not_run", "missing"])
def test_one_failed_repeat_excludes_the_whole_participant(status):
    rows = [
        _row(seed=13),
        _row(seed=14, status=status, error="deliberate incomplete fit"),
        _row(model="raw_logistic", seed=13),
        _row(model="raw_logistic", seed=14),
        _row(participant=2, seed=13, score=0.8),
        _row(participant=2, model="raw_logistic", seed=13, score=0.5),
    ]
    report = _summary(rows)
    contrast = _contrast(report)
    assert contrast.n_expected_participants == 2
    assert contrast.n_paired == 1
    assert contrast.n_excluded == 1
    assert contrast.mean_difference == pytest.approx(30)
    assert set(report.paired_participants.participant) == {2}
    assert report.failures.query("kind == 'fit'").status.tolist() == [status]
    excluded = report.failures.query("kind == 'pair_exclusion'").iloc[0]
    assert excluded.n_failed_model == 1
    incomplete = report.participant_metrics.query("participant == 1 and model == 'eegnet'").iloc[0]
    assert incomplete.status == "incomplete"
    assert np.isnan(incomplete.balanced_accuracy)


def test_disjoint_successful_seeds_are_not_paired():
    report = _summary([_row(seed=13), _row(model="raw_logistic", seed=14)])
    contrast = _contrast(report)
    assert contrast.n_paired == 0
    assert contrast.n_excluded == 1
    assert np.isnan(contrast.mean_difference)
    exclusion = report.failures.query("kind == 'pair_exclusion'").iloc[0]
    assert exclusion.n_missing_model == exclusion.n_missing_baseline == 1


def test_a_wholly_missing_participant_arm_is_not_silently_dropped():
    report = _summary([_row(participant=1), _row(participant=1, model="raw_logistic"), _row(participant=2, model="raw_logistic")])
    contrast = _contrast(report)
    assert contrast.n_expected_participants == 2
    assert contrast.n_paired == 1
    exclusion = report.failures.query("kind == 'pair_exclusion'").iloc[0]
    assert exclusion.participant == 2
    assert exclusion.n_missing_model == 1


@pytest.mark.parametrize(
    ("column", "value"),
    [("evaluation_sha256", "d" * 64), ("access_sha256", "d" * 64), ("temporal_sha256", "d" * 64), ("n_test", 143)],
)
def test_mismatched_trials_access_or_time_refuses_comparison(column, value):
    with pytest.raises(ValueError, match=column):
        _summary([_row(), _row(model="raw_logistic", **{column: value})])


@pytest.mark.parametrize("baseline_digest", ["d" * 64, None])
def test_common_preprocessing_cannot_change_across_successful_shards(baseline_digest):
    candidate = _row(whitening_sha256="e" * 64)
    baseline = _row(model="raw_logistic", whitening_sha256=baseline_digest)
    with pytest.raises(ValueError, match="whitening_sha256"):
        _summary([candidate, baseline])


def test_missing_whitener_on_failed_fit_is_an_exclusion_not_schema_error():
    report = _summary([_row(status="error", whitening_sha256=None), _row(model="raw_logistic", whitening_sha256="e" * 64)])
    assert _contrast(report).n_excluded == 1


def test_matched_fitted_whitening_is_accepted():
    report = _summary([_row(whitening_sha256="e" * 64), _row(model="raw_logistic", whitening_sha256="e" * 64)])
    assert _contrast(report).n_paired == 1


def test_duplicate_cells_refused_even_when_values_match():
    with pytest.raises(ValueError, match="Duplicate benchmark cells"):
        _summary([_row(), _row(), _row(model="raw_logistic")])


def test_lower_probability_scores_count_as_wins_and_keep_native_units():
    report = _summary([_row(score=0.8), _row(model="raw_logistic", score=0.5)])
    contrast = _contrast(report, metric="log_loss")
    assert contrast.unit == "native"
    assert contrast.mean_difference == pytest.approx(-0.3)
    assert (contrast.wins, contrast.ties, contrast.losses) == (1, 0, 0)
    assert _contrast(report, metric="ece").ties == 1


@pytest.mark.parametrize(
    "replacement",
    [
        {"balanced_accuracy": np.nan},
        {"log_loss": np.inf},
        {"balanced_accuracy": 65},
        {"brier": 2.5},
        {"participant": 1.5},
        {"model_seed": True},
        {"evaluation_sha256": "missing"},
        {"n_test": 12.5},
    ],
)
def test_invalid_scores_and_cell_keys_are_rejected(replacement):
    with pytest.raises(ValueError):
        validate_cells(pd.DataFrame([_row(**replacement)]))


def test_recover_missing_planned_cells_and_refuse_unplanned_rows(tmp_path):
    rows = [_row(), _row(model="raw_logistic"), _row(seed=14), _row(model="raw_logistic", seed=14)]
    plan = [{key: row[key] for key in (*CELL_KEYS, "split_role")} for row in rows]
    run = _save_run(tmp_path / "run", rows[:3], plan=plan)
    cells, kind, _ = load_runs([run])
    assert kind == "synthetic"
    assert len(cells) == 4
    missing = cells.query("status == 'missing'").iloc[0]
    assert missing.model == "raw_logistic"
    assert missing.model_seed == 14
    report = summarize_cells(cells, baselines=["raw_logistic"], bootstrap=100, data_kind=kind)
    assert _contrast(report).n_paired == 0

    manifest = json.loads((run / "run_manifest.json").read_text())
    manifest["planned_cells"] = plan[:2]
    manifest["expected_cell_count"] = 2
    (run / "run_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unplanned"):
        load_runs([run])


def test_count_without_plan_cannot_silently_hide_missing_repetitions(tmp_path):
    run = _save_run(tmp_path / "run", [_row()], expected_cell_count=3)
    with pytest.raises(ValueError, match="Incomplete result file without planned_cells"):
        load_runs([run])


def test_real_and_synthetic_outputs_must_stay_separate(tmp_path):
    fake = _save_run(tmp_path / "fake", [_row()], kind="synthetic")
    real = _save_run(tmp_path / "real", [_row(model="raw_logistic")], kind="real")
    with pytest.raises(ValueError, match="reported separately"):
        load_runs([fake, real])


def test_incompatible_condition_shards_are_refused(tmp_path):
    a = _save_run(tmp_path / "a", [_row()], condition_sha256="a" * 64)
    b = _save_run(tmp_path / "b", [_row(model="raw_logistic")], condition_sha256="b" * 64)
    with pytest.raises(ValueError, match="incompatible condition_sha256"):
        load_runs([a, b])


def test_report_writes_provenance_and_labels_synthetic_execution(tmp_path):
    rows = [_row(), _row(model="raw_logistic"), _row(participant=2), _row(participant=2, model="raw_logistic")]
    run = _save_run(tmp_path / "run", rows)
    output = tmp_path / "report"
    report = write_report([run], output, baselines=["raw_logistic"], bootstrap=100, seed=9)
    assert report.data_kind == "synthetic"
    assert {path.name for path in output.iterdir()} == {
        "participant_metrics.csv",
        "paired_participants.csv",
        "paired_contrasts.csv",
        "failures.csv",
        "report.md",
        "report_manifest.json",
    }
    markdown = (output / "report.md").read_text()
    assert "synthetic execution check" in markdown
    assert "do not measure real-participant MEG accuracy" in markdown
    assert "Source-training folds overlap" in markdown
    assert "not independent participants" in markdown
    provenance = json.loads((output / "report_manifest.json").read_text())
    assert provenance["bootstrap_seed"] == 9
    assert provenance["bootstrap_resamples"] == 100
    assert len(provenance["inputs"][0]["cell_metrics_sha256"]) == 64
    assert len(provenance["module_sha256"]) == 64
    for name in ("participant_metrics", "paired_participants", "paired_contrasts", "failures"):
        exported = pd.read_csv(output / f"{name}.csv")
        assert "data_kind" in exported
        assert exported.data_kind.eq("synthetic").all()


def test_conditions_are_never_combined(tmp_path):
    rows = [_row(), _row(model="raw_logistic")]
    rows += [_row(protocol="target_full", k=0, score=0.1), _row(protocol="target_full", k=0, model="raw_logistic", score=0.7)]
    report = _summary(rows)
    selected = report.paired_contrasts.query("metric == 'balanced_accuracy'")
    assert set(selected.protocol) == {"target_k", "target_full"}
    assert selected.set_index("protocol").loc["target_full", "mean_difference"] == pytest.approx(-60)
