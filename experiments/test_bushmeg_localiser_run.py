"""Prediction-level access isolation using actual classical decoder fits."""

from dataclasses import replace
import json
import os

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

import bushmeg_localiser_run as runner
from bushmeg_localiser_design import donor_panel, study_spec, target_manifest
from bushmeg_localiser_report import report
from test_bushmeg_localiser_design import synthetic_subject


class DonorInputs(dict):
    """Fail if source fitting traverses the unscreened participant collection."""

    def __init__(self, values, permitted):
        super().__init__(values)
        self.permitted = set(permitted)
        self.accessed = []

    def __getitem__(self, key):
        if key not in self.permitted:
            raise AssertionError("Source fit accessed a recipient object")
        self.accessed.append(key)
        return super().__getitem__(key)

    def values(self):
        raise AssertionError("Source fit traversed recipient-inclusive inputs")

    def items(self):
        raise AssertionError("Source fit traversed recipient-inclusive inputs")


@pytest.fixture(scope="module")
def fitted_case():
    # Limit oversubscription, not model accuracy or solver tolerances.
    with threadpool_limits(limits=1):
        panel = donor_panel()
        subjects = {pid: synthetic_subject(pid) for pid in panel["donors"]}
        target = synthetic_subject(panel["targets"][0])
        cue = synthetic_subject(panel["targets"][0], task="cue", n_blocks=4)
        inputs = DonorInputs({**subjects, int(target.participant): object()}, panel["donors"])
        bank = runner.fit_source_bank(inputs, panel["donors"])
        manifest = target_manifest(target, study_spec())
        endpoints = {"passive": runner.Endpoint(target, np.asarray(manifest["evaluation_indices"])),
                     "cue": runner.Endpoint(cue, np.arange(len(cue.labels)))}
        cells = {c["budget"]: c for c in manifest["cells"] if c["policy"] == "chronological"}
        calibrated, diagnostics = runner.predict_calibrated(bank, target, cells[2], endpoints)
        yield dict(panel=panel, target=target, cue=cue, bank=bank, inputs=inputs, manifest=manifest,
                   endpoints=endpoints, cells=cells, calibrated=calibrated, diagnostics=diagnostics)


def _assert_same_predictions(first, second):
    assert set(first) == set(second)
    for endpoint in first:
        for kind in ("probabilities", "predictions"):
            assert set(first[endpoint][kind]) == set(second[endpoint][kind])
            for method in first[endpoint][kind]:
                np.testing.assert_array_equal(first[endpoint][kind][method], second[endpoint][kind][method])


def test_source_bank_accesses_only_the_five_declared_donors(fitted_case):
    case = fitted_case
    assert case["inputs"].accessed == case["panel"]["donors"]
    assert case["bank"].donor_ids == tuple(case["panel"]["donors"])
    assert len(case["bank"].labels) == 5 * 720
    assert case["bank"].aligned.shape == (5 * 720, 15)
    np.testing.assert_array_equal(case["bank"].classes, np.arange(1, 17))


def test_probability_shapes_normalization_and_hard_lda_loss(fitted_case):
    case = fitted_case
    outputs = case["calibrated"]
    for endpoint, n in (("passive", 144), ("cue", 64)):
        assert set(outputs[endpoint]["probabilities"]) == {"target_logistic", "target_span", "aligned_source", "pooled_equal", "unlabelled_whitening"}
        for probabilities in outputs[endpoint]["probabilities"].values():
            assert probabilities.shape == (n, 16)
            assert np.isfinite(probabilities).all() and np.all(probabilities >= 0)
            tolerance = max(1e-10, 4 * np.finfo(probabilities.dtype).eps)
            np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=tolerance, rtol=0)
        assert outputs[endpoint]["predictions"]["target_lda"].shape == (n,)
    scores = runner.score_predictions(outputs, case["endpoints"], case["bank"].classes)
    assert len(scores) == 12
    assert scores["passive", "target_lda"]["log_loss"] is None
    assert scores["cue", "target_lda"]["log_loss"] is None
    assert all(0 <= score["balanced_accuracy"] <= 1 for score in scores.values())
    assert all(score["log_loss"] is None or score["log_loss"] >= 0 for score in scores.values())


def test_changed_evaluation_labels_cannot_change_any_predictions(fitted_case):
    case = fitted_case
    target_labels = case["target"].labels.copy()
    evaluation = case["endpoints"]["passive"].rows
    target_labels[evaluation] = target_labels[evaluation] % 16 + 1
    target = replace(case["target"], labels=target_labels)
    cue = replace(case["cue"], labels=case["cue"].labels % 16 + 1)
    endpoints = {"passive": runner.Endpoint(target, evaluation), "cue": runner.Endpoint(cue, case["endpoints"]["cue"].rows)}
    outputs, _ = runner.predict_calibrated(case["bank"], target, case["cells"][2], endpoints)
    _assert_same_predictions(case["calibrated"], outputs)
    _assert_same_predictions(runner.predict_source(case["bank"], case["endpoints"]), runner.predict_source(case["bank"], endpoints))
    before = runner.score_predictions(outputs, case["endpoints"], case["bank"].classes)
    after = runner.score_predictions(outputs, endpoints, case["bank"].classes)
    assert any(before[key]["balanced_accuracy"] != after[key]["balanced_accuracy"] for key in before)


def test_unused_future_target_features_do_not_change_fits_on_fixed_queries(fitted_case):
    case = fitted_case
    features, baseline = case["target"].dct.copy(), case["target"].baseline.copy()
    # The only acquired calibration/P2 rows for chronological k=2 are the first32.
    features[32:] = 1e6
    baseline[32:] = -1e6
    changed = replace(case["target"], dct=features, baseline=baseline)
    outputs, diagnostics = runner.predict_calibrated(case["bank"], changed, case["cells"][2], case["endpoints"])
    _assert_same_predictions(case["calibrated"], outputs)
    assert diagnostics["target_rms"] == case["diagnostics"]["target_rms"]
    assert diagnostics["subspace"] == case["diagnostics"]["subspace"]


def test_p2_whitening_probabilities_ignore_recipient_calibration_labels(fitted_case):
    case = fitted_case
    labels = case["target"].labels.copy()
    rows = np.asarray(case["cells"][2]["calibration_indices"])
    labels[rows] = labels[rows] % 16 + 1
    changed = replace(case["target"], labels=labels)
    outputs, _ = runner.predict_calibrated(case["bank"], changed, case["cells"][2], case["endpoints"])
    for endpoint in outputs:
        np.testing.assert_array_equal(outputs[endpoint]["probabilities"]["unlabelled_whitening"],
                                      case["calibrated"][endpoint]["probabilities"]["unlabelled_whitening"])
    assert not np.allclose(outputs["passive"]["probabilities"]["target_logistic"], case["calibrated"]["passive"]["probabilities"]["target_logistic"])


def test_full_reference_is_independent_and_matches_same_36_trial_target_fit(fitted_case, monkeypatch):
    case = fitted_case
    full, _ = runner.predict_calibrated(case["bank"], case["target"], case["cells"][36], case["endpoints"])

    def forbidden(*args, **kwargs):
        raise AssertionError("The independent target reference called source/alignment machinery")

    monkeypatch.setattr(runner, "fit_source_bank", forbidden)
    monkeypatch.setattr(runner, "fit_target_subspace_readouts", forbidden)
    reference, metadata = runner.predict_reference(case["target"], case["manifest"]["non_test_indices"], case["endpoints"], np.arange(1, 17))
    for endpoint in reference:
        np.testing.assert_allclose(reference[endpoint]["probabilities"]["full_target_logistic"], full[endpoint]["probabilities"]["target_logistic"], atol=2e-6, rtol=2e-6)
        np.testing.assert_array_equal(reference[endpoint]["predictions"]["full_target_lda"], full[endpoint]["predictions"]["target_lda"])
    assert metadata["iterations"] > 0
    scores = runner.score_predictions(reference, case["endpoints"], np.arange(1, 17))
    assert scores["passive", "full_target_lda"]["log_loss"] is None


@pytest.mark.parametrize("corruption", ["shape", "nan", "negative", "unnormalized"])
def test_scoring_rejects_malformed_probabilities(fitted_case, corruption):
    case = fitted_case
    probabilities = case["calibrated"]["passive"]["probabilities"]["pooled_equal"].copy()
    if corruption == "shape":
        probabilities = probabilities[:, :-1]
    elif corruption == "nan":
        probabilities[0, 0] = np.nan
    elif corruption == "negative":
        probabilities[0, 0] = -0.5
    else:
        probabilities *= 0.5
    outputs = {"passive": {"probabilities": {"pooled_equal": probabilities}, "predictions": {}}}
    with pytest.raises(ValueError):
        runner.score_predictions(outputs, case["endpoints"], case["bank"].classes)


def test_combined_runner_plan_and_report_use_neural_baseline_and_cue_cohort(tmp_path, fitted_case):
    """Exercise the runner/reporter schema using clearly synthetic scalar scores."""
    spec = study_spec()
    targets = spec["panels"]["primary"]["targets"]
    context = {
        "spec": spec, "manifests": {pid: fitted_case["manifest"] for pid in targets},
        "endpoint_targets": {"passive": targets, "cue": targets[:2]}, "identity": "synthetic-schema-smoke",
    }
    plan = runner.reporting_plan(context, stages=["classical", "neural"], policies=["chronological"], budgets=[2])
    assert plan["method_specs"]["p3_finetune"]["matched_reference"] == "neural_target_only"
    rows = []
    for cell in plan["expected_cells"]:
        method, target, endpoint = cell["method"], cell["target"], cell["endpoint"]
        score = 0.6 if method in {"pooled_equal", "aligned_source", "p3_finetune"} else 0.3 if method == "neural_target_only" else 0.4
        if method.startswith("full_target"):
            score = 0.75
        rows.append(dict(cell, donors=spec["panels"]["primary"]["donors"], balanced_accuracy=score,
                         log_loss=None if "lda" in method else 2.2 - score, n_calibration=16 * cell["budget"],
                         n_evaluation=144 if endpoint == "passive" else 64,
                         calibration_hash=f"calibration-{target}-{cell['budget']}-{cell['seed']}",
                         evaluation_hash=f"evaluation-{target}-{endpoint}",
                         fit_signature=f"fit-{method}-{target}-{cell['budget']}-{cell['seed']}"))
    metadata = report(rows, tmp_path, plan=plan, make_figures=False, bootstrap_draws=100)
    assert metadata["status"] == "complete"
    assert metadata["endpoint_recipient_counts"] == {"primary/passive": 18, "primary/cue": 2}
    assert metadata["planned_records"] == 20 * (9 + 3)


def test_injected_prepare_classical_finish_cache_and_safe_export(tmp_path, monkeypatch, fitted_case):
    """Run the actual CLI, fitting, cache and report with injected array loading."""
    import bushmeg_localiser_data as data
    import bushmeg_localiser_state as state
    from bushmeg_localiser_design import PARTICIPANTS
    from bushmeg_localiser_report import REQUIRED_FIELDS

    spec = study_spec()
    targets = spec["panels"]["primary"]["targets"]
    subjects = {pid: synthetic_subject(pid) for pid in PARTICIPANTS}
    cues = {pid: synthetic_subject(pid, task="cue", n_blocks=4) for pid in targets[:2]}
    supplied, private, public = (tmp_path / name for name in ("supplied", "private", "public"))
    supplied.mkdir()
    for pid in cues:
        (supplied / f"Part{pid}CueData.mat").touch()
    config = tmp_path / "spec.json"
    config.write_text(json.dumps(spec))
    monkeypatch.setattr(data, "discover_data_dir", lambda path: supplied)
    monkeypatch.setattr(state, "cache_subject", lambda *args, **kwargs: None)
    monkeypatch.setattr(state, "load_subject", lambda path, pid, task="main": (subjects if task == "main" else cues)[pid])
    original_prepare, prepared = state.prepare, []

    def capture_prepare(args):
        context = original_prepare(args)
        prepared.append((args, context))
        return context

    monkeypatch.setattr(state, "prepare", capture_prepare)
    options = ["--config", str(config), "--data-dir", str(supplied),
               "--private-dir", str(private), "--output-dir", str(public),
               "--device", "cpu", "--policies", "chronological", "--budgets", "2",
               "--endpoints", "passive", "cue", "--stages", "classical", "--bootstrap-draws", "100"]
    previous_umask = os.umask(0o077)
    try:
        for command in ("prepare", "classical", "finish"):
            runner.main([command, *options])
        assert len({context["identity"] for _, context in prepared}) == 1
        args, context = prepared[-1]
        assert private.stat().st_mode & 0o777 == 0o700
        assert context["study_dir"].is_relative_to(private)
        rows = state.collect_records(context, stages=["classical"])
        assert len(rows) == 20 * 9
        result = json.loads((public / "last_report.json").read_text())
        assert result["status"] == "complete" and result["missing_records"] == 0
        assert result["endpoint_recipient_counts"] == {"primary/passive": 18, "primary/cue": 2}
        assert (public / "reports" / "classical-chronological" / "REPORT.md").is_file()
        for method in ("source_only", "full_target_logistic", "full_target_lda", "target_logistic", "pooled_equal", "unlabelled_whitening"):
            pair = [r for r in rows if r["target"] == targets[0] and r["method"] == method]
            assert {r["endpoint"] for r in pair} == {"passive", "cue"}
            assert len({r["fit_signature"] for r in pair}) == 1
            assert len({r["calibration_hash"] for r in pair}) == 1
            assert len({r["evaluation_hash"] for r in pair}) == 2
        published = json.loads((public / "scores.json").read_text())
        assert len(published) == len(rows)
        for row in published:
            assert set(row) <= set(REQUIRED_FIELDS) | {"access"}
            assert row["target"].startswith("participant-")
            assert all(pid.startswith("participant-") for pid in row["donors"])
        for path in public.rglob("*"):
            if not path.is_file():
                continue
            assert path.suffix not in {".pt", ".npz", ".mat"}
            if path.suffix in {".json", ".csv", ".md", ".svg"}:
                text = path.read_text()
                assert str(private) not in text and str(supplied) not in text
                assert all(f"p{pid}:main:" not in text and f"p{pid}:cue:" not in text for pid in PARTICIPANTS)
        key = {"panel": "primary", "target": targets[0], "kind": "calibrated", "policy": "chronological", "budget": 2, "seed": 0}

        def must_reuse():
            raise AssertionError("An intact completed fit was unnecessarily recomputed")

        cached = state._cached(context, "classical", key, must_reuse)
        cached[0]["balanced_accuracy"] = -1
        assert state._cached(context, "classical", key, must_reuse)[0]["balanced_accuracy"] >= 0
        with pytest.raises(ValueError, match="identity mismatch"):
            state._cached({**context, "identity": "stale-identity"}, "classical", key, must_reuse)
        cache_path = state._cache_path(context, "classical", key)
        original_bytes = cache_path.read_bytes()
        corrupt = json.loads(original_bytes)
        corrupt["records"][0]["balanced_accuracy"] = -1
        cache_path.write_text(json.dumps(corrupt))
        with pytest.raises(ValueError, match="checksum mismatch"):
            state._cached(context, "classical", key, must_reuse)
        cache_path.write_bytes(original_bytes)
        donor = spec["panels"]["primary"]["donors"][0]
        subjects[donor] = replace(subjects[donor], sha256="changed-input-content")
        with pytest.raises(ValueError, match="different study identity"):
            original_prepare(args)
        args.output_dir = tmp_path / "new-public"
        changed_context = original_prepare(args)
        assert changed_context["identity"] != context["identity"]
        assert state.collect_records(changed_context) == []
        assert len(state.collect_records(context)) == len(rows)
    finally:
        os.umask(previous_umask)
