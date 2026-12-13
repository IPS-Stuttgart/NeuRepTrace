"""Synthetic BUSH-MEG tests: real feature cache, paired runner and access boundaries."""

import hashlib

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from neureptrace import bushmeg_full_access_oracle as oracle
from neureptrace import bushmeg_oracle as cli
from neureptrace import bushmeg_paired_protocols as paired
from neureptrace import bushmeg_protocol_features as features
from neureptrace import bushmeg_task_controls as controls


def synthetic_cache(directory, pid):
    rng = np.random.default_rng(pid)
    times = np.arange(-100, 101) / 200
    scales = np.zeros((5, 4))
    for i, center in enumerate(features.CENTERS):
        window = features.WindowSpec(center, features.WIDTH)
        scales[i, 0] = np.sqrt(features._sample_indices_for_window(times, window).size)
    starts = np.tile(10 * np.arange(144), 5)
    np.savez(
        features._cache_path(directory, pid, "main"), version=features.CACHE_VERSION,
        sha256=hashlib.sha256(str(pid).encode()).hexdigest(), times=times,
        dct=rng.normal(size=(720, 20, 2)), baseline=rng.normal(size=(720, 2)),
        labels=np.tile(np.arange(16), 45), channels=["a", "b"], dc_scale=scales.ravel(),
        trial_ids=[f"{pid}:main:{i}" for i in range(720)], groups=np.repeat(np.arange(5), 144),
        sampleinfo=np.column_stack([starts, starts + 5]),
    )


@pytest.fixture
def primary_run(tmp_path, monkeypatch):
    people = (1, 2, 3)
    primary, private, output = tmp_path / "primary", tmp_path / "private", tmp_path / "summary.json"
    published = tmp_path / "published.json"
    monkeypatch.setattr(paired, "PARTICIPANTS", people)
    monkeypatch.setattr(oracle, "PARTICIPANTS", people)
    for p in people:
        synthetic_cache(tmp_path, p)
    with threadpool_limits(limits=1):
        paired.run(tmp_path, primary, people, (8,), oracle.SEEDS)
    folds = [oracle.read(primary / f"fold-{p}.json") for p in people]
    provenance = oracle.read(primary / "provenance.json")
    hashes = {"input_sha256_set": oracle.hash_set(provenance["input_sha256"].values())}
    for key in ("manifest_sha256", "evaluation_sha256"):
        hashes[key + "_set"] = oracle.hash_set(f[key] for f in folds)
    paired._write_json(published, hashes)
    return people, primary, private, output, published


def test_full_access_and_primary_replay_boundaries(tmp_path, primary_run, monkeypatch):
    people, primary, private, output, published = primary_run
    fit_source, score_anchors = oracle.fit_source, oracle.score_anchors
    fit_whitener, project_eval = features.SubjectFeatures.fit_whitener, controls.project_eval
    source_fits, target_calls = {}, []
    active = None
    whiten_calls, anchor_calls = [], []

    def source_trace(sources, labels, pid):
        assert pid not in sources and pid not in labels
        assert set(sources) == set(labels) == set(people) - {pid}
        for q in sources:
            assert len(sources[q]) == len(labels[q]) == 720
            np.testing.assert_array_equal(labels[q], np.tile(np.arange(16), 45))
        assert pid not in source_fits
        source = fit_source(sources, labels, pid)
        source_fits[pid] = source
        return source

    def whiten_trace(subject, rows):
        if active is not None:
            pid, expected_rows = active
            assert int(subject.participant) == pid
            np.testing.assert_array_equal(rows, expected_rows)
            whiten_calls.append(pid)
        return fit_whitener(subject, rows)

    def anchor_trace(x_train, y_train, x_eval, classes, template):
        assert active is not None
        pid, rows = active
        assert len(x_train) == len(rows) and len(x_eval) == 144
        np.testing.assert_array_equal(y_train, np.tile(np.arange(16), 45)[rows])
        np.testing.assert_array_equal(template, source_fits[pid][0])
        anchor_calls.append(pid)
        return project_eval(x_train, y_train, x_eval, classes, template)

    def score_trace(target, rows, main, evaluation, source):
        nonlocal active
        pid = int(target.participant)
        assert target is main and source is source_fits[pid]
        expected = oracle.read(primary / "manifests" / f"part-{pid}.json")
        np.testing.assert_array_equal(evaluation, expected["evaluation_indices"])
        call = sum(p == pid for p, _ in target_calls)
        if call < len(oracle.SEEDS):
            np.testing.assert_array_equal(rows, expected["cells"][call]["calibration_indices"])
            assert len(rows) == 128 and not np.intersect1d(rows, evaluation).size
        else:
            assert call == len(oracle.SEEDS)
            np.testing.assert_array_equal(rows, np.arange(720))
            assert np.intersect1d(rows, evaluation).size == 144
        target_calls.append((pid, len(rows)))
        active = (pid, rows)
        try:
            return score_anchors(target, rows, main, evaluation, source)
        finally:
            active = None

    monkeypatch.setattr(oracle, "fit_source", source_trace)
    monkeypatch.setattr(oracle, "score_anchors", score_trace)
    monkeypatch.setattr(features.SubjectFeatures, "fit_whitener", whiten_trace)
    monkeypatch.setattr(controls, "project_eval", anchor_trace)
    assert cli.main([
        "full_access", "--cache-dir", str(tmp_path), "--primary", str(primary),
        "--primary-manifest", str(published), "--private", str(private), "--output", str(output),
    ]) == 0
    expected_calls = [(p, n) for p in people for n in [128] * len(oracle.SEEDS) + [720]]
    assert target_calls == expected_calls
    assert whiten_calls == anchor_calls == [p for p, _ in expected_calls]
    summary = oracle.read(output)
    receipts = [oracle.read(private / f"full-access-oracle-{p}.json") for p in people]
    assert summary["protocol"] == "O" and summary["generalization_estimate"] is False
    assert summary["oracle_mode"] == "full_access"
    assert summary["source_trials_per_fold"] == 1440
    assert summary["target_fit_trials"] == 720
    assert summary["target_scored_trials"] == summary["target_reused_trials"] == 144
    assert summary["verified_primary_cells"] == 15
    values = 100 * np.array([r["balanced_accuracy"] for r in receipts])
    assert summary["balanced_accuracy_percent"] == oracle._summary(values)
    draws = np.random.default_rng(20261210).integers(len(people), size=(10000, len(people)))
    lo, hi = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    assert summary["balanced_accuracy_percent"] == {"n": len(people), "mean": values.mean(), "lower95": lo, "upper95": hi}
    for p, receipt in zip(people, receipts):
        assert receipt["oracle_mode"] == "full_access"
        assert receipt["target"] == p
        assert receipt["target_fit_indices"] == list(range(720))
        assert receipt["evaluation_indices"] == oracle.read(primary / "manifests" / f"part-{p}.json")["evaluation_indices"]
    for field in ("target_fit_indices", "evaluation_indices", "target", "input_sha256"):
        assert field not in summary
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        oracle.main([
            "--cache-dir", str(tmp_path), "--primary", str(primary),
            "--primary-manifest", str(published), "--private", str(private), "--output", str(output),
        ])


def test_tampering_fails_without_new_receipts_or_aggregate(tmp_path, primary_run):
    people, primary, private, output, published = primary_run
    hashes = oracle.read(published)
    paired._write_json(published, {**hashes, "evaluation_sha256_set": "wrong"})
    with pytest.raises(ValueError, match="paper's primary manifest"):
        oracle.run(tmp_path, primary, private, output, published)
    paired._write_json(published, hashes)
    # Corrupt the LAST fold: no partial receipt should survive earlier successful folds.
    path = primary / f"fold-{people[-1]}.json"
    fold = oracle.read(path)
    fold["cells"][0]["balanced_accuracy"]["source_aligned"] += 0.01
    paired._write_json(path, fold)
    with threadpool_limits(limits=1), pytest.raises(ValueError, match="replay mismatch"):
        oracle.run(tmp_path, primary, private, output, published)
    fold["evaluation_sha256"] = "wrong"
    paired._write_json(path, fold)
    with pytest.raises(ValueError, match="split mismatch"):
        oracle.run(tmp_path, primary, private, output, published)
    provenance = oracle.read(primary / "provenance.json")
    provenance["input_sha256"]["1"] = "wrong"
    paired._write_json(primary / "provenance.json", provenance)
    with pytest.raises(ValueError, match="Cache input hashes"):
        oracle.run(tmp_path, primary, private, output, published)
    assert not output.exists()
    assert not private.exists()


def test_matched_overlap_alias_keeps_historical_output(tmp_path, monkeypatch):
    # Exercise the stage dispatch without an expensive MILP: the independent-halves
    # feasibility and raw interval boundaries are covered in test_bushmeg_task_controls.
    people = (1, 2, 3)
    for p in people:
        synthetic_cache(tmp_path, p)
    monkeypatch.setattr(controls, "PARTICIPANTS", people)
    assert controls.oracle_record is controls.matched_overlap_record
    target = features.load_subject(tmp_path, 1)
    manifest = paired.freeze_target_split(target, (8,), controls.SEEDS)
    evaluation = np.asarray(manifest["evaluation_indices"])
    calibration = np.asarray(manifest["cells"][0]["calibration_indices"])
    assert len(calibration) == 128 and not np.intersect1d(calibration, evaluation).size
    normalization_calls = []

    def trace_normalization(subject, rows):
        np.testing.assert_array_equal(rows, calibration)
        normalization_calls.append(int(subject.participant))
        return paired.fit_normalization(subject, rows)

    def fixed_halves(indices, labels, intervals, seed):
        np.testing.assert_array_equal(indices, evaluation)
        # Each synthetic block includes all sixteen classes exactly once.
        return 1, indices[:16], indices[16:32]

    monkeypatch.setattr(controls, "fit_normalization", trace_normalization)
    monkeypatch.setattr(controls, "independent_halves", fixed_halves)
    with threadpool_limits(limits=1):
        common = ["--cache-dir", str(tmp_path), "--targets", "1"]
        controls.main(["--stage", "oracle", *common, "--output-dir", str(tmp_path / "oracle")])
        assert cli.main(["matched_overlap", *common, "--output-dir", str(tmp_path / "matched_overlap")]) == 0
    assert normalization_calls == [1, 1]
    old = oracle.read(tmp_path / "oracle" / "oracle-1.json")
    new = oracle.read(tmp_path / "matched_overlap" / "oracle-1.json")
    old.pop("elapsed_seconds")
    new.pop("elapsed_seconds")
    assert old == new
    assert new["subsets"] == [evaluation[:16].tolist(), evaluation[16:32].tolist()]
    (aa, ab), (ba, bb) = new["balanced_accuracy"]
    assert new["overlap_pp"] == pytest.approx(50 * (aa + bb - ab - ba))
    assert new["stage"] == "oracle"
    assert new["protocol"] == "O" and new["generalization_estimate"] is False
    assert new["oracle_mode"] == "matched_overlap"
    assert not (tmp_path / "matched_overlap" / "full-access-oracle-1.json").exists()
