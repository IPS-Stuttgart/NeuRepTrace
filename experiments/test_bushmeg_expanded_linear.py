"""Expanded-grid selection, private checkpoint recovery and held-out isolation."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.fft import dct

import bushmeg_expanded_linear as control


def _settings(representation="raw"):
    rng = np.random.default_rng(42)
    signals = rng.normal(size=(64, 3, 9)).astype(np.float32)
    signals[48:] = 4 * signals[48:] + 3
    blocks = [dct(signals[:, :, s].astype(float), type=2, norm="ortho", axis=2)[:, :, :3].transpose(0, 2, 1) for s in (slice(0, 5), slice(4, 9))]
    return dict(
        signals=signals, dct_features=np.concatenate(blocks, axis=1),
        dc_scale=np.tile([np.sqrt(5), 0, 0], 2), labels=np.tile(np.arange(100, 116), 4),
        groups=np.repeat(np.arange(4), 16), fit_rows=np.arange(48), inner_train_rows=np.arange(32),
        inner_validation_rows=np.arange(32, 48), test_rows=np.arange(48, 64), representation=representation,
        baseline_means=rng.normal(size=(64, 3)),
    )


def _fake_fit(calls, best=1e-4, fail_at=None, tie=False):
    def fit(features, labels, classes, penalty, model=None):
        assert model is None  # Candidate fits and outer refits must start fresh.
        calls.append((len(labels), penalty, features.copy()))
        if fail_at is not None and len(labels) == 32 and penalty == fail_at:
            raise RuntimeError("Interrupted inner fit")
        q = 0.8 if tie or penalty == best else 0.2

        def probabilities(features):
            p = np.full((len(features), 16), (1 - q) / 15)
            p[np.arange(len(features)), np.arange(len(features)) % 16] = q
            return p

        return SimpleNamespace(predict_proba=probabilities, classes_=classes, n_iter_=np.array([7]))
    return fit


@pytest.mark.parametrize("representation", ["raw", "dct", "dct-white"])
def test_fresh_candidates_reuse_preprocessing_and_ignore_held_out_labels(monkeypatch, tmp_path, representation):
    settings = _settings(representation)
    calls, transformations = [], []
    original = control.base._feature_pair
    expected_inner, _ = original(
        settings["signals"], settings["dct_features"], settings["dc_scale"], settings["inner_train_rows"],
        settings["inner_validation_rows"], representation, settings["baseline_means"],
    )
    expected_full, _ = original(
        settings["signals"], settings["dct_features"], settings["dc_scale"], settings["fit_rows"],
        settings["test_rows"], representation, settings["baseline_means"],
    )

    def observe(signals, dcts, scale, training, evaluation, representation, baselines):
        transformations.append((training.copy(), evaluation.copy()))
        return original(signals, dcts, scale, training, evaluation, representation, baselines)

    monkeypatch.setattr(control.base, "_feature_pair", observe)
    monkeypatch.setattr(control.base, "_fit_model", _fake_fit(calls))
    cache = tmp_path / "private"
    first = control.expanded_linear_control(**settings, checkpoint_dir=cache)
    text = (cache / "selection.json").read_text()
    settings["labels"][48:] = np.roll(settings["labels"][48:], 1)
    settings["signals"][48:] *= 10
    second = control.expanded_linear_control(**settings, checkpoint_dir=cache)

    assert first["selected_C"] == second["selected_C"] == 1e-4
    assert first["selection_boundary"] == second["selection_boundary"] == "interior"
    assert first["selection_loss"] == second["selection_loss"] == pytest.approx(-np.log(0.8))
    assert first["validation_grid"] == second["validation_grid"]
    assert first["hits"] == 16 and second["hits"] == 0
    assert [(n, c) for n, c, _ in calls] == [(32, c) for c in control.C_GRID] + [(48, 1e-4), (48, 1e-4)]
    for _, _, features in calls[:8]:
        np.testing.assert_array_equal(features, expected_inner)
    np.testing.assert_array_equal(calls[8][2], expected_full)
    # A complete cache avoids allocating or fitting the inner matrices again.
    assert [len(train) for train, _ in transformations] == [32, 48, 48]
    np.testing.assert_array_equal(transformations[0][1], settings["inner_validation_rows"])
    np.testing.assert_array_equal(transformations[1][1], settings["test_rows"])
    assert (cache / "selection.json").read_text() == text
    payload = json.loads(text)
    assert set(payload) == {"schema", "context_sha256", "grid", "completed"}
    assert all(set(row) == {"C", "log_loss", "n_iter"} for row in payload["completed"])
    assert len(payload["completed"]) == len(control.C_GRID) == 8
    assert cache.stat().st_mode & 0o777 == 0o700
    assert (cache / "selection.json").stat().st_mode & 0o777 == 0o600


def test_resume_preserves_completed_candidates_and_matches_fresh_run(monkeypatch, tmp_path):
    settings = _settings()
    calls = []
    cache = tmp_path / "resumed"
    monkeypatch.setattr(control.base, "_fit_model", _fake_fit(calls, fail_at=0.001))
    with pytest.raises(RuntimeError, match="Interrupted inner fit"):
        control.expanded_linear_control(**settings, checkpoint_dir=cache)
    payload = json.loads((cache / "selection.json").read_text())
    assert [row["C"] for row in payload["completed"]] == list(control.C_GRID[:2])
    calls.clear()
    monkeypatch.setattr(control.base, "_fit_model", _fake_fit(calls))
    resumed = control.expanded_linear_control(**settings, checkpoint_dir=cache)
    assert [(n, c) for n, c, _ in calls] == [(32, c) for c in control.C_GRID[2:]] + [(48, 1e-4)]
    fresh = control.expanded_linear_control(**settings, checkpoint_dir=tmp_path / "fresh")
    assert resumed == fresh


def test_real_sklearn_candidates_are_numerically_identical_after_resume(monkeypatch, tmp_path):
    settings = _settings("dct-white")
    fresh = control.expanded_linear_control(**settings, checkpoint_dir=tmp_path)
    path = tmp_path / "selection.json"
    checkpoint = json.loads(path.read_text())
    checkpoint["completed"] = checkpoint["completed"][:2]
    path.write_text(json.dumps(checkpoint))
    original = control.base._fit_model
    calls = []

    def observe(features, labels, classes, penalty, model=None):
        assert model is None
        calls.append((len(labels), penalty))
        return original(features, labels, classes, penalty)

    monkeypatch.setattr(control.base, "_fit_model", observe)
    resumed = control.expanded_linear_control(**settings, checkpoint_dir=tmp_path)
    assert calls == [(32, c) for c in control.C_GRID[2:]] + [(48, fresh["selected_C"])]
    assert fresh["hits"] == resumed["hits"]
    assert fresh["selected_C"] == resumed["selected_C"]
    assert fresh["selection_boundary"] == resumed["selection_boundary"]
    for key in ("selection_loss", "log_loss"):
        assert fresh[key] == pytest.approx(resumed[key], rel=0, abs=1e-12)
    np.testing.assert_allclose(
        [row["log_loss"] for row in fresh["validation_grid"]],
        [row["log_loss"] for row in resumed["validation_grid"]], rtol=0, atol=1e-12,
    )
    assert 0 <= resumed["hits"] <= 16 and np.isfinite(resumed["log_loss"])


@pytest.mark.parametrize("damage", ["grid", "loss", "duplicate", "unexpected", "context", "iterations", "json"])
def test_malformed_checkpoint_fails_before_feature_allocation(monkeypatch, tmp_path, damage):
    settings = _settings()
    monkeypatch.setattr(control.base, "_fit_model", _fake_fit([]))
    control.expanded_linear_control(**settings, checkpoint_dir=tmp_path)
    path = tmp_path / "selection.json"
    value = json.loads(path.read_text())
    if damage == "grid":
        value["grid"][-1] = 1000
    elif damage == "loss":
        value["completed"][0]["log_loss"] = float("nan")
    elif damage == "duplicate":
        value["completed"][1]["C"] = value["completed"][0]["C"]
    elif damage == "unexpected":
        value["completed"][0]["test_labels"] = []
    elif damage == "context":
        value["context_sha256"] = "0" * 64
    elif damage == "iterations":
        value["completed"][0]["n_iter"] = -1
    path.write_text("{" if damage == "json" else json.dumps(value))
    monkeypatch.setattr(control.base, "_feature_pair", lambda *a, **kw: pytest.fail("Invalid checkpoint reached feature allocation"))
    with pytest.raises(ValueError, match="[Vv]alidation"):
        control.expanded_linear_control(**settings, checkpoint_dir=tmp_path)


def test_training_label_change_invalidates_cached_selection(monkeypatch, tmp_path):
    settings = _settings()
    monkeypatch.setattr(control.base, "_fit_model", _fake_fit([]))
    control.expanded_linear_control(**settings, checkpoint_dir=tmp_path)
    settings["labels"][:16] = np.roll(settings["labels"][:16], 1)
    monkeypatch.setattr(control.base, "_feature_pair", lambda *a, **kw: pytest.fail("Mismatched cache reached fitting"))
    with pytest.raises(ValueError, match="training context"):
        control.expanded_linear_control(**settings, checkpoint_dir=tmp_path)


@pytest.mark.parametrize("field,rows", [("test_rows", np.arange(32, 48)), ("inner_validation_rows", np.arange(16, 32))])
def test_overlap_is_rejected_before_cache_creation(monkeypatch, tmp_path, field, rows):
    settings = _settings()
    settings[field] = rows
    monkeypatch.setattr(control.base, "_feature_pair", lambda *a, **kw: pytest.fail("Invalid fold reached fitting"))
    cache = tmp_path / "not-created"
    with pytest.raises(ValueError, match="disjoint"):
        control.expanded_linear_control(**settings, checkpoint_dir=cache)
    assert not cache.exists()


@pytest.mark.parametrize("best,boundary", [(1e-5, "low"), (100.0, "high")])
def test_reports_expanded_grid_endpoint_selection(monkeypatch, tmp_path, best, boundary):
    monkeypatch.setattr(control.base, "_fit_model", _fake_fit([], best=best))
    result = control.expanded_linear_control(**_settings(), checkpoint_dir=tmp_path)
    assert result["selected_C"] == best and result["selection_boundary"] == boundary


def test_validation_tie_chooses_smallest_penalty_parameter(monkeypatch, tmp_path):
    monkeypatch.setattr(control.base, "_fit_model", _fake_fit([], tie=True))
    result = control.expanded_linear_control(**_settings(), checkpoint_dir=tmp_path)
    assert result["selected_C"] == control.C_GRID[0]


def test_protocol_specific_grid_is_fixed_cached_and_defines_its_boundary(monkeypatch, tmp_path):
    calls = []
    grid = control.C_GRID[:6]
    monkeypatch.setattr(control.base, "_fit_model", _fake_fit(calls, best=1.0))
    result = control.expanded_linear_control(**_settings(), checkpoint_dir=tmp_path, c_grid=grid)
    assert result["c_grid"] == list(grid)
    assert result["selected_C"] == 1.0 and result["selection_boundary"] == "high"
    assert [(n, c) for n, c, _ in calls] == [(32, c) for c in grid] + [(48, 1.0)]
    assert json.loads((tmp_path / "selection.json").read_text())["grid"] == list(grid)
    monkeypatch.setattr(control.base, "_feature_pair", lambda *a, **kw: pytest.fail("Changed grid reached feature allocation"))
    with pytest.raises(ValueError, match="fixed C grid"):
        control.expanded_linear_control(**_settings(), checkpoint_dir=tmp_path)


@pytest.mark.parametrize("grid", [(0, 1), (1, 0.1), (0.1, 0.1), (0.1, float("nan")), (0.1, True), (1.0,)])
def test_invalid_grid_fails_before_cache_creation(monkeypatch, tmp_path, grid):
    monkeypatch.setattr(control.base, "_feature_pair", lambda *a, **kw: pytest.fail("Invalid grid reached fitting"))
    cache = tmp_path / "not-created"
    with pytest.raises(ValueError, match="fixed C grid"):
        control.expanded_linear_control(**_settings(), checkpoint_dir=cache, c_grid=grid)
    assert not cache.exists()


def test_failed_atomic_publication_keeps_previous_complete_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(control.base, "_fit_model", _fake_fit([]))
    original = os.replace
    writes = 0

    def interrupted(source, target):
        nonlocal writes
        writes += 1
        if writes == 3:
            raise OSError("Interrupted checkpoint publication")
        return original(source, target)

    monkeypatch.setattr(control.os, "replace", interrupted)
    with pytest.raises(OSError, match="Interrupted checkpoint publication"):
        control.expanded_linear_control(**_settings(), checkpoint_dir=tmp_path)
    checkpoint = json.loads((tmp_path / "selection.json").read_text())
    assert [row["C"] for row in checkpoint["completed"]] == list(control.C_GRID[:2])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["selection.json"]
