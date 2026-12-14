"""Selection independence, train-only scaling and complete neural cache bundles."""

import json

import numpy as np
import pytest

import bushmeg_expanded_neural as control


def _data():
    rng = np.random.default_rng(42)
    signals = rng.normal(size=(720, 3, 60)).astype(np.float32)
    signals[432:576] += 7
    signals[576:] += 50
    labels = np.tile(np.arange(16), 45)
    rows = (np.arange(576), np.arange(432), np.arange(432, 576), np.arange(576, 720))
    return signals, labels, rows


def _predictions(labels, qualities):
    classes = np.unique(labels)
    results = {}
    for epoch, quality in qualities.items():
        probabilities = np.full((144, 16), (1 - quality) / 15)
        probabilities[np.arange(144), np.arange(144) % 16] = quality
        results[epoch] = classes, probabilities, 1 / epoch
    return results


def _fake_train(train, labels, evaluation, sfreq, seed, *, checkpoints, device):
    assert checkpoints == (20, 40, 80)
    assert (sfreq, seed, device) == (600, 29, "cpu")
    qualities = {20: 0.5, 40: 0.8, 80: 0.8} if len(train) == 432 else {20: 0.1, 40: 0.4, 80: 0.9}
    return _predictions(labels, qualities)


def _run(signals, labels, rows, checkpoint_dir, **options):
    return control.neural_control(signals, labels, *rows, 600, options.pop("seed", 29), checkpoint_dir=checkpoint_dir, device=options.pop("device", "cpu"), **options)


def test_epoch_selection_is_independent_of_held_out_labels(monkeypatch, tmp_path):
    signals, labels, rows = _data()
    monkeypatch.setattr(control, "_train_atc", _fake_train)
    first = _run(signals, labels, rows, tmp_path / "first")
    shuffled = labels.copy()
    shuffled[rows[-1]] = np.roll(shuffled[rows[-1]], 1)
    second = _run(signals, shuffled, rows, tmp_path / "second")
    assert first["selected"]["selected_epoch"] == second["selected"]["selected_epoch"] == 40
    assert first["selected"]["selection_loss"] == second["selected"]["selection_loss"] == pytest.approx(-np.log(0.8))
    assert first["selected"]["hits"] == 144 and second["selected"]["hits"] == 0
    assert first["selected"]["log_loss"] == pytest.approx(-np.log(0.4))
    # The outer 80-epoch score is better, but it does not select the epoch.
    assert first[80]["log_loss"] < first["selected"]["log_loss"]
    assert set(first) == {20, 40, 80, "selected"}


def test_inner_and_outer_scalers_fit_only_their_own_training_rows(monkeypatch, tmp_path):
    signals, labels, rows = _data()
    calls = []

    def inspect(train, y, evaluation, sfreq, seed, **options):
        train_rows, evaluation_rows = (rows[1], rows[2]) if len(train) == 432 else (rows[0], rows[3])
        raw_train = signals[train_rows].astype(np.float64)
        mean = raw_train.mean(axis=(0, 2))
        scale = raw_train.std(axis=(0, 2))
        expected_train = ((raw_train - mean[None, :, None]) / scale[None, :, None]).astype(np.float32)
        expected_evaluation = ((signals[evaluation_rows].astype(np.float64) - mean[None, :, None]) / scale[None, :, None]).astype(np.float32)
        np.testing.assert_allclose(train, expected_train, atol=2e-6)
        np.testing.assert_allclose(evaluation, expected_evaluation, atol=2e-6)
        np.testing.assert_array_equal(y, labels[train_rows])
        calls.append(len(train))
        return _fake_train(train, y, evaluation, sfreq, seed, **options)

    monkeypatch.setattr(control, "_train_atc", inspect)
    _run(signals, labels, rows, tmp_path)
    assert calls == [432, 576]


def test_interrupted_outer_trajectory_resumes_without_mixing_checkpoints(monkeypatch, tmp_path):
    signals, labels, rows = _data()
    calls = []

    def interrupted(train, y, evaluation, sfreq, seed, **options):
        calls.append(len(train))
        if len(train) == 576 and calls.count(576) == 1:
            return _predictions(y, {20: 0.01})
        return _fake_train(train, y, evaluation, sfreq, seed, **options)

    monkeypatch.setattr(control, "_train_atc", interrupted)
    with pytest.raises(ValueError, match="Incomplete neural trajectory"):
        _run(signals, labels, rows, tmp_path)
    assert (tmp_path / "inner.json").is_file()
    assert not (tmp_path / "outer.json").exists()
    result = _run(signals, labels, rows, tmp_path)
    assert calls == [432, 576, 576]
    assert result[20]["hits"] == 144
    assert result[20]["log_loss"] == pytest.approx(-np.log(0.1))

    monkeypatch.setattr(control, "_train_atc", lambda *a, **k: pytest.fail("A complete bundle was refitted"))
    monkeypatch.setattr(control.frozen, "scaled_fold", lambda *a, **k: pytest.fail("Cached scores did not need scaling"))
    assert _run(signals, labels, rows, tmp_path) == result
    for name in ("inner.json", "outer.json"):
        path = tmp_path / name
        assert path.stat().st_mode & 0o077 == 0
        bundle = json.loads(path.read_text())
        assert set(bundle["scores"]) == {"20", "40", "80"}
        assert all(set(row) == {"hits", "log_loss", "train_loss"} for row in bundle["scores"].values())


def test_interrupted_inner_selection_writes_no_partial_bundle(monkeypatch, tmp_path):
    signals, labels, rows = _data()
    monkeypatch.setattr(control, "_train_atc", lambda train, y, *a, **k: _predictions(y, {20: 0.5, 40: 0.8}))
    with pytest.raises(ValueError, match="Incomplete neural trajectory"):
        _run(signals, labels, rows, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("change", ["seed", "device", "rows", "test_labels"])
def test_cached_bundle_identity_rejects_mismatched_requests(monkeypatch, tmp_path, change):
    signals, labels, rows = _data()
    monkeypatch.setattr(control, "_train_atc", _fake_train)
    _run(signals, labels, rows, tmp_path)
    options = {}
    if change == "seed":
        options["seed"] = 47
    elif change == "device":
        options["device"] = "cuda"
    elif change == "rows":
        rows = (rows[0], rows[1][::-1], rows[2], rows[3])
    else:
        labels[rows[-1]] = np.roll(labels[rows[-1]], 1)
    monkeypatch.setattr(control, "_train_atc", lambda *a, **k: pytest.fail("Mismatched cache request refitted silently"))
    with pytest.raises(ValueError, match="identity"):
        _run(signals, labels, rows, tmp_path, **options)


@pytest.mark.parametrize("change", ["outer_overlap", "inner_overlap", "short_fit", "invalid_seed"])
def test_invalid_partition_fails_before_training(monkeypatch, tmp_path, change):
    signals, labels, rows = _data()
    options = {}
    if change == "outer_overlap":
        rows = (*rows[:3], rows[2])
    elif change == "inner_overlap":
        rows = (rows[0], rows[1], np.arange(400, 544), rows[3])
    elif change == "short_fit":
        rows = (rows[0][:-1], *rows[1:])
    else:
        options["seed"] = True
    monkeypatch.setattr(control, "_train_atc", lambda *a, **k: pytest.fail("Invalid partition reached training"))
    with pytest.raises(ValueError):
        _run(signals, labels, rows, tmp_path, **options)


def test_cpu_seed13_helper_matches_original_trajectory():
    pytest.importorskip("braindecode")
    import torch
    import bushmeg_atcnet_controls as original

    torch.set_num_threads(1)
    rng = np.random.default_rng(13)
    signals = rng.normal(size=(38, 4, 60)).astype(np.float32)
    labels = np.tile([2, 4, 7, 9], 8)
    expected = original.train_atc(signals[:32], labels, signals[32:], 600, checkpoints=(1, 2), device="cpu")
    actual = control._train_atc(signals[:32], labels, signals[32:], 600, 13, checkpoints=(1, 2), device="cpu")
    for epoch in (1, 2):
        np.testing.assert_array_equal(actual[epoch][0], expected[epoch][0])
        np.testing.assert_allclose(actual[epoch][1], expected[epoch][1], atol=1e-6)
        assert actual[epoch][2] == pytest.approx(expected[epoch][2], abs=1e-7)
    before = torch.random.get_rng_state()
    other_seed = control._train_atc(signals[:32], labels, signals[32:], 600, 29, checkpoints=(1,), device="cpu")
    assert not np.allclose(other_seed[1][1], actual[1][1])
    assert torch.equal(before, torch.random.get_rng_state())
