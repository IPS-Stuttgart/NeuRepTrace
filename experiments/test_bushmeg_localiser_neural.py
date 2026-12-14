"""Recipient isolation, source-only cache identity and actual optional ATCNet use."""

import copy

import numpy as np
import pytest

import bushmeg_localiser_neural as neural


def _data():
    rng = np.random.default_rng(42)
    signals = rng.normal(size=(52, 3, 60)).astype(np.float32)
    signals[32:40] += 8
    signals[40:] += 30
    labels = np.tile([2, 4, 7, 9], 13)
    return signals, labels


@pytest.fixture
def backend(monkeypatch):
    calls = []

    def fit(train, targets, n_classes, sfreq, seed, *, epochs, learning_rate, policy, device, initial_state=None):
        calls.append({"train": train.copy(), "targets": targets.copy(), "initial_state": copy.deepcopy(initial_state), "epochs": epochs})
        if initial_state is None:
            state = {"bias": np.arange(n_classes, dtype=float) / n_classes}
        else:
            # Deliberately mutate the supplied state, as an optimiser would.
            state = initial_state
        for label in range(n_classes):
            state["bias"][label] += float(train[targets == label].mean())
        return state, {"epochs_completed": epochs, "train_loss": 0.7, "stopping_rule": "fixed_epoch_budget", "converged": None}

    def predict(state, inputs, n_classes, sfreq, seed, *, batch_size, device):
        # A misbehaving inference backend must not mutate the cached source.
        state["bias"][0] += 0.01
        logits = np.broadcast_to(state["bias"], (len(inputs), n_classes)).copy()
        logits -= logits.max(axis=1, keepdims=True)
        out = np.exp(logits)
        return out / out.sum(axis=1, keepdims=True)

    monkeypatch.setattr(neural, "_fit_atcnet", fit)
    monkeypatch.setattr(neural, "_predict_atcnet", predict)
    return calls


def _source(signals, labels, **kwargs):
    return neural.fit_donor_model(signals, labels, np.arange(32), sfreq=600, seed=13, device="cpu", **kwargs)


def test_unused_target_signals_and_labels_cannot_change_donor_fit_or_cache_identity(backend):
    signals, labels = _data()
    first = _source(signals, labels)
    changed = signals.copy()
    changed[32:] = np.nan  # Inaccessible rows are not even checked by the fit.
    relabelled = labels.copy()
    relabelled[32:] += 1000
    second = _source(changed, relabelled)
    assert first.identity == second.identity
    np.testing.assert_array_equal(first.state["bias"], second.state["bias"])
    np.testing.assert_array_equal(backend[0]["train"], backend[1]["train"])
    assert first.metadata["source_feature_trials"] == 32
    assert first.metadata["target_feature_trials"] == 0
    expected_mean = signals[:32].astype(np.float64).mean(axis=(0, 2))
    np.testing.assert_allclose(first.mean, expected_mean)


def test_each_recipient_starts_from_the_same_donor_snapshot(backend):
    signals, labels = _data()
    source = _source(signals, labels)
    original = copy.deepcopy(source.state)
    before = neural.predict(source, signals[40:], device="cpu")
    first = neural.fit_calibrated_model(source, signals[32:40], labels[32:40], seed=29, device="cpu")
    neural.fit_calibrated_model(source, -signals[32:40], labels[32:40], seed=29, device="cpu")
    repeated = neural.fit_calibrated_model(source, signals[32:40], labels[32:40], seed=29, device="cpu")
    np.testing.assert_array_equal(first.state["bias"], repeated.state["bias"])
    np.testing.assert_array_equal(source.state["bias"], original["bias"])
    np.testing.assert_array_equal(neural.predict(source, signals[40:], device="cpu"), before)
    for call in backend[1:]:
        np.testing.assert_array_equal(call["initial_state"]["bias"], original["bias"])
    with pytest.raises(ValueError, match="donor-only"):
        neural.fit_calibrated_model(first, signals[32:40], labels[32:40], seed=29, device="cpu")


def test_evaluation_features_do_not_change_recipient_fits_and_access_is_explicit(backend):
    signals, labels = _data()
    source = _source(signals, labels)
    first = neural.predict_localiser_arms(source, signals[32:40], labels[32:40], signals[40:], seed=29, device="cpu")
    second = neural.predict_localiser_arms(source, signals[32:40], labels[32:40], signals[40:] + 1e5, seed=29, device="cpu")
    assert len(backend) == 5
    for a, b in ((backend[1], backend[3]), (backend[2], backend[4])):
        np.testing.assert_array_equal(a["train"], b["train"])
        np.testing.assert_array_equal(a["targets"], b["targets"])
    assert backend[2]["initial_state"] is None
    assert backend[2]["epochs"] == 80 and backend[1]["epochs"] == 20
    np.testing.assert_allclose(backend[2]["train"].mean(axis=(0, 2)), 0, atol=1e-6)
    assert first["metadata"] == second["metadata"]
    for arm, source_count, target_count in (("p1", 32, 0), ("p3_finetune", 32, 8), ("target_only", 0, 8)):
        metadata = first["metadata"][arm]
        assert metadata["source_labeled_trials"] == metadata["source_feature_trials"] == source_count
        assert metadata["target_labeled_trials"] == metadata["target_feature_trials"] == target_count
        assert metadata["target_validation_trials"] == 0
        assert metadata["selection_source_trials"] == metadata["selection_target_trials"] == 0
        assert metadata["fit"]["converged"] is None
    assert first["metadata"]["p3_finetune"]["target_preprocessing_trials"] == 0
    assert first["metadata"]["target_only"]["target_preprocessing_trials"] == 8
    np.testing.assert_array_equal(first["classes"], [2, 4, 7, 9])


def test_donor_cache_identity_changes_for_training_signal_label_and_policy_changes(backend):
    signals, labels = _data()
    original = _source(signals, labels)
    changed = signals.copy()
    changed[0, 0, 0] += 1
    assert _source(changed, labels).identity != original.identity
    relabelled = labels.copy()
    relabelled[:4] = relabelled[:4][::-1]
    assert _source(signals, relabelled).identity != original.identity
    assert _source(signals, labels, policy=neural.ATCNetPolicy(source_epochs=21)).identity != original.identity


@pytest.mark.parametrize("problem", ["class_identity", "unequal_counts", "shape", "nan"])
def test_invalid_calibration_is_rejected_before_backend_training(backend, problem):
    signals, labels = _data()
    source = _source(signals, labels)
    calibration, y = signals[32:40].copy(), labels[32:40].copy()
    if problem == "class_identity":
        y[y == 9] = 99
    elif problem == "unequal_counts":
        y[0] = y[1]
    elif problem == "shape":
        calibration = calibration[:, :2]
    else:
        calibration[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        neural.fit_calibrated_model(source, calibration, y, seed=29, device="cpu")
    assert len(backend) == 1


def test_optional_private_checkpoint_roundtrip_and_refusal_of_mismatched_training(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    signals, labels = _data()
    calls = []

    def fit(*args, **kwargs):
        calls.append(1)
        return {"weight": torch.tensor([1.0, 2.0])}, {"epochs_completed": 20, "train_loss": 0.5, "converged": None}

    monkeypatch.setattr(neural, "_fit_atcnet", fit)
    path = tmp_path / "private-donor.pt"
    first = _source(signals, labels, checkpoint_path=path)
    relabelled = labels.copy()
    relabelled[32:] += 1000
    second = _source(signals, relabelled, checkpoint_path=path)
    assert calls == [1]
    assert path.stat().st_mode & 0o077 == 0
    assert first.metadata == second.metadata and first.identity == second.identity
    assert torch.equal(first.state["weight"], second.state["weight"])
    changed = signals.copy()
    changed[0, 0, 0] += 1
    with pytest.raises(ValueError, match="identity"):
        _source(changed, labels, checkpoint_path=path)


def test_optional_real_atcnet_finetuning_isolated_and_probabilities_valid():
    pytest.importorskip("braindecode")
    import torch

    torch.set_num_threads(1)
    signals, labels = _data()
    policy = neural.ATCNetPolicy(source_epochs=1, adaptation_epochs=1, scratch_epochs=1)
    before_rng = torch.random.get_rng_state()
    source = _source(signals, labels, policy=policy)
    saved = {name: value.clone() for name, value in source.state.items()}
    # One labelled example per class, with no validation or evaluation labels.
    result = neural.predict_localiser_arms(source, signals[32:36], labels[32:36], signals[40:], seed=29, device="cpu")
    assert torch.equal(before_rng, torch.random.get_rng_state())
    assert all(torch.equal(value, saved[name]) for name, value in source.state.items())
    for probabilities in result["probabilities"].values():
        assert probabilities.shape == (12, 4)
        assert np.isfinite(probabilities).all()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    assert result["metadata"]["p3_finetune"]["target_labeled_trials"] == 4
    assert result["metadata"]["target_only"]["target_validation_trials"] == 0
