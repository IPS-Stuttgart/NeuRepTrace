"""Check trial exchangeability, split invariance and actual supervised refits."""

import json

import numpy as np
import pandas as pd
import pytest

from neureptrace import evidence_refits, neural_decode, neural_protocols
from neureptrace.evidence_refits import neural_refits, permutation_refits
from neureptrace.io.dataset import EpochDataset
from neureptrace.observations import ProbabilityObservationTable


@pytest.fixture
def epochs():
    metadata = pd.DataFrame(
        dict(
            participant=np.repeat(["a", "b", "c"], 12),
            run=np.tile(np.repeat([1, 2, 3], 4), 3),
            trial=np.tile(np.arange(12), 3),
            label=np.tile(["one", "two"], 18),
            role=np.tile(["main", "main", "cue", "cue"], 9),
        )
    )
    data = np.random.default_rng(7).normal(size=(36, 2, 16))
    data[:, 0] += (metadata.label == "one").to_numpy()[:, None] * 5
    return EpochDataset(data, np.arange(16) / 128, ["A", "B"], metadata)


def _stub(epochs, seed):
    tables = []
    for subject, trials in epochs.metadata.query("role == 'main'").groupby("participant"):
        y = (trials.label == "two").astype(int).to_numpy()
        tables.append(
            ProbabilityObservationTable.from_decoded_fold(
                probabilities=np.tile([0.6, 0.4], (len(y), 1)),
                test_labels=y,
                predictions=np.zeros(len(y), dtype=int),
                class_names=("one", "two"),
                test_indices=trials.index,
                subject=subject,
                fold=subject,
                decoder="constant",
                backend="stub",
                emission_mode="uncalibrated",
                time=0.0,
                split_id="loso",
                seed=seed,
                preprocessing_hash="none",
                model_hash="constant",
            )
        )
    return ProbabilityObservationTable.concat(tables)


def _refits(epochs, callback=_stub, **overrides):
    settings = dict(
        label_column="label",
        group_column="participant",
        n_permutations=3,
        model_seed=23,
        permutation_seed=14,
        trial_filter={"role": "main"},
        block_columns=["run"],
        trial_id_column="trial",
    )
    return permutation_refits(epochs, callback, **{**settings, **overrides})


def test_refits_reproducible_lazy_and_blocked(epochs):
    original = epochs.metadata.copy()
    seen = []

    def callback(data, seed):
        assert seed == 23
        np.testing.assert_array_equal(data.data, epochs.data)
        frame = data.metadata
        pd.testing.assert_frame_equal(frame.query("role == 'cue'"), original.query("role == 'cue'"))
        for _, run in frame.query("role == 'main'").groupby(["participant", "run"]):
            assert sorted(run.label) == ["one", "two"]
        seen.append(frame.label.tolist())
        return _stub(data, seed)

    observed, nulls, manifest = _refits(epochs, callback)
    assert seen == [original.label.tolist()]
    assert len(manifest["permutation_label_hashes"]) == 0
    draws = list(nulls)
    assert len(seen) == 4 and any(draw != seen[0] for draw in seen[1:])
    assert manifest["block_columns"] == ["participant", "run"]
    assert manifest["model_seed"] == 23 and manifest["permutation_seed"] == 14
    assert manifest["n_selected_trials"] == 18 and manifest["n_movable_blocks"] == 9
    assert len(manifest["permutation_label_hashes"]) == len(draws) == 3
    assert all(len(digest) == 64 for digest in manifest["permutation_label_hashes"])
    observed2, nulls2, manifest2 = _refits(epochs)
    pd.testing.assert_frame_equal(observed.frame, observed2.frame)
    for left, right in zip(draws, nulls2, strict=True):
        pd.testing.assert_frame_equal(left.frame, right.frame)
    assert json.loads(json.dumps(manifest)) == manifest2
    pd.testing.assert_frame_equal(epochs.metadata, original)


def test_custom_callback_cannot_change_declared_preprocessing_between_draws(epochs):
    settings = iter(["pca", "none"])

    def callback(data, seed):
        forecasts = _stub(data, seed)
        forecasts.frame["feature_preprocessor"] = next(settings)
        return forecasts

    _, draws, _ = _refits(epochs, callback)
    with pytest.raises(ValueError, match="analysis settings"):
        next(draws)


def test_draws_include_repeated_and_identity_assignments(epochs):
    epochs.metadata.loc[2:, "role"] = "cue"
    _, nulls, manifest = _refits(epochs, n_permutations=6)
    assert len(list(nulls)) == 6
    hashes = manifest["permutation_label_hashes"]
    assert len(set(hashes)) == 2 and manifest["observed_label_hash"] in hashes


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"block_columns": ["label"]}, "distinct"),
        ({"block_columns": ["participant"]}, "always included"),
        ({"block_columns": ["trial"]}, "exchangeability block"),
        ({"block_columns": ["missing"]}, "complete metadata"),
        ({"trial_filter": {"label": ["one", "two"]}}, "independent"),
        ({"trial_id_column": "run"}, "once per subject"),
        ({"n_permutations": 0}, "n_permutations"),
        ({"permutation_seed": -1}, "permutation_seed"),
        ({"model_seed": True}, "model_seed"),
    ],
)
def test_invalid_designs_fail_before_fit(epochs, kwargs, match):
    with pytest.raises(ValueError, match=match):
        _refits(epochs, lambda *_: pytest.fail("Unexpected fit"), **kwargs)


@pytest.mark.parametrize("change,match", [("stale", "assignment"), ("time", "grid"), ("fold", "folds"), ("seed", "model_seed"), ("trial", "selected epoch")])
def test_invalid_refit_predictions_rejected(epochs, change, match):
    def callback(data, seed):
        out = _stub(data, seed)
        if data.metadata.equals(epochs.metadata):
            return out
        if change == "stale":
            return _stub(epochs, seed)
        column = {"time": "test_time", "fold": "fold", "seed": "seed", "trial": "sample_index"}[change]
        out.frame.loc[0, column] = "bad" if change == "fold" else 99
        return out

    _, draws, _ = _refits(epochs, callback)
    with pytest.raises(ValueError, match=match):
        list(draws)


def test_neural_refits_mne_cli_config_and_recalibration(epochs, tmp_path, monkeypatch):
    import mne

    info = mne.create_info(["A", "B"], 128, "eeg")
    mne.EpochsArray(epochs.data, info, metadata=epochs.metadata, verbose=False).save(tmp_path / "tiny-epo.fif", verbose=False)
    path = tmp_path / "tiny.yml"
    path.write_text(
        """
dataset:
  type: mne_epochs
  epochs: tiny-epo.fif
decoding:
  label_column: label
  trial_filter: {role: main}
neural:
  models: [eegnet]
  seed: 9
  window_ms: 62.5
  calibration: temperature
"""
    )
    fits = []
    original = neural_protocols.fit_source_temperature_scaling

    def calibrate(**kwargs):
        fits.append(kwargs["source_labels"].copy())
        return original(**kwargs)

    monkeypatch.setattr(neural_protocols, "fit_source_temperature_scaling", calibrate)
    observed, draws, manifest = neural_refits(path, overrides=['neural.models=["logistic"]'], block_columns=["run"], n_permutations=2, permutation_seed=14)
    assert len(fits) == 6
    assert observed.validate(profile="canonical").is_valid
    frame = observed.frame
    assert set(frame.backend) == {"sklearn"} and set(frame.decoder) == {"logistic"}
    assert set(frame.seed) == {9} and set(frame.emission_mode) == {"uncalibrated", "calibrated"}
    assert len(frame) == 18 * 2 * 2
    assert frame.is_correct.mean() > 0.9
    nulls = list(draws)
    assert len(fits) == 18 and any(not np.array_equal(a, b) for a, b in zip(fits[:6], fits[6:12], strict=True))
    assert all(not null.frame.model_hash.equals(frame.model_hash) for null in nulls)
    assert all(not null.frame.prob_class_0.equals(frame.prob_class_0) for null in nulls)
    assert manifest["calibration"] == "temperature"
    assert manifest["protocol"] == "loso"
    assert manifest["block_columns"] == ["participant", "run"]


@pytest.mark.parametrize("protocol", ["within", "p1", "p2", "p2-full", "p3", "p3-target", "p4"])
def test_run_grouped_refits(epochs, tmp_path, monkeypatch, protocol):
    path = tmp_path / "config.json"
    options = {"protocol": protocol, "models": ["logistic"], "trial_id_column": "trial"}
    if protocol in ("p2", "p3", "p3-target"):
        options["shots"] = 2
    if protocol == "p3":
        options["calibration"] = "target-temperature"
    path.write_text(json.dumps({"decoding": {"label_column": "label"}, "neural": options}))
    monkeypatch.setattr(evidence_refits, "load_epoch_dataset_from_config", lambda *_, **__: epochs)
    with pytest.raises(ValueError, match="run_column"):
        neural_refits(path, n_permutations=1)
    observed, draws, manifest = neural_refits(path, n_permutations=1, overrides=["neural.run_column=run"])
    assert manifest["block_columns"] == ["participant", "run"]
    expected = {"uncalibrated", "calibrated"} if protocol == "p3" else {"uncalibrated"}
    assert set(observed.frame.emission_mode) == expected
    assert observed.frame.sample_index.nunique() == (36 if protocol == "within" else 12)
    assert next(draws).frame.sample_index.equals(observed.frame.sample_index)


def test_logistic_rejects_unsupported_augmentation(epochs):
    with pytest.raises(ValueError, match="logistic.*augmentation"):
        neural_decode.evaluate_neural_decoders(epochs, label_column="label", models=["logistic"], augmentation={"noise": 0.1})


def test_neural_refits_preserve_custom_exchangeability_blocks(epochs, tmp_path):
    import mne

    info = mne.create_info(["A", "B"], 128, "eeg")
    mne.EpochsArray(epochs.data, info, verbose=False).save(tmp_path / "tiny-epo.fif", verbose=False)
    metadata = epochs.metadata.rename(columns={"run": "block"})
    metadata["block"] = metadata["block"].map({1: "001", 2: "1", 3: "NA"})
    metadata.to_csv(tmp_path / "meta.csv", index=False)
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps({
        "dataset": {"type": "mne_epochs", "epochs": "tiny-epo.fif", "metadata_csv": "meta.csv"},
        "decoding": {"label_column": "label", "group_column": "participant"},
        "neural": {"models": ["logistic"]},
    }), encoding="utf-8")
    _, draws, manifest = neural_refits(path, n_permutations=1, block_columns=["block"])
    assert manifest["n_blocks"] == manifest["n_movable_blocks"] == 9
    assert len(list(draws)) == 1
