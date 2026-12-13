"""Trial-level independence and output contracts for neural decoding."""

import json

import numpy as np
import pandas as pd
import pytest

from neureptrace import evidence_refits, neural_decode
from neureptrace.io.dataset import EpochDataset
from neureptrace.observation_schema import validate_probability_observations


@pytest.fixture
def dataset():
    metadata = pd.DataFrame(
        {
            "participant": np.repeat(["a", "b", "c"], 8),
            "run": np.tile(np.repeat([1, 2], 4), 3),
            "label": np.tile(["left", "right"], 12),
            "role": np.tile(["main", "main", "cue", "cue"], 6),
        }
    )
    data = np.random.default_rng(0).normal(size=(24, 3, 32))
    data[:, 0, :] = np.arange(len(data))[:, None]
    return EpochDataset(data, np.arange(32) / 128, ["A", "B", "C"], metadata)


@pytest.mark.parametrize(("protocol", "run_column", "n_folds"), [("loso", None, 3), ("within", None, 6), ("within", "run", 6)])
def test_neural_decode_splits_and_windows(dataset, monkeypatch, protocol, run_column, n_folds):
    seen = []

    class FoldProbe:
        def __init__(self, name, **settings):
            assert settings["sfreq"] == 128
            self.name = name

        def fit(self, X, y):
            assert X.shape[1:] == (3, 16)
            self.train = X[:, 0, 0].astype(int)
            np.testing.assert_array_equal(y, self.train % 2)

        def predict_proba(self, X):
            test = X[:, 0, 0].astype(int)
            assert set(self.train).isdisjoint(test)
            assert set(self.train % 4) == {0, 1}
            if protocol == "loso":
                assert set(self.train // 8).isdisjoint(test // 8)
            else:
                assert len(set(np.r_[self.train, test] // 8)) == 1
                if run_column:
                    assert set(self.train // 4).isdisjoint(test // 4)
            seen.append((self.name, tuple(self.train), tuple(test)))
            return np.tile([0.75, 0.25], (len(test), 1))

    monkeypatch.setattr(neural_decode, "BrainDecoder", FoldProbe)
    summary, table = neural_decode.evaluate_neural_decoders(
        dataset,
        label_column="label",
        protocol=protocol,
        folds=2,
        run_column=run_column,
        trial_filter={"role": "main"},
        window_ms=125,
        step_ms=62.5,
    )
    assert len(summary) == len(seen) == n_folds * 3 * 3
    assert len({item[1:] for item in seen}) == n_folds
    assert set(summary.decoder) == {"eegnet", "shallownet", "basenet"}
    np.testing.assert_allclose(summary.balanced_accuracy, 0.5)
    np.testing.assert_allclose(summary.log_loss, -np.log([0.75, 0.25]).mean())
    np.testing.assert_allclose(summary.brier, 0.625)
    np.testing.assert_allclose(summary.ece, 0.25)
    assert set(table.frame.sample_index) == set(dataset.metadata.query('role == "main"').index)
    assert len(table.frame) == 12 * 3 * 3
    assert table.frame.groupby(["decoder", "time", "sample_index"]).size().eq(1).all()
    assert table.validate(profile="canonical").is_valid


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"models": ["eegnet", "eegnet"]}, "distinct"),
        ({"run_column": "run"}, "within"),
        ({"step_ms": 50}, "window_ms"),
        ({"window_ms": 20}, "four samples"),
        ({"tmin": 1}, "four samples"),
        ({"protocol": "within", "folds": 5}, "per class"),
        ({"trial_filter": {"label": "left"}}, "two classes"),
    ],
)
def test_neural_decode_rejects_unsupported_comparisons(dataset, kwargs, message):
    with pytest.raises(ValueError, match=message):
        neural_decode.evaluate_neural_decoders(dataset, label_column="label", **kwargs)


def test_interval_includes_endpoints_despite_time_axis_roundoff():
    times = np.arange(-0.5, 0.8, 0.005)
    [(start, stop, center)] = neural_decode._windows(times, 0.0, 0.35, None, None)
    assert stop - start == 71
    assert center == pytest.approx(0.175)


def test_neural_decode_missing_groups_or_unseen_class(dataset):
    dataset.metadata.loc[0, "label"] = "new"
    with pytest.raises(ValueError, match="all classes"):
        neural_decode.evaluate_neural_decoders(dataset, label_column="label")
    dataset.metadata.loc[0, "participant"] = None
    with pytest.raises(ValueError, match="participant"):
        neural_decode.evaluate_neural_decoders(dataset, label_column="label")


def test_neural_decode_cli_mne(dataset, tmp_path):
    pytest.importorskip("braindecode")
    import mne

    # Two seconds gives the extended comparison enough support for FBCNet.
    epochs = mne.EpochsArray(np.tile(dataset.data, (1, 1, 8)) * 1e-13, mne.create_info(dataset.channel_names, 128, "mag"), metadata=dataset.metadata, verbose=False)
    epochs.save(tmp_path / "test-epo.fif", verbose=False)
    config = tmp_path / "data.json"
    config.write_text(
        json.dumps(
            {
                "dataset": {"type": "mne_epochs", "epochs": "test-epo.fif"},
                "decoding": {"label_column": "label", "group_column": "participant", "trial_filter": {"role": "main"}},
            }
        )
    )
    out = tmp_path / "results"
    assert neural_decode.main([str(config), "--output-dir", str(out), "--epochs", "1", "--models", *neural_decode.MODEL_CHOICES]) == 0
    summary = pd.read_csv(out / "summary.csv")
    observations = pd.read_csv(out / "observations.csv")
    assert set(summary.decoder) == set(neural_decode.MODEL_CHOICES)
    assert (summary.n_train == 8).all() and (summary.n_test == 4).all()
    assert len(summary) == 3 * len(neural_decode.MODEL_CHOICES)
    assert len(observations) == 12 * len(neural_decode.MODEL_CHOICES)
    assert summary.n_times.eq(256).all() and summary.n_chans.eq(3).all()
    overrides = {row.decoder: json.loads(row.model_kwargs) for row in summary.itertuples()}
    assert overrides["basenet-se"]["attention_mode"] == "se"
    assert overrides["basenet"]["attention_mode"] is None
    assert overrides["atcnet"]["n_windows"] == 5
    assert overrides["fbcnet"]["n_bands"] == [[lo, lo + 4] for lo in range(4, 40, 4)]
    assert observations.groupby("decoder").sample_index.apply(tuple).nunique() == 1
    assert np.isfinite(summary[["log_loss", "brier", "ece", "balanced_accuracy"]]).all().all()
    assert set(observations.emission_mode) == {"uncalibrated"}
    assert validate_probability_observations(observations, profile="canonical").is_valid


def test_incompatible_model_fails_before_first_fit(dataset, monkeypatch):
    def unexpected_fit(*args, **kwargs):
        pytest.fail("An earlier model was trained before validating all requested windows.")

    monkeypatch.setattr(neural_decode.BrainDecoder, "fit", unexpected_fit)
    with pytest.raises(ValueError, match="atcnet.*11"):
        neural_decode.evaluate_neural_decoders(dataset, label_column="label", models=["eegnet", "atcnet"], window_ms=62.5)


def test_eegnet_and_logistic_share_refit_assignments(dataset, tmp_path, monkeypatch):
    pytest.importorskip("braindecode")
    path = tmp_path / "config.json"
    options = {"protocol": "loso", "models": ["logistic", "eegnet"], "epochs": 1}
    path.write_text(json.dumps({"decoding": {"label_column": "label"}, "neural": options}))
    monkeypatch.setattr(evidence_refits, "load_epoch_dataset_from_config", lambda *_, **__: dataset)
    observed, nulls, _ = evidence_refits.neural_refits(path, n_permutations=1)
    shuffled = next(nulls)
    for table in (observed, shuffled):
        assert table.validate(profile="canonical").is_valid
        assert set(table.frame.backend) == {"sklearn", "braindecode"}
        assert table.frame.groupby("sample_index").true_label.nunique().eq(1).all()
    assert not observed.frame.true_label.equals(shuffled.frame.true_label)
