"""Trial isolation, temporal coordinates and optional training augmentation."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from neureptrace.io.dataset import EpochDataset
from neureptrace.signal_pipeline import augmentation_kwargs, build_augmentations, preprocess_epochs


@pytest.fixture
def dataset():
    channels = ["Fp1", "Fp2", "Fz", "C3", "C4", "Cz", "Pz", "O1", "O2", "T7", "T8", "P3", "P4", "F3", "F4"]
    times = np.arange(-250, 251) / 250
    return EpochDataset(
        data=np.random.default_rng(29).normal(scale=1e-6, size=(4, len(channels), len(times))),
        channel_names=channels,
        times=times,
        metadata=pd.DataFrame({"subject": ["a", "a", "b", "b"]}),
        sensor_geometry=object(),
        provenance={"channel_types": ["eeg"] * len(channels)},
    )


def test_disabled_pipeline_is_no_op(dataset):
    for config in (None, {}):
        assert preprocess_epochs(dataset, config) is dataset
        assert augmentation_kwargs(config, sfreq=100, n_times=20, seed=1) == {}


def test_offline_pipeline_preserves_rows_and_time_origin_without_pooling_trials(dataset):
    config = {"notch_freqs": [50, 100], "l_freq": 2, "h_freq": 40, "resample": 128, "baseline": [-0.2, 0]}
    original = dataset.data.copy()
    processed = preprocess_epochs(dataset, config)
    assert processed.sensor_geometry is dataset.sensor_geometry
    assert processed.channel_names == dataset.channel_names
    pd.testing.assert_frame_equal(processed.metadata, dataset.metadata)
    np.testing.assert_array_equal(processed.times, np.arange(-128, 129) / 128)
    assert processed.infer_sampling_frequency() == pytest.approx(128)
    np.testing.assert_allclose(processed.data[:, :, 103:129].mean(axis=-1), 0, atol=1e-18)
    np.testing.assert_array_equal(dataset.data, original)
    assert "preprocessing" not in dataset.provenance
    assert processed.provenance["preprocessing"] == config
    dataset.data[1:] *= 1e8
    another = preprocess_epochs(dataset, config)
    np.testing.assert_allclose(another.data[0], processed.data[0], atol=1e-18)


def test_filter_suppresses_line_noise(dataset):
    wave = np.sin(2 * np.pi * 50 * dataset.times)
    dataset.data[:] = wave
    filtered = preprocess_epochs(dataset, {"notch_freqs": [50]})
    assert filtered.data[..., 100:-100].std() < 0.15 * wave.std()


def test_resample_does_not_extrapolate(dataset):
    processed = preprocess_epochs(dataset, {"resample": 500})
    assert len(processed.times) == 1001
    assert processed.times[-1] == pytest.approx(dataset.times[-1])


def test_repair_only_marked_channels_and_reference(dataset):
    dataset.data[1, 0] = 0
    dataset.data[2, 1] *= 100
    config = {"modality": "eeg", "montage": "colin27_1020", "flat_uv": 0.1, "reject_uv": 100, "bad_channels": ["Fz"]}
    repaired = preprocess_epochs(dataset, config)
    assert repaired.provenance["interpolated_channels"] == {"0": ["Fz"], "1": ["Fp1", "Fz"], "2": ["Fp2", "Fz"], "3": ["Fz"]}
    assert repaired.data[1, 0].std() > 0
    assert repaired.data[2, 1].std() < 1e-5
    np.testing.assert_array_equal(repaired.data[:, 3:], dataset.data[:, 3:])
    referenced = preprocess_epochs(dataset, {**config, "reference": "average"})
    np.testing.assert_allclose(referenced.data.mean(axis=1), 0, atol=1e-18)
    named = preprocess_epochs(dataset, {"modality": "eeg", "reference": ["Cz"]})
    np.testing.assert_allclose(named.data, dataset.data - dataset.data[:, [5]], atol=1e-18)


def test_eeg_only_preprocessing_checks_all_source_types(dataset):
    combined = EpochDataset.concatenate([dataset, replace(dataset, provenance={"channel_types": ["mag"] * len(dataset.channel_names)})])
    with pytest.raises(ValueError, match="EEG-only"):
        preprocess_epochs(combined, {"modality": "eeg", "reference": "average"})


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (False, "mapping"),
        ({"scale": "global"}, "Unsupported preprocessing"),
        ({"modality": "meg", "reference": "average"}, "modality"),
        ({"bad_channels": ["Fz"]}, "modality"),
        ({"modality": "eeg", "bad_channels": ["Fz"]}, "montage"),
        ({"modality": "eeg", "reference": ["missing"]}, "reference"),
        ({"modality": "eeg", "montage": "colin27_1020", "flat_uv": 100}, "good EEG channels"),
        ({"notch_freqs": [125]}, "Nyquist"),
        ({"l_freq": 10, "h_freq": 9}, "l_freq"),
        ({"baseline": [-2, 0]}, "baseline"),
        ({"resample": 0.25}, "two samples"),
        ({"resample": True}, "resample"),
        ({"moving_standardize": {"factor_new": 0.1}}, "eps"),
    ],
)
def test_reject_unsafe_or_ambiguous_settings(dataset, settings, message):
    with pytest.raises(ValueError, match=message):
        preprocess_epochs(dataset, settings)


def test_braindecode_standardization_restarts_each_trial(dataset):
    pytest.importorskip("braindecode")
    from braindecode.preprocessing import exponential_moving_standardize

    options = {"factor_new": 0.01, "eps": 1.0e-9}
    processed = preprocess_epochs(dataset, {"moving_standardize": options})
    for actual, original in zip(processed.data, dataset.data, strict=True):
        np.testing.assert_allclose(actual, exponential_moving_standardize(original, **options))


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"other": {}}, "Unsupported augmentation"),
        ({"gaussian_noise": {"std": 0.1, "probability": 1.5}}, "probability"),
        ({"gaussian_noise": {"std": np.nan, "probability": 1}}, "std"),
        ({"channel_dropout": {"probability": 1, "p_drop": True}}, "p_drop"),
        ({"smooth_time_mask": {"probability": 1, "mask_len_samples": 20}}, "window length"),
        ({"amplitude_scale": {"probability": 1, "interval": [1, -1]}}, "interval"),
        ({"frequency_shift": {"probability": 1, "max_delta_freq": 50}}, "Nyquist"),
    ],
)
def test_validate_augmentations_without_optional_backend(config, message):
    with pytest.raises(ValueError, match=message):
        build_augmentations(config, sfreq=100, n_times=20, seed=1)


def test_augmented_training_is_seeded_and_preserves_inputs_and_labels():
    torch = pytest.importorskip("torch")
    pytest.importorskip("braindecode")
    from braindecode.augmentation import AugmentedDataLoader
    from torch.utils.data import TensorDataset

    config = {
        "channel_dropout": {"probability": 0.5, "p_drop": 0.1},
        "frequency_shift": {"probability": 0.5, "max_delta_freq": 1.5},
        "amplitude_scale": {"probability": 0.5, "interval": [0.8, 1.2]},
        "smooth_time_mask": {"probability": 0.5, "mask_len_samples": 10},
        "gaussian_noise": {"probability": 1, "std": 0.2},
    }
    inputs = torch.ones(8, 3, 128)
    labels = torch.arange(8)
    dataset = TensorDataset(inputs, labels)

    def augment(options, seed):
        kwargs = augmentation_kwargs(options, sfreq=128, n_times=128, seed=seed)
        assert set(kwargs) == {"iterator_train", "iterator_train__transforms"}
        assert kwargs["iterator_train"] is AugmentedDataLoader
        transforms = kwargs["iterator_train__transforms"]
        assert len(transforms) == len(options)
        batch, targets = next(iter(AugmentedDataLoader(dataset, transforms=transforms, batch_size=8)))
        torch.testing.assert_close(targets, labels)
        return batch

    first = augment(config, 2)
    torch.testing.assert_close(first, augment(dict(reversed(config.items())), 2))
    assert not torch.equal(first, augment(config, 4))
    assert not torch.equal(first, inputs)
    torch.testing.assert_close(inputs, torch.ones_like(inputs))


def test_augmentation_does_not_reach_inference(monkeypatch):
    pytest.importorskip("braindecode")
    from braindecode.augmentation import GaussianNoise

    from neureptrace.decoding import BrainDecoder

    calls = []
    forward = GaussianNoise.forward

    def track(self, x, y=None):
        calls.append(len(x))
        return forward(self, x, y)

    monkeypatch.setattr(GaussianNoise, "forward", track)
    cfg = {"gaussian_noise": {"probability": 1, "std": 0.2}}
    epochs = np.random.default_rng(3).normal(size=(8, 3, 32))
    decoder = BrainDecoder("eegnet", sfreq=128, augmentation=cfg, epochs=1, batch_size=3)
    decoder.fit(epochs, [0, 1] * 4)
    assert sum(calls) == 8
    calls.clear()
    decoder.predict_proba(epochs[:2])
    decoder.transform(epochs[:2])
    assert not calls


def test_neural_yaml_trial_pipeline_and_clean_control(dataset, tmp_path):
    pytest.importorskip("braindecode")
    import json

    import yaml

    from neureptrace.neural_decode import main

    dataset.metadata["label"] = ["a", "b"] * 2
    dataset.to_mne_epochs(channel_type="eeg").save(tmp_path / "test-epo.fif", verbose=False)
    preprocessing = {"modality": "eeg", "reference": "average", "resample": 128, "baseline": [-0.2, 0]}
    augmentation = {"gaussian_noise": {"probability": 1, "std": 0.1}}
    config = {
        "dataset": {"type": "mne_epochs", "epochs": "test-epo.fif"},
        "decoding": {"label_column": "label", "group_column": "subject"},
        "neural": {"models": ["eegnet"], "preprocessing": preprocessing, "augmentation": augmentation},
    }
    path = tmp_path / "test.yml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    results = []
    for index, args in enumerate(([], ["--set", "neural.augmentation={}"])):
        output = tmp_path / f"out{index}"
        assert main([str(path), "--output-dir", str(output), "--epochs", "1", "--tmin", "0", "--tmax", "0.25", *args]) == 0
        summary = pd.read_csv(output / "summary.csv")
        rows = pd.read_csv(output / "observations.csv")
        assert set(rows.sample_index) == set(range(4))
        assert len(rows) == 4 and len(summary) == 2
        assert summary.sfreq.eq(128).all() and summary.n_times.eq(33).all()
        assert json.loads(summary.preprocessing.iloc[0]) == preprocessing
        assert json.loads(summary.augmentation.iloc[0]) == ({} if index else augmentation)
        results.append(summary)
    augmented, clean = results
    assert augmented.preprocessing_hash.equals(clean.preprocessing_hash)
    assert augmented.evaluation_hash.equals(clean.evaluation_hash)
    assert (augmented.model_hash != clean.model_hash).all()
