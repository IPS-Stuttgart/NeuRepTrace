"""Run with pytest from the experiments folder or repository root."""

import numpy as np
import pytest

import bushmeg_neural_23 as pilot
from bushmeg_neural_report import PLAN


def test_grid_and_restart(tmp_path):
    seen = []
    for stage, (arm, _, _) in pilot.STAGES.items():
        for index, pid in enumerate(pilot.PARTICIPANTS):
            for model, seed in pilot.tasks(stage, index, tmp_path):
                seen.append((arm, model, seed, pid))
    expected = {(arm, model, seed, pid) for arm in ("P1", "P4") for model in pilot.MODELS for seed in PLAN[model] for pid in pilot.PARTICIPANTS}
    assert len(seen) == len(expected) == 414
    assert set(seen) == expected
    pilot.save_result(tmp_path, "P1", "atcnet", 13, 1, {"hits": 12, "log_loss": 3.1})
    assert not pilot.tasks("transfer-atcnet-13", 0, tmp_path)
    assert pilot.tasks("transfer-atcnet-13", 1, tmp_path) == [("atcnet", 13)]


def test_transfer_excludes_all_target_trials():
    data = np.random.default_rng(13).permuted(np.tile(np.arange(720), (23, 1)), axis=1)
    for i in range(23):
        source, test = pilot.fold_indices("P1", i, data[:, 144:], data[:, :144])
        target, held_out = pilot.fold_indices("P4", i, data[:, 144:], data[:, :144])
        np.testing.assert_array_equal(test, held_out)
        assert len(np.unique(source)) == 15840 and not np.any(source // 720 == i)
        np.testing.assert_array_equal(np.sort(np.r_[test, target]), 720 * i + np.arange(720))


@pytest.mark.parametrize("name", pilot.MODELS)
def test_chunked_training_agrees_with_pilot(name):
    pytest.importorskip("braindecode")
    rng = np.random.default_rng(23)
    raw = rng.normal(size=(150, 4, 60)).astype("float32") * 1e-13
    raw[132:] *= 3
    labels = np.tile([1, 4, 13], 44)
    train, test = pilot.scaled_fold(raw, np.arange(132), np.arange(132, 150))
    ref = pilot.BrainDecoder(name, sfreq=600, epochs=1, seed=13, batch_size=64).fit(raw[:132], labels)
    np.testing.assert_allclose(train, ref.scaler_.transform(raw[:132]), atol=1e-6)
    np.testing.assert_allclose(test, ref.scaler_.transform(raw[132:]), atol=1e-6)
    classes, p = pilot.predict(name, 13, train, labels, test, 600, device="cpu", epochs=1)
    np.testing.assert_array_equal(classes, ref.classes_)
    np.testing.assert_allclose(p, ref.predict_proba(raw[132:]), atol=1e-5)
