"""Control splits, block randomization, mirroring and checkpoint equivalence."""

import numpy as np
import pytest

import bushmeg_atcnet_controls as control
import bushmeg_neural_23 as previous


def test_temporal_control_mirrors_exact_input_support():
    t = np.arange(-300, 901) / 600
    post = previous.response_indices(t)
    pre = control.mirror_indices(t, post)
    assert len(pre) == len(post) == 176
    np.testing.assert_allclose(t[pre], -t[post][::-1], atol=1e-14)
    assert (t[pre] < 0).all() and (t[post] > 0).all()


def test_shuffle_preserves_each_acquisition_block_independently():
    labels = np.tile(np.arange(16), (23, 45))
    shuffled = control.permute_blocks(labels)
    np.testing.assert_array_equal(np.sort(shuffled.reshape(-1, 16), axis=1), labels.reshape(-1, 16))
    np.testing.assert_array_equal(control.permute_blocks(labels), shuffled)
    assert not np.array_equal(shuffled[0], shuffled[1])
    assert not np.array_equal(shuffled[0, :16], shuffled[0, 16:32])
    bad = labels.copy()
    bad[0, 0] = 1
    with pytest.raises(AssertionError):
        control.permute_blocks(bad)


def test_all_inner_splits_have_no_target_evaluation_access():
    groups = np.tile(np.repeat(np.arange(5), 144), (23, 1))
    rng = np.random.default_rng(13)
    tests, pools = [], []
    for i in range(23):
        chosen = i % 5
        tests.append(np.flatnonzero(groups[i] == chosen))
        pools.append(rng.permutation(np.flatnonzero(groups[i] != chosen)))
    tests, pools = np.array(tests), np.array(pools)
    for i in range(23):
        full, fit, val, test = control.inner_rows("P1", i, pools, tests, groups)
        assert len(full) == 15840 and len(fit) == 14400 and len(val) == 1440 and len(test) == 144
        assert np.all(full // 720 != i) and len(np.unique(val // 720)) == 2
        full, fit, val, test = control.inner_rows("P4", i, pools, tests, groups)
        assert (len(full), len(fit), len(val), len(test)) == (576, 432, 144, 144)
        assert not np.intersect1d(groups.reshape(-1)[fit], groups.reshape(-1)[val]).size


def test_budget_checkpoints_preserve_first_fit_and_continue_training():
    pytest.importorskip("braindecode")
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(13)
    data = rng.normal(size=(38, 4, 60)).astype("float32")
    train, test = data[:32], data[32:]
    labels = np.tile([2, 4, 7, 9], 8)
    classes, reference = previous.predict("atcnet", 13, train, labels, test, 600, device="cpu", epochs=1)
    captured = []
    results = control.train_atc(train, labels, test, 600, checkpoints=(1, 2, 4), callback=lambda n, c, p, loss: captured.append(n), device="cpu")
    assert captured == [1, 2, 4]
    np.testing.assert_array_equal(classes, results[1][0])
    np.testing.assert_allclose(reference, results[1][1], atol=1e-6)
    assert not np.array_equal(results[1][1], results[4][1])
    assert all(np.isfinite(result[2]) for result in results.values())
