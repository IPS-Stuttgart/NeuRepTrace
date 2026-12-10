from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import savemat

from neureptrace import bushmeg_protocol_features as post
from neureptrace import bushmeg_task_control_features as prestim
from neureptrace.bushmeg_task_control_cue import possible_clock_overlap
from neureptrace.bushmeg_task_controls import independent_halves, randomization_blocks, shuffle_training, shuffled_feature_rows


def test_permutations_preserve_blocks_budgets_and_exclude_evaluation():
    labels = np.tile(np.arange(16), 6)
    groups = np.repeat([0, 1, 2], 32)
    blocks = randomization_blocks(SimpleNamespace(labels=labels, groups=groups))
    np.testing.assert_array_equal(blocks, np.repeat(np.arange(6), 16))
    rows = np.r_[0:16, 32:48]
    pool = np.arange(64)
    rng_rows = shuffled_feature_rows(blocks, rows, pool, 2, 1)
    assert set(rng_rows).issubset(pool)
    np.testing.assert_array_equal(blocks[rng_rows], blocks[rows])
    assert len(set(rng_rows)) == len(rows) and not np.array_equal(rows, rng_rows)
    np.testing.assert_array_equal(np.unique(labels[rows], return_counts=True)[1], np.full(16, 2))
    np.testing.assert_array_equal(rng_rows, shuffled_feature_rows(blocks, rows, pool, 2, 1))
    with pytest.raises(ValueError, match="non-test pool"):
        shuffled_feature_rows(blocks, np.r_[rows, 95], pool, 2, 1)
    with pytest.raises(ValueError, match="intact"):
        shuffled_feature_rows(blocks, [0], [0, 2], 2, 1)
    sparse = np.array([0, 3, 5, 15, 16, 22, 32])
    result = shuffle_training(labels, blocks, sparse, 2, 1)
    for k in np.unique(blocks[sparse]):
        mask = blocks[sparse] == k
        np.testing.assert_array_equal(np.sort(result[mask]), np.sort(labels[sparse][mask]))
    with pytest.raises(ValueError, match="sixteen-slot"):
        randomization_blocks(SimpleNamespace(labels=np.r_[labels[1], labels[1:]], groups=groups), audit=True)
    np.testing.assert_array_equal(randomization_blocks(SimpleNamespace(groups=groups)), blocks)


def test_oracle_halves_freeze_balanced_disjoint_whole_intervals():
    labels = np.tile(np.arange(4), 8)
    starts = np.arange(len(labels)) * 20
    intervals = np.stack((starts, starts + 10), axis=1)
    k, a, b = independent_halves(np.arange(8, 24), labels, intervals, seed=3)
    assert k == 2 and not np.intersect1d(a, b).size
    for rows in (a, b):
        np.testing.assert_array_equal(np.unique(labels[rows], return_counts=True)[1], np.repeat(k, 4))
        assert np.isin(rows, np.arange(8, 24)).all()
    assert not possible_clock_overlap(intervals[a], intervals[b]).any()
    assert independent_halves(np.arange(8, 24), labels, np.tile([0, 100], (32, 1)), seed=3) is None
    np.testing.assert_array_equal(possible_clock_overlap([[1, 4], [5, 7], [8, 9]], [[4, 7]]), [True, True, False])


def test_strictly_prestim_features_ignore_post_onset_perturbation(tmp_path):
    rng = np.random.default_rng(42)
    t = np.arange(-50, 51) / 100
    trials = rng.normal(size=(8, 3, len(t)))
    source = tmp_path / "source"
    source.mkdir()

    def write_and_extract(data, directory):
        raw_trials = np.empty(8, dtype=object)
        raw_times = np.empty(8, dtype=object)
        for i in range(8):
            raw_trials[i], raw_times[i] = data[i], t
        savemat(
            source / "Part1Data.mat", {"data": {"trial": raw_trials, "time": raw_times, "label": np.array(["MEG1", "MEG2", "MEG3"], dtype=object), "trialinfo": np.tile([1, 2], 4)}}
        )
        post.cache_subject(source, directory, 1)
        prestim.extract_pre(source, directory, 1)
        main = post.load_subject(directory, 1)
        return main, prestim.load_pre(main, directory)

    main1, pre1 = write_and_extract(trials, tmp_path / "cache1")
    trials[:, :, t >= 0] += 1000
    main2, pre2 = write_and_extract(trials, tmp_path / "cache2")
    assert not np.array_equal(main1.dct, main2.dct)
    np.testing.assert_array_equal(pre1.dct, pre2.dct)
    np.testing.assert_array_equal(pre1.baseline, pre2.baseline)
