import json

import numpy as np
import pytest

from neureptrace.bushmeg_protocol_splits import build_protocol_splits, write_protocol_manifest


def test_fixed_evaluation_and_nested_budget_draws(tmp_path):
    labels = np.repeat(np.arange(16), 39)
    ids = [f"trial-{i}" for i in range(len(labels))]
    split = build_protocol_splits("1", ids, labels)
    e = set(split["evaluation_indices"])
    pool = set(split["non_test_indices"])
    assert len(e) == 13 * 16
    assert e.isdisjoint(pool)
    assert len(e | pool) == len(labels)
    assert len(split["cells"]) == 25
    for seed in range(5):
        last_labeled, last_unlabeled = set(), set()
        for cell in [c for c in split["cells"] if c["seed"] == seed]:
            labeled, unlabeled = set(cell["calibration_indices"]), set(cell["unlabeled_indices"])
            assert cell["status"] == "ok"
            assert last_labeled < labeled <= pool
            assert last_unlabeled < unlabeled <= pool
            assert len(labeled) == len(unlabeled) == 16 * cell["k"]
            np.testing.assert_array_equal(np.bincount(labels[list(labeled)]), np.full(16, cell["k"]))
            last_labeled, last_unlabeled = labeled, unlabeled
    other = build_protocol_splits("1", ids, labels, budgets=[2], seeds=[19])
    assert other["evaluation_sha256"] == split["evaluation_sha256"]
    assert other["evaluation_indices"] == split["evaluation_indices"]
    assert build_protocol_splits("1", ids, labels) == split
    path = tmp_path / "splits" / "split.json"
    write_protocol_manifest(path, split)
    assert json.loads(path.read_text(encoding="utf-8")) == split
    with pytest.raises(ValueError, match="digest"):
        write_protocol_manifest(path, {**split, "participant": "2"})


def test_whole_group_holdout_and_label_blind_draws():
    groups = np.repeat(np.arange(3), 15)
    labels = np.tile([0, 1, 2], 15)
    ids = np.arange(len(labels))
    split = build_protocol_splits("1", ids, labels, groups=groups, budgets=[1, 2], seeds=[4])
    evaluation = split["evaluation_indices"]
    pool = split["non_test_indices"]
    assert set(evaluation) == set(np.flatnonzero(groups == split["held_out_group"]))
    # Change class identities on non-test rows only, preserving split eligibility.
    changed = labels.copy()
    changed[pool] = (labels[pool] + 1) % 3
    new = build_protocol_splits("1", ids, changed, groups=groups, budgets=[1, 2], seeds=[4])
    assert evaluation == new["evaluation_indices"]
    assert [c["unlabeled_indices"] for c in split["cells"]] == [c["unlabeled_indices"] for c in new["cells"]]
    assert split["registry_sha256"] != new["registry_sha256"]
    # Stable trial identity survives registry reordering; stored indices refer to its own registry.
    reordered = build_protocol_splits("1", ids[::-1], labels[::-1], groups=groups[::-1], budgets=[1, 2], seeds=[4])
    assert split["evaluation_sha256"] == reordered["evaluation_sha256"]
    assert set(ids[split["cells"][0]["calibration_indices"]]) == set(ids[::-1][reordered["cells"][0]["calibration_indices"]])


def test_flags_an_infeasible_arm_without_silently_truncating_it():
    labels = ["a"] * 21 + ["b"] * 3
    split = build_protocol_splits("1", range(24), labels, budgets=[4, 16], seeds=[1])
    first, second = split["cells"]
    assert first["status"] == "infeasible"
    assert first["calibration_indices"] is None
    assert first["calibration_shortfall_classes"] == ["b"]
    assert len(first["unlabeled_indices"]) == 8
    assert second["unlabeled_indices"] is None
    assert second["unlabeled_shortfall_count"] > 0


def test_rejects_unusable_groups_and_invalid_trial_registries():
    with pytest.raises(ValueError, match="held-out group"):
        build_protocol_splits("1", range(8), [1] * 4 + [2] * 4, groups=["a"] * 4 + ["b"] * 4)
    with pytest.raises(ValueError, match="Duplicate"):
        build_protocol_splits("1", [1, 2, 1, 4], ["a", "b", "b", "a"])
    with pytest.raises(ValueError, match="non-missing"):
        build_protocol_splits("1", range(4), ["a", "b", np.nan, "a"])
    with pytest.raises(ValueError, match="integers"):
        build_protocol_splits("1", range(4), ["a", "b", "b", "a"], budgets=[1.5])


def test_raw_sample_overlap_is_checked_for_the_entire_non_test_pool():
    labels = [0, 1, 0, 1] * 2
    groups = ["a"] * 4 + ["b"] * 4
    # Within each run these intervals do not overlap, but the clock resets at the run boundary.
    intervals = [(0, 49), (50, 99), (100, 149), (150, 199)] * 2
    with pytest.raises(ValueError, match="intervals overlap"):
        build_protocol_splits("1", range(8), labels, groups=groups, sample_intervals=intervals)
    split = build_protocol_splits("1", range(8), labels, groups=groups, sample_intervals=intervals, sample_clock_ids=groups)
    assert split["sample_overlap_check"]["distinct_clocks"] == 2
    assert split["sample_overlap_check"]["intervals_checked"] == 8
    # Independent run/block IDs alone do not excuse overlap in one continuous recording.
    touching = [(0, 3), (4, 7), (8, 11), (12, 16), (16, 19), (20, 23), (24, 27), (28, 31)]
    with pytest.raises(ValueError, match="intervals overlap"):
        build_protocol_splits("1", range(8), labels, groups=groups, sample_intervals=touching)
