"""Guard the neural benchmark against changing the established BUSH-MEG split.

Only trial registry structure is synthetic here. The expected evaluation digest
set is the recorded paper receipt, so this test establishes metadata compatibility
without pretending to execute participant decoding or verify private raw bytes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from neureptrace.bushmeg_protocol_splits import build_protocol_splits


REFERENCE_PATH = Path(__file__).resolve().parents[1] / "configs" / "bush_meg" / "neural_reference.json"


def _reference():
    return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))


def _registry(participant):
    """Use the original row structure with artificial, balanced code order.

    Adjacent epochs deliberately overlap inside each sample clock. Holding out
    entire clocks is required to avoid shared samples across training and test.
    Neither these labels nor the sample numbers are real participant data.
    """
    groups = np.repeat(np.arange(5), 144)
    labels = np.tile(np.arange(1, 17), 45)
    ids = np.asarray([f"{participant}:main:{row}" for row in range(720)])
    starts = np.tile(np.arange(144) * 200, 5)
    intervals = np.column_stack((starts, starts + 499))
    return ids, labels, groups, intervals


def _split(participant, *, budgets=(1, 2, 4, 8, 16), seeds=(0, 1, 2, 3, 4), order=None):
    ids, labels, groups, intervals = _registry(participant)
    if order is not None:
        ids, labels, groups, intervals = (value[order] for value in (ids, labels, groups, intervals))
    manifest = build_protocol_splits(
        participant,
        ids,
        labels,
        groups=groups,
        sample_intervals=intervals,
        sample_clock_ids=groups,
        budgets=budgets,
        seeds=seeds,
        evaluation_seed=20261210,
    )
    return manifest, ids, labels, groups


def test_published_cohort_evaluation_digest_and_segments_are_reproduced():
    reference = _reference()
    expected = reference["split"]
    observed_digests = []
    assert len(reference["cohort"]["participant_ids"]) == reference["cohort"]["participants"] == 23
    for participant in reference["cohort"]["participant_ids"]:
        manifest, _, labels, groups = _split(participant, budgets=(8,), seeds=(0,))
        stored = expected["participants"][str(participant)]
        assert manifest["held_out_group"] == stored["held_out_group"]
        assert manifest["evaluation_sha256"] == stored["evaluation_sha256"]
        evaluation = np.asarray(manifest["evaluation_indices"])
        np.testing.assert_array_equal(evaluation, np.flatnonzero(groups == stored["held_out_group"]))
        assert len(evaluation) == expected["evaluation_trials_per_participant"] == 144
        assert len(manifest["non_test_indices"]) == expected["non_test_trials_per_participant"] == 576
        np.testing.assert_array_equal(np.unique(labels[evaluation], return_counts=True)[1], np.full(16, 9))
        assert manifest["sample_overlap_check"]["distinct_clocks"] == 5
        assert manifest["sample_overlap_check"]["intervals_checked"] == 720
        observed_digests.append(manifest["evaluation_sha256"])
    cohort_digest = hashlib.sha256("\n".join(sorted(observed_digests)).encode("ascii")).hexdigest()
    assert cohort_digest == expected["evaluation_sha256_set"]
    # This literal comes from the paper receipt, independently of our config.
    assert cohort_digest == "9b60f44f0359fc82f710975997cf295c41f076a28ff4f2ca8e9ffbf8f288d54c"


def test_nested_trial_access_is_shared_across_budget_subsets_and_seeds():
    reference = _reference()
    for participant in (1, 2):
        full, _, labels, _ = _split(participant)
        evaluation = set(full["evaluation_indices"])
        pool = set(full["non_test_indices"])
        assert evaluation.isdisjoint(pool)
        assert evaluation | pool == set(range(720))
        for seed in reference["split"]["calibration_seeds"]:
            previous_calibration = set()
            previous_unlabeled = set()
            for cell in (cell for cell in full["cells"] if cell["seed"] == seed):
                calibration = set(cell["calibration_indices"])
                unlabeled = set(cell["unlabeled_indices"])
                assert cell["status"] == "ok"
                assert previous_calibration < calibration <= pool
                assert previous_unlabeled < unlabeled <= pool
                assert len(calibration) == len(unlabeled) == 16 * cell["k"]
                np.testing.assert_array_equal(
                    np.unique(labels[sorted(calibration)], return_counts=True)[1],
                    np.full(16, cell["k"]),
                )
                separate, _, _, _ = _split(participant, budgets=(cell["k"],), seeds=(seed,))
                assert separate["evaluation_indices"] == full["evaluation_indices"]
                assert separate["evaluation_sha256"] == full["evaluation_sha256"]
                assert separate["cells"] == [cell]
                previous_calibration, previous_unlabeled = calibration, unlabeled


def test_trial_identity_survives_loader_reordering():
    participant = 1
    order = np.random.default_rng(20261214).permutation(720)
    original, original_ids, _, _ = _split(participant)
    reordered, reordered_ids, _, _ = _split(participant, order=order)
    assert original["evaluation_sha256"] == reordered["evaluation_sha256"]
    assert original["held_out_group"] == reordered["held_out_group"]
    for left, right in zip(original["cells"], reordered["cells"], strict=True):
        for role in ("calibration_indices", "unlabeled_indices"):
            assert set(original_ids[left[role]]) == set(reordered_ids[right[role]])


def test_numeric_participant_keys_are_part_of_the_frozen_contract():
    """A string participant silently changes hash streams in generic split code."""
    numeric, _, _, _ = _split(1, budgets=(8,), seeds=(0,))
    text_key, _, _, _ = _split("1", budgets=(8,), seeds=(0,))
    assert numeric["evaluation_sha256"] == _reference()["split"]["participants"]["1"]["evaluation_sha256"]
    assert text_key["evaluation_sha256"] != numeric["evaluation_sha256"]
