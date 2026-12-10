from dataclasses import replace

import numpy as np
import pytest

from neureptrace.bushmeg_paired_protocols import freeze_target_split
from neureptrace.bushmeg_protocol_controls import predict_controls
from neureptrace.bushmeg_protocol_features import SubjectFeatures


def _people():
    rng = np.random.default_rng(42)
    labels = np.tile([11, 12, 13], 12)
    groups = np.repeat([1, 2, 3], 12)
    people = []
    for pid in (1, 2, 3):
        people.append(
            SubjectFeatures(
                participant=str(pid),
                task="main",
                dct=rng.normal(size=(36, 4, 5)),
                baseline=rng.normal(size=(36, 5)),
                dc_scale=np.ones(4),
                labels=labels,
                trial_ids=np.arange(36),
                groups=groups,
                sampleinfo=np.column_stack([np.tile(np.arange(12) * 10, 3), np.tile(np.arange(12) * 10 + 9, 3)]),
                channels=np.arange(5),
                times=np.arange(4),
                sha256=str(pid),
            )
        )
    return people


def _probs(target, sources, manifest):
    _, rows, _ = predict_controls(target, sources, manifest)
    return {entry["arm"]: entry["probabilities"] for entry in rows}


def test_target_access_boundaries_under_fixed_split():
    target, *sources = _people()
    manifest = freeze_target_split(target, [2], [0])
    eva, pool = manifest["evaluation_indices"], manifest["non_test_indices"]
    unlabeled = manifest["cells"][0]["unlabeled_indices"]
    assert len(unlabeled) == 6 and len(pool) == 24
    expected = _probs(target, sources, manifest)
    # Neither evaluation labels nor baseline statistics of evaluation trials may affect predictions.
    labels, baseline = target.labels.copy(), target.baseline.copy()
    labels[eva] = np.roll(labels[eva], 1)
    baseline[eva] += 100
    changed = _probs(replace(target, labels=labels, baseline=baseline), sources, manifest)
    for arm in expected:
        np.testing.assert_array_equal(expected[arm], changed[arm])

    # Mutating non-test labels may affect P4 alone.
    labels[pool] = np.roll(labels[pool], 1)
    changed = _probs(replace(target, labels=labels), sources, manifest)
    for arm in ["P1", "P2_full", "P2_matched"]:
        np.testing.assert_array_equal(expected[arm], changed[arm])
    assert not np.allclose(expected["P4"], changed["P4"])

    # Mutating baseline rows outside the matched draw cannot affect P1 or matched P2.
    baseline = target.baseline.copy()
    baseline[np.setdiff1d(pool, unlabeled)] += 8
    changed = _probs(replace(target, baseline=baseline), sources, manifest)
    for arm in ["P1", "P2_matched"]:
        np.testing.assert_array_equal(expected[arm], changed[arm])
    assert not np.allclose(expected["P2_full"], changed["P2_full"])
    changed = _probs(target, [replace(s, dct=-s.dct) for s in sources], manifest)
    np.testing.assert_array_equal(expected["P4"], changed["P4"])


def test_evaluation_trial_independence_and_manifest_checks():
    target, *sources = _people()
    manifest = freeze_target_split(target, [2], [0])
    expected = _probs(target, sources, manifest)
    dct = target.dct.copy()
    dct[manifest["evaluation_indices"][1:]] += 20
    changed = _probs(replace(target, dct=dct), sources, manifest)
    for arm in expected:
        np.testing.assert_array_equal(expected[arm][0], changed[arm][0])
    with pytest.raises(ValueError, match="exclude the target"):
        predict_controls(target, [target, *sources], manifest)
    manifest["cells"][0]["unlabeled_indices"][0] = manifest["evaluation_indices"][0]
    with pytest.raises(ValueError, match="non-test rows"):
        predict_controls(target, sources, manifest)
