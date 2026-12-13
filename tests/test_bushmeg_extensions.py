import io
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from neureptrace.bushmeg_source_cohorts import fit_sources, predict_transfer, rotated_manifests, target_predictions
from neureptrace.bushmeg_things_replication import ArrayReader
from neureptrace.decoding.target_subspace import fit_target_subspace_readouts


def test_optimized_paired_contrast_preserves_the_reference_predictions():
    rng = np.random.default_rng(42)
    labels = np.tile([11, 12, 21, 22], 8)
    centers = rng.normal(size=(4, 79))
    data = {s: rng.normal(size=(32, 79)) + centers[np.tile(np.arange(4), 8)] for s in range(3)}
    xs = {p: data[p] for p in (0, 1)}
    ys = dict.fromkeys(xs, labels)
    fit = fit_sources(xs, ys)
    target, geometry = target_predictions(data[2][:16], labels[:16], data[2][16:], fit[0].classes)
    source = predict_transfer(fit, geometry)
    ref = fit_target_subspace_readouts(
        np.vstack(list(fit[0].aligned_by_subject.values())), np.tile(labels, 2), fit[0].template, data[2][:16], labels[:16], data[2][16:], classes=fit[0].classes
    )
    for key, observed in (("target_full", target), ("source_aligned", source)):
        np.testing.assert_array_equal(observed, ref.classes[ref.probabilities[key].argmax(1)])
    _, same_geometry = target_predictions(data[2][:16], labels[:16], data[2][16:17], fit[0].classes)
    np.testing.assert_array_equal(predict_transfer(fit, same_geometry), source[:1])


def test_restricted_numpy_reader_accepts_arrays_and_rejects_other_constructors():
    a = np.arange(60, dtype=np.float16).reshape(3, 4, 5)
    np.testing.assert_array_equal(ArrayReader(io.BytesIO(pickle.dumps(a, protocol=5))).load(), a)
    with pytest.raises(ValueError, match="Unexpected serialized constructor"):
        ArrayReader(io.BytesIO(pickle.dumps(complex(3, 2), protocol=5))).load()


def test_rotate_holdouts_with_unequal_segment_sizes():
    groups = np.repeat([3, 5, 6], [18, 30, 42])
    target = SimpleNamespace(participant="1", labels=np.tile(np.arange(3), 30), groups=groups, sampleinfo=None, trial_ids=np.arange(len(groups)))
    manifests = rotated_manifests(target)
    assert manifests[0]["held_out_group"] == 5
    assert {m["held_out_group"] for m in manifests} == {3, 5, 6}
    for m in manifests:
        np.testing.assert_array_equal(m["evaluation_indices"], np.flatnonzero(groups == m["held_out_group"]))
