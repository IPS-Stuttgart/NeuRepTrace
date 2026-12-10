import numpy as np
import pytest

from neureptrace.decoding.target_subspace import fit_target_subspace_readouts


def _data(k=5):
    rng = np.random.default_rng(42)
    classes = np.array(["c", "a", "d", "b"])
    m = len(classes)
    template = rng.normal(size=(m, m - 1))
    template -= template.mean(axis=0)
    source_y = np.repeat(classes, [11, 12, 14, 8])
    source_centers = np.repeat(template, [11, 12, 14, 8], axis=0)
    source_x = source_centers + rng.normal(size=source_centers.shape)
    target_centers = rng.normal(size=(m, 20))
    target_y = np.repeat(classes, k)
    target_x = np.repeat(target_centers, k, axis=0) + rng.normal(size=(k * m, 20))
    evaluation = rng.normal(size=(30, 20))
    return (source_x, source_y, template, target_x, target_y, evaluation), classes


@pytest.mark.parametrize("k", [1, 5])
def test_geometry_and_inductive_predictions(k):
    inputs, classes = _data(k)
    result = fit_target_subspace_readouts(*inputs, classes=classes)
    assert set(result.probabilities) == {"target_full", "target_subspace", "target_aligned", "source_aligned", "combined_aligned"}
    np.testing.assert_array_equal(result.classes, classes)
    for proba in result.probabilities.values():
        assert proba.shape == (len(inputs[-1]), len(classes))
        np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert all(result.diagnostics["converged"].values())
    assert result.diagnostics["span_residual_frobenius"] < 1e-12
    assert result.diagnostics["rotation_probability_error"] < 1e-7
    if k == 1:
        assert result.diagnostics["one_shot_probability_error"] < 1e-7
    else:
        assert result.diagnostics["one_shot_probability_error"] is None
    first = fit_target_subspace_readouts(*inputs[:-1], inputs[-1][:1], classes=classes)
    for name in result.probabilities:
        np.testing.assert_allclose(first.probabilities[name], result.probabilities[name][:1], atol=1e-12)


@pytest.mark.parametrize("scale", [False, True])
def test_weighted_loss_and_scaling_are_invariant_to_duplication(scale):
    inputs, classes = _data()
    result = fit_target_subspace_readouts(*inputs, classes=classes, scale_coordinates=scale)
    source, ys, template, target, yt, evaluation = inputs
    # Different replication factors would change the combined loss if equal domain
    # weights or the fixed total loss normalization were silently dropped.
    duplicated = fit_target_subspace_readouts(
        np.tile(source, (2, 1)),
        np.tile(ys, 2),
        template,
        np.tile(target, (3, 1)),
        np.tile(yt, 3),
        evaluation,
        classes=classes,
        scale_coordinates=scale,
    )
    for name in result.probabilities:
        np.testing.assert_allclose(duplicated.probabilities[name], result.probabilities[name], atol=1e-7, rtol=0)


def test_source_axes_do_not_change_unscaled_predictions_and_class_order_is_explicit():
    inputs, classes = _data()
    source, ys, template, target, yt, evaluation = inputs
    result = fit_target_subspace_readouts(*inputs, classes=classes)
    rot, _ = np.linalg.qr(np.random.default_rng(84).normal(size=(3, 3)))
    order = np.array([3, 0, 2, 1])
    transformed = fit_target_subspace_readouts(
        source @ rot,
        ys,
        template[order] @ rot,
        target,
        yt,
        evaluation,
        classes=classes[order],
    )
    for name in result.probabilities:
        np.testing.assert_allclose(transformed.probabilities[name], result.probabilities[name][:, order], atol=1e-7, rtol=0)
    # A different source classifier cannot affect either fully target-only fit.
    changed = fit_target_subspace_readouts(-source, ys, template, target, yt, evaluation, classes=classes)
    for name in ["target_full", "target_subspace"]:
        np.testing.assert_array_equal(changed.probabilities[name], result.probabilities[name])
    assert not np.allclose(changed.probabilities["source_aligned"], result.probabilities["source_aligned"])


def test_deficient_or_mislabeled_anchors_are_reported():
    inputs, classes = _data()
    source, ys, template, target, yt, evaluation = inputs
    with pytest.raises(ValueError, match="full class-contrast rank"):
        fit_target_subspace_readouts(source, ys, template * 0, target, yt, evaluation, classes=classes)
    with pytest.raises(ValueError, match="full class-contrast rank"):
        fit_target_subspace_readouts(source, ys, template, target * 0, yt, evaluation, classes=classes)
    with pytest.raises(ValueError, match="include all template classes"):
        fit_target_subspace_readouts(source, ys, template, target[yt != "a"], yt[yt != "a"], evaluation, classes=classes)
