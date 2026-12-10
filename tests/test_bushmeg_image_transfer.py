import numpy as np
from scipy.linalg import helmert

from neureptrace.bushmeg_image_transfer import (
    _fit_decoder,
    _same_person_diagnostic,
    _transfer_predictions,
    anchor_span,
    assignments,
    geometry_predictions,
    image_partitions,
    nearest_points,
    rotations,
    split_roles,
    unlabeled_a_draw,
)


def test_frozen_partitions_permutations_and_nested_unlabeled_draws():
    ids = np.arange(1, 17)
    parts = image_partitions(ids)
    assert len({tuple(a) for a, b in parts}) == 10
    for a, b in parts:
        np.testing.assert_array_equal(np.sort(np.r_[a, b]), ids)
    for m in (8, 16):
        perms = assignments(m)
        assert len(set(map(tuple, perms))) == 100
        assert all(not np.array_equal(p, np.arange(m)) for p in perms)
    pool = np.arange(200)
    np.testing.assert_array_equal(unlabeled_a_draw(pool, 64, 1, 1, 0, 3), unlabeled_a_draw(pool, 128, 1, 1, 0, 3)[:64])


def test_transfer_accepts_only_a_labels_and_fits_the_whitener_on_a():
    rng = np.random.default_rng(128)
    a = np.arange(8)
    b = np.arange(8, 16)
    a_rows = np.arange(32)
    e_rows = np.arange(50, 72)
    signals = rng.normal(size=(80, 31))
    a_y = np.tile(a, 4)

    class Labels:
        def __getitem__(self, rows):
            np.testing.assert_array_equal(rows, a_rows)
            return a_y

    class Inputs:
        labels = Labels()

        def fit_whitener(self, rows):
            np.testing.assert_array_equal(rows, a_rows)
            return "A-only"

        def transform(self, whitener, *, rows):
            assert whitener == "A-only"
            assert np.array_equal(rows, a_rows) or np.array_equal(rows, e_rows)
            return signals[rows]

    source_template = rng.normal(size=(8, 7))
    source_y = np.tile(b, 5)
    decoder = _fit_decoder(rng.normal(size=(len(source_y), 7)), source_y, b)
    pred, transform = _transfer_predictions(Inputs(), a_rows, e_rows, a, (None, None, None, None, source_template, decoder), assignments(8, 5))
    assert pred.shape == (6, len(e_rows))
    assert transform[3].shape == (31, 7)
    assert np.isin(pred, b).all()


def test_small_svd_matches_native_refit_and_inverse_simplex_assignment():
    rng = np.random.default_rng(42)
    m = 8
    a = rng.normal(size=(m, 50))
    e = rng.normal(size=(31, 50))
    t = rng.normal(size=(m, m - 1))
    t -= t.mean(0)
    p = assignments(m, 7)
    expected = []
    for permutation in p:
        u, _, vt = np.linalg.svd((a - a.mean(0)).T @ t[permutation], full_matrices=False)
        xe = (e - a.mean(0)) @ (u @ vt)
        expected.append(np.argsort(permutation)[nearest_points(xe, t)])
    result = geometry_predictions(a, e, t, p)
    np.testing.assert_array_equal(result["reassigned"], np.array(expected))
    mean, basis, coords = anchor_span(a)
    s = helmert(m).T
    all_points = np.concatenate([s[None], s[p]])
    distances = (e - mean) @ basis @ rotations(coords, all_points)
    scores = distances @ all_points.transpose(0, 2, 1) - (all_points**2).sum(-1)[:, None, :] / 2
    np.testing.assert_allclose(scores, np.broadcast_to(scores[0], scores.shape), atol=1e-12)
    assert basis.shape == (50, 7)


def test_target_image_roles_and_full_readout_in_sample_span():
    rng = np.random.default_rng(7)
    labels = np.tile(np.arange(16), 5)
    x = rng.normal(size=(80, 63))

    class S:
        def transform(self, unused, rows):
            return x[rows]

    target = S()
    target.labels = labels
    manifest = {"evaluation_indices": list(range(64, 80)), "non_test_indices": list(range(64))}
    cell = {"calibration_indices": list(range(16)), "k": 1}
    a, b = np.arange(8), np.arange(8, 16)
    ac, _ap, bp, be = split_roles(target, manifest, cell, a, b)
    assert not set(bp) & set(ac)
    assert set(labels[ac]) == set(a) and set(labels[be]) == set(b) and not set(be) & set(bp)
    mean, basis, _ = anchor_span(x[ac])
    xe = x[be]
    res = _same_person_diagnostic(target, bp, b, (None, 1.0, mean, basis, xe, (xe - mean) @ basis))
    expected = _fit_decoder(x[bp], labels[bp], b).predict(xe)
    np.testing.assert_array_equal(res[0], expected)
