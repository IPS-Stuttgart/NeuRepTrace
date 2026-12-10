import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from neureptrace.bushmeg_budget_models import training_pca
from neureptrace.bushmeg_budget_pooling import PooledReadout


@pytest.mark.parametrize("target_share", [0.2, 0.5])
def test_pooled_softmax_matches_sklearn_with_unbalanced_domains(target_share):
    rng = np.random.default_rng(42)
    ys = np.repeat([0, 1, 2], [9, 14, 10])
    yt = np.repeat([0, 1, 2], [2, 5, 8])
    xs = rng.normal(size=(len(ys), 8))
    xt = rng.normal(size=(len(yt), 8))
    ev = rng.normal(size=(21, 8))
    xs[:, 0] += ys
    xt[:, 0] += yt

    def weights(labels, fraction):
        return 128 * fraction / (3 * np.bincount(labels)[labels])

    expected = LogisticRegression(solver="newton-cg", tol=1e-11).fit(
        np.vstack((xs, xt)),
        np.r_[ys, yt],
        sample_weight=np.r_[weights(ys, 1 - target_share), weights(yt, target_share)],
    )
    pooled = PooledReadout(xs, ys, np.arange(3))
    fitted, diag = pooled.fit(xt, yt, target_share)
    assert diag["max_gradient"] < 2e-6
    np.testing.assert_allclose(pooled.predict(fitted, ev), expected.predict_proba(ev), atol=2e-6)


def test_pca_span_and_rank_are_fixed_by_training_rows():
    rng = np.random.default_rng(19)
    factors = rng.normal(size=(32, 4))
    x = factors @ rng.normal(size=(4, 48)) + 8
    e = rng.normal(size=(10, 48))
    train, test, rank = training_pca(x, e, cap=7)
    assert rank == 4
    np.testing.assert_allclose(train @ train.T, (x - x.mean(0)) @ (x - x.mean(0)).T, atol=1e-10)
    train2, test2, rank2 = training_pca(x, e[:1], cap=7)
    np.testing.assert_array_equal(train, train2)
    np.testing.assert_allclose(test[0], test2[0])
    assert rank2 == rank
