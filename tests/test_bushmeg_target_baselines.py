import numpy as np
from scipy.spatial.distance import cdist
from sklearn.covariance import oas

from neureptrace.bushmeg_target_baselines import predict_target_baselines


def test_target_models_match_dense_implementations():
    rng = np.random.default_rng(42)
    p = 27
    labels = np.repeat([10, 20, 30, 40], 12)
    basis = rng.normal(size=(4, p))
    data = rng.normal(size=(len(labels), 4)) @ basis + rng.normal(size=(len(labels), p))
    means = np.stack([data[labels == c].mean(axis=0) for c in np.unique(labels)])
    residuals = data - np.repeat(means, 12, axis=0)
    test = rng.normal(size=(128, p))
    cov, shrinkage = oas(residuals, assume_centered=True)
    assert 0 < shrinkage < 1
    classes = np.unique(labels)
    centroid = classes[cdist(test, means, metric="sqeuclidean").argmin(axis=1)]
    lda = classes[cdist(test, means, metric="mahalanobis", VI=np.linalg.inv(cov)).argmin(axis=1)]
    pred = predict_target_baselines(data, labels, test)
    np.testing.assert_array_equal(pred["target_centroid"], centroid)
    np.testing.assert_array_equal(pred["target_shrinkage_lda"], lda)
    # Each example is scored independently. Noise on other evaluation rows cannot affect it.
    alone = predict_target_baselines(data, labels, test[:1])
    for name in pred:
        np.testing.assert_array_equal(alone[name], pred[name][:1])


def test_oas_one_shot_uses_spherical_covariance():
    train = np.eye(4)
    labels = np.array([3, 5, 6, 9])
    results = predict_target_baselines(train, labels, train)
    np.testing.assert_array_equal(results["target_centroid"], labels)
    np.testing.assert_array_equal(results["target_shrinkage_lda"], labels)
