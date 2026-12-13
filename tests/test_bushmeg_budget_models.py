import json
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from neureptrace import bushmeg_budget_models, bushmeg_budget_pooling
from neureptrace.bushmeg_budget_models import _run_fold, training_pca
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


def test_pooled_draws_are_independent_across_budgets_seeds_and_resumes(tmp_path, monkeypatch):
    labels = np.tile([0, 1], 6)
    rng = np.random.default_rng(907)
    features = rng.normal(size=(len(labels), 3))
    source = rng.normal(size=(14, 3))

    class Target:
        participant = "1"

        def fit_whitener(self, rows):
            return None

        def transform(self, whitener, *, rows):
            return features[rows]

    target = Target()
    target.labels = labels
    cells = [
        {"seed": 0, "k": 1, "calibration_indices": [0, 1]},
        {"seed": 0, "k": 2, "calibration_indices": [0, 1, 2, 3]},
        {"seed": 1, "k": 1, "calibration_indices": [2, 3]},
        {"seed": 1, "k": 2, "calibration_indices": [2, 3, 4, 5]},
    ]
    manifest = {"cells": cells, "evaluation_indices": [8, 9], "manifest_sha256": "synthetic-registry", "evaluation_sha256": "synthetic-evaluation"}
    minimize = bushmeg_budget_pooling.minimize
    starts = []

    def record_start(objective, start, **kwargs):
        starts.append(start.copy())
        return minimize(objective, start, **kwargs)

    monkeypatch.setattr(bushmeg_budget_pooling, "minimize", record_start)

    def run(output):
        _run_fold("pooling", {2: source}, {2: np.tile([0, 1], 7)}, {}, target, manifest, output, "cpu", "synthetic-inputs")
        return [r["probability_sha256"] for r in json.loads((output / "fold-1.json").read_text())["cells"]]

    output = tmp_path / "original"
    expected_hashes = run(output)
    assert len(starts) == 2 * len(cells)
    assert all(not np.any(start) for start in starts)

    # Refit a single missing cell beside completed cells in both seeds.
    (output / "cells" / "part-1-seed-1-k-2.json").unlink()
    starts.clear()
    assert run(output) == expected_hashes
    assert len(starts) == 2 and all(not np.any(start) for start in starts)

    # Alter only seed 0 labels. Every fitted probability in seed 1 must be identical.
    target.labels = labels.copy()
    target.labels[[0, 1]] = target.labels[[1, 0]]
    changed = run(tmp_path / "changed")
    assert changed[:2] != expected_hashes[:2]
    assert changed[2:] == expected_hashes[2:]

    # A checkpoint copied to another draw has the correct run receipt but different rows.
    dest = output / "cells" / "part-1-seed-1-k-2.json"
    dest.write_bytes((output / "cells" / "part-1-seed-0-k-2.json").read_bytes())
    with pytest.raises(ValueError, match="calibration draw"):
        run(output)


def test_different_run_cannot_relabel_saved_results(tmp_path, monkeypatch):
    prior = tmp_path / "provenance.json"
    prior.write_text('{"initialization":"another design"}')
    monkeypatch.setattr(bushmeg_budget_models, "PARTICIPANTS", [1])
    monkeypatch.setattr(bushmeg_budget_models, "load_subject", lambda cache, participant: SimpleNamespace(sha256="synthetic-input"))
    with pytest.raises(ValueError, match="Existing output provenance"):
        bushmeg_budget_models.run("pooling", tmp_path, tmp_path, tmp_path, [1], "cpu")
    assert json.loads(prior.read_text()) == {"initialization": "another design"}
