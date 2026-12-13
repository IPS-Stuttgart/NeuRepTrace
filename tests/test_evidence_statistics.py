"""Reference checks for the joint participant-by-endpoint inference kernel."""

import itertools
import json

import numpy as np
import pandas as pd
import pytest

from neureptrace.evidence_statistics import infer_evidence


def test_no_assumptions_by_default():
    result, report = infer_evidence([[1, 0, -3]])
    assert result.mean_effect.tolist() == [1, 0, -3]
    assert result.n_positive.tolist() == [1, 0, 0]
    assert result.n_subjects.eq(1).all()
    assert result[["ci_low", "ci_high", "simultaneous_low", "simultaneous_high", "p_raw", "p_fwer", "reference_center"]].isna().all().all()
    assert report["method"] == "descriptive" and report["n_permutations"] == 0
    assert report["p_omnibus"] is report["p_floor"] is None
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("alternative", ["greater", "less", "two-sided"])
def test_exhaustive_sign_flip_includes_identity_and_joint_maximum(alternative):
    data = np.array([[1, -2, 1, 0], [3, -1, 3, 0], [-2, -1, -2, 0], [2, 4, 2, 0], [1, -2, 1, 0]])
    result, report = infer_evidence(data, method="sign_flip", alternative=alternative, n_permutations=33)
    orient = {"greater": lambda x: x, "less": np.negative, "two-sided": np.abs}[alternative]
    observed = orient(data.mean(axis=0))
    null = np.array([orient((data * np.asarray(signs)[:, None]).mean(axis=0)) for signs in itertools.product((-1, 1), repeat=len(data))])
    joint = null.max(axis=1)
    np.testing.assert_array_equal(result.p_raw, (null >= observed).mean(axis=0))
    np.testing.assert_array_equal(result.p_fwer, (joint[:, None] >= observed).mean(axis=0))
    assert report["p_omnibus"] == (joint >= observed.max()).mean() == result.p_fwer.min()
    assert report["exact"] and report["n_permutations"] == len(null)
    assert result.iloc[3].p_raw == result.iloc[3].p_fwer == 1
    assert (result.p_fwer >= result.p_raw).all()


def test_exhaustive_discreteness_and_repeated_endpoints():
    family = np.tile([0.2, 0.2, 0.2], (5, 1))
    greater, one = infer_evidence(family, method="sign_flip")
    two_sided, two = infer_evidence(family, method="sign_flip", alternative="two-sided")
    assert greater.p_fwer.eq(1 / 32).all()
    assert two_sided.p_fwer.eq(2 / 32).all()
    assert one["p_floor"] == 1 / 32 and two["p_floor"] == 2 / 32


def test_seeded_monte_carlo_inclusive_tail_and_independent_bootstrap_stream():
    data = np.arange(-24, 36).reshape(20, 3)
    options = dict(method="sign_flip", n_permutations=50, seed=77)
    result, report = infer_evidence(data, **options)
    again, with_ci = infer_evidence(data, **options, n_bootstrap=200)
    bootstrap, _ = infer_evidence(data, seed=77, n_bootstrap=200)
    assert not report["exact"] and report["p_floor"] == 1 / 51
    assert report["p_omnibus"] == with_ci["p_omnibus"]
    pd.testing.assert_frame_equal(result[["p_raw", "p_fwer"]], again[["p_raw", "p_fwer"]])
    bounds = ["ci_low", "ci_high", "simultaneous_low", "simultaneous_high"]
    pd.testing.assert_frame_equal(again[bounds], bootstrap[bounds])
    for column in (result.p_raw, result.p_fwer):
        assert column.between(1 / 51, 1).all()
        np.testing.assert_allclose(column * 51, np.round(column * 51))


def test_bootstrap_reuses_whole_subjects():
    data = np.array([[1, 1, 3], [-1, -1, 3]], dtype=float)
    result, report = infer_evidence(data, n_bootstrap=500, alpha=0.05)
    assert report["n_bootstrap"] == 500
    assert result.ci_low.tolist() == [-1, -1, 3]
    assert result.ci_high.tolist() == [1, 1, 3]
    assert result.simultaneous_low.tolist() == [-1, -1, 2]
    assert result.simultaneous_high.tolist() == [1, 1, 4]
    assert result.p_fwer.isna().all()


@pytest.mark.parametrize("alternative", ["greater", "less", "two-sided"])
def test_refit_null_centered_symmetrically_and_invariant_to_shifts(alternative):
    # Endpoints have different sharp-null centers and are paired across each fit.
    means = np.array([[1, -20, -9], [0, -10, -9], [-1, -22, -9], [-1, -22, -9]])
    reference = means.mean(axis=0)
    orient = {"greater": lambda x: x, "less": np.negative, "two-sided": np.abs}[alternative]
    scores = orient(means - reference)
    for shift in [0, np.array([-3, 6, 7])]:
        matrix = means + shift
        result, report = infer_evidence(matrix[:1], method="refit", alternative=alternative, n_permutations=3, null_effects=(matrix[i : i + 1] for i in range(1, 4)))
        assert not report["exact"] and report["p_floor"] == 0.25
        np.testing.assert_array_equal(result.reference_center, reference + shift)
        np.testing.assert_array_equal(result.p_raw, (scores >= scores[0]).mean(axis=0))
        np.testing.assert_array_equal(result.p_fwer, (scores.max(axis=1, keepdims=True) >= scores[0]).mean(axis=0))
        assert report["p_omnibus"] == result.p_fwer.min()
        json.dumps(report, allow_nan=False)


def test_null_draws_are_consumed_once_and_need_no_distinct_values():
    reusable = np.zeros((3, 2))

    def nulls():
        for value in [0, 1, 2, 1]:
            reusable.fill(value)
            yield reusable

    result, report = infer_evidence(np.full((3, 2), 2), method="refit", n_permutations=4, null_effects=nulls())
    assert report["p_omnibus"] == 2 / 5
    assert result.p_raw.eq(2 / 5).all()


@pytest.mark.parametrize("effects", [[], [[1.0, True]], [[1.0j]], [[np.nan]], [[np.inf]], [[0], [None]], np.array([1, 2]), np.ma.array([[1]], mask=True)])
def test_invalid_effects_rejected(effects):
    with pytest.raises(ValueError, match="effects"):
        infer_evidence(effects)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(method="other"),
        dict(alternative="one-sided"),
        dict(seed=True),
        dict(n_bootstrap=0.5),
        dict(n_bootstrap=1),
        dict(n_bootstrap=-1),
        dict(method="sign_flip", n_permutations=0),
        dict(n_permutations=True),
        dict(alpha=0),
        dict(alpha=np.nan),
        dict(method="refit"),
        dict(null_effects=[]),
        dict(method="refit", n_permutations=1, null_effects=[]),
        dict(method="refit", n_permutations=1, null_effects=[[[1], [2]], [[2], [1]]]),
        dict(method="refit", n_permutations=1, null_effects=[[[1]]]),
        dict(method="refit", n_permutations=1, null_effects=[[[1], [np.inf]]]),
    ],
)
def test_invalid_design_rejected(kwargs):
    with pytest.raises(ValueError):
        infer_evidence([[1], [2]], **kwargs)


def test_no_one_participant_population_inference():
    for options in (dict(method="sign_flip"), dict(n_bootstrap=100)):
        with pytest.raises(ValueError, match="two participants"):
            infer_evidence([[1]], **options)


@pytest.mark.parametrize("alternative", ["greater", "less", "two-sided"])
def test_refit_family_error_over_an_exchangeable_orbit(alternative):
    # A finite randomization distribution with correlated, skewed endpoints and ties.
    orbit = np.array([[-3, 4], [-1, -2], [-0.5, -8], [0, -3], [0, -3], [-10, -5], [-2, -1], [1, -4]])
    family_p = []
    for i in range(len(orbit)):
        draws = np.delete(orbit, i, axis=0)[:, None, :]
        _, report = infer_evidence(orbit[i : i + 1], method="refit", alternative=alternative, n_permutations=len(draws), null_effects=draws)
        family_p.append(report["p_omnibus"])
    for alpha in np.arange(1, len(orbit) + 1) / len(orbit):
        assert np.mean(np.asarray(family_p) <= alpha) <= alpha


def test_two_sided_refit_numerical_ties_after_centering():
    # Distances of 0.1 and 0.1 + 1e-14 from their average are equal analytically.
    result, report = infer_evidence([[0.1]], method="refit", alternative="two-sided", n_permutations=1, null_effects=[[[0.1 + 1e-14]]])
    assert report["p_omnibus"] == result.p_raw.item() == 1


def test_refit_labels_and_order_checked_if_available():
    observed = pd.DataFrame([[1, 2], [3, 4]], index=["A", "B"], columns=["early", "late"])
    for reordered in [observed.iloc[::-1], observed.iloc[:, ::-1]]:
        with pytest.raises(ValueError, match="labels"):
            infer_evidence(observed, method="refit", n_permutations=1, null_effects=[reordered])
    with pytest.raises(ValueError, match="distinct"):
        infer_evidence(observed.rename(index={"A": "B"}))
