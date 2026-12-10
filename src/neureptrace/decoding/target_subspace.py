"""Paired, class-mean-subspace readouts for one disjoint BUSH-MEG calibration split."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from neureptrace.decoding.hyperalignment import _feature_matrix, fit_projection_to_hyperalignment, transform_with_projection


@dataclass
class TargetSubspaceReadouts:
    classes: np.ndarray
    probabilities: dict[str, np.ndarray]
    diagnostics: dict


def _encoded_labels(labels, classes, rows, name):
    labels = np.asarray(labels)
    if labels.shape != (rows,):
        raise ValueError(f"{name} must supply one label per training row.")
    lookup = {value: index for index, value in enumerate(classes)}
    try:
        encoded = np.array([lookup[value] for value in labels], dtype=int)
    except KeyError as exc:
        raise ValueError(f"{name} contains a label outside classes: {exc}") from exc
    counts = np.bincount(encoded, minlength=len(classes))
    if np.any(counts == 0):
        raise ValueError(f"{name} must include all template classes.")
    return encoded, counts


def fit_target_subspace_readouts(
    source_aligned,
    source_labels,
    source_template,
    target_calibration,
    target_labels,
    target_evaluation,
    *,
    classes,
    C=1.0,
    total_weight=128.0,
    scale_coordinates=False,
    rank_rtol=1e-10,
    solver_tol=1e-11,
    max_iter=2000,
) -> TargetSubspaceReadouts:
    """Fit five L2 logistic readouts on one participant's calibration/evaluation split.

    The caller fits target preprocessing on the calibration rows only, and supplies
    source trials in the coordinates of the source-only template. Template rows
    and all probability columns follow the explicit class order. The primary
    design retains all m-1 centered class contrasts. Rank-deficient splits raise
    an error so that callers can record them as infeasible.

    Every loss has fixed total sample weight, distributed equally across classes.
    In the combined fit, each domain gets half the weight. The optional scaling
    sensitivity uses coordinate-wise standardization on readout training rows
    with the same weights. Evaluation rows are used only for predictions.
    """
    classes = np.asarray(classes)
    if classes.ndim != 1 or len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("classes must list at least two distinct labels in template order.")
    if not np.isfinite(total_weight) or total_weight <= 0 or not np.isfinite(C) or C <= 0:
        raise ValueError("total_weight and C must be finite and positive.")
    if not np.isfinite(rank_rtol) or not 0 < rank_rtol < 1:
        raise ValueError("rank_rtol must be between zero and one.")
    source = _feature_matrix(source_aligned, name="source_aligned")
    template = _feature_matrix(source_template, name="source_template")
    cal = _feature_matrix(target_calibration, name="target_calibration")
    evaluation = _feature_matrix(target_evaluation, name="target_evaluation")
    dimensions = len(classes) - 1
    if template.shape != (len(classes), dimensions) or source.shape[1] != dimensions:
        raise ValueError("source_template must be m by m-1, and source_aligned must have m-1 columns.")
    if cal.shape[1] != evaluation.shape[1]:
        raise ValueError("target_calibration and target_evaluation must have equal feature widths.")
    ys, ns = _encoded_labels(source_labels, classes, len(source), "source_labels")
    yt, nt = _encoded_labels(target_labels, classes, len(cal), "target_labels")

    anchors = np.stack([cal[yt == i].mean(axis=0) for i in range(len(classes))])
    target_center = anchors.mean(axis=0)
    a = anchors - target_center
    s = template - template.mean(axis=0)
    _, target_values, vt = np.linalg.svd(a, full_matrices=False)
    singular_values = {
        "target": target_values,
        "source_template": np.linalg.svd(s, compute_uv=False),
        "cross": np.linalg.svd(a.T @ s, compute_uv=False),
    }
    ranks = {name: int(np.sum(values > values[0] * rank_rtol)) for name, values in singular_values.items()}
    if any(rank != dimensions for rank in ranks.values()):
        raise ValueError(f"Expected full class-contrast rank {dimensions} at relative tolerance {rank_rtol}; observed {ranks}.")
    basis = vt[:dimensions].T
    projection = fit_projection_to_hyperalignment(anchors, template=template)
    q = projection.projection
    projected_cal = transform_with_projection(cal, projection)
    projected_eval = transform_with_projection(evaluation, projection)
    cal_centered = cal - target_center
    eval_centered = evaluation - target_center
    source_weights = total_weight / (len(classes) * ns[ys])
    target_weights = total_weight / (len(classes) * nt[yt])

    probabilities = {}
    iterations = {}
    converged = {}

    def fit(name, x, y, weights, eval_x):
        if scale_coordinates:
            scaler = StandardScaler().fit(x, sample_weight=weights)
            x, eval_x = scaler.transform(x), scaler.transform(eval_x)
        decoder = LogisticRegression(C=C, solver="newton-cg", fit_intercept=True, tol=solver_tol, max_iter=max_iter)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            decoder.fit(x, y, sample_weight=weights)
        probabilities[name] = decoder.predict_proba(eval_x)
        iterations[name] = int(max(decoder.n_iter_))
        converged[name] = not any(issubclass(w.category, ConvergenceWarning) for w in caught)

    fit("target_full", cal_centered, yt, target_weights, eval_centered)
    fit("target_subspace", cal_centered @ basis, yt, target_weights, eval_centered @ basis)
    fit("target_aligned", projected_cal, yt, target_weights, projected_eval)
    fit("source_aligned", source, ys, source_weights, projected_eval)
    fit("combined_aligned", np.vstack([source, projected_cal]), np.r_[ys, yt], np.r_[source_weights, target_weights] / 2, projected_eval)

    diagnostics = {
        "ranks": ranks,
        "rank_rtol": rank_rtol,
        "singular_values": {name: values.tolist() for name, values in singular_values.items()},
        "span_residual_frobenius": float(np.linalg.norm(q - basis @ (basis.T @ q))),
        "rotation_probability_error": float(np.max(np.abs(probabilities["target_aligned"] - probabilities["target_subspace"]))),
        "one_shot_probability_error": (float(np.max(np.abs(probabilities["target_full"] - probabilities["target_subspace"]))) if np.all(nt == 1) else None),
        "converged": converged,
        "iterations": iterations,
        "solver": "newton-cg",
        "C": C,
        "total_weight": total_weight,
        "scale_coordinates": scale_coordinates,
        "solver_tol": solver_tol,
        "max_iter": max_iter,
    }
    return TargetSubspaceReadouts(classes.copy(), probabilities, diagnostics)
