"""Nuisance controls and a separate, deliberately overlapping anchor diagnostic."""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from neureptrace.bushmeg_oracle import oracle_metadata
from neureptrace.bushmeg_paired_protocols import PARTICIPANTS, _write_json, fit_normalization, freeze_target_split, source_features, source_fold
from neureptrace.bushmeg_protocol_features import fit_source_template, load_subject
from neureptrace.bushmeg_task_control_features import load_pre
from neureptrace.decoding.hyperalignment import fit_projection_to_hyperalignment, transform_with_projection

SEEDS = (0, 1, 2, 3, 4)


def randomization_blocks(subject, *, audit=False):
    """Derive 16-slot units from trial order. Optionally validate their class balance."""
    if subject.groups is None:
        raise ValueError("This control requires 16-class, sample-clock segmented main-task trials.")
    classes = np.unique(subject.labels) if audit else None
    blocks = np.empty(len(subject.groups), dtype=int)
    next_id = 0
    for group in np.unique(subject.groups):
        indices = np.flatnonzero(subject.groups == group)
        if len(indices) % 16:
            raise ValueError("Incomplete 16-slot schedule.")
        for rows in indices.reshape(-1, 16):
            if audit and not np.array_equal(np.sort(subject.labels[rows]), classes):
                raise ValueError("The sixteen-slot exchangeability unit does not contain every image once.")
            blocks[rows] = next_id
            next_id += 1
    return blocks


def shuffle_training(y, blocks, rows, participant, seed):
    """Permute only the supplied training labels inside the audited randomization units."""
    result = np.asarray(y)[rows].copy()
    rng = np.random.default_rng(np.random.SeedSequence([20261210, int(participant), int(seed)]))
    for block in np.unique(blocks[rows]):
        where = np.flatnonzero(blocks[rows] == block)
        result[where] = rng.permutation(result[where])
    return result


def shuffled_feature_rows(blocks, rows, pool, participant, seed):
    """Relink fixed calibration label slots to randomized signals within whole training mini-blocks."""
    pool, rows = np.asarray(pool), np.asarray(rows)
    if not np.isin(rows, pool).all():
        raise ValueError("Calibration rows must belong to the non-test pool.")
    mapping = np.full(len(blocks), -1)
    rng = np.random.default_rng(np.random.SeedSequence([20261210, int(participant), int(seed)]))
    for block in np.unique(blocks[pool]):
        available = pool[blocks[pool] == block]
        if len(available) != 16:
            raise ValueError("Full-block permutation requires intact 16-slot training blocks.")
        mapping[available] = rng.permutation(available)
    return mapping[rows]


def order_predictions(y_train, ord_train, ord_test, classes):
    """Count-model baseline using trial position within each 16-image mini-block."""
    counts = np.stack([np.bincount(ord_train[y_train == c], minlength=16) for c in classes])
    return classes[np.argmax(counts[:, ord_test], axis=0)]


def independent_halves(indices, labels, intervals, seed):
    """Find the largest balanced budget with mutually disjoint entire acquisition intervals."""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(indices)
    y = labels[indices]
    samples = intervals[indices]
    classes = np.unique(labels)
    starts, ends = samples.T
    conflict = np.stack([(starts <= t) & (ends >= t) for t in np.unique(starts)])
    membership = np.stack([y == c for c in classes])
    for k in (16, 8, 4, 2, 1):
        if np.any(membership.sum(axis=1) < 2 * k):
            continue
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads", category=RuntimeWarning)
            solve = milp(
                c=np.zeros(len(indices)),
                integrality=np.ones(len(indices)),
                bounds=Bounds(0, 1),
                constraints=[LinearConstraint(conflict, 0, 1), LinearConstraint(membership, 2 * k, 2 * k)],
                options={"time_limit": 90.0, "threads": 1},
            )
        if solve.status == 2:
            continue
        # A time-limited feasible incumbent is adequate; the objective is a deterministic tie breaker.
        if solve.x is None:
            raise RuntimeError(f"No proven infeasibility or feasible incumbent for k={k}: {solve.message}")
        selected = np.flatnonzero(solve.x > 0.5)
        if np.any(conflict[:, selected].sum(axis=1) > 1) or np.any(membership[:, selected].sum(axis=1) != 2 * k):
            raise RuntimeError("MILP did not satisfy trial independence and class balance.")
        left, right = [], []
        for c in classes:
            picked = rng.permutation(indices[selected[y[selected] == c]])
            left.extend(picked[:k])
            right.extend(picked[k:])
        return k, np.sort(left), np.sort(right)
    return None


def decoder(x, y):
    classes, inv, counts = np.unique(y, return_inverse=True, return_counts=True)
    weights = 128.0 / (len(classes) * counts[inv])
    model = LogisticRegression(C=1.0, solver="newton-cg", tol=1e-11, max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return model.fit(x, y, sample_weight=weights)


def fit_source(sources, labels, target_id):
    train = {p: x for p, x in sources.items() if p != target_id}
    fit = fit_source_template(train, {p: labels[p] for p in train})
    model = decoder(np.vstack(list(fit.aligned_by_subject.values())), np.concatenate([labels[p] for p in train]))
    return fit.template, fit.classes, model


def project_eval(x_train, y_train, x_eval, classes, template):
    anchors = np.stack([x_train[y_train == c].mean(axis=0, dtype=np.float64) for c in classes])
    mapping = fit_projection_to_hyperalignment(anchors, template=template)
    return transform_with_projection(x_eval, mapping)


def aligned_accuracy(x_train, y_train, x_eval, y_eval, source):
    """Fit the map from the specified anchors and score the fixed source decoder."""
    template, classes, model = source
    projected = project_eval(x_train, y_train, x_eval, classes, template)
    return float(balanced_accuracy_score(y_eval, model.predict(projected)))


def core_score(target, rows, evaluation, y_train, source):
    _, classes, _ = source
    white, scale, train = fit_normalization(target, rows)
    x_train = np.asarray(train, dtype=np.float64)
    x_eval = np.asarray(target.transform(white, evaluation) / scale, dtype=np.float64)
    # Match the primary target-full centering and its unpenalized intercept.
    center = np.stack([x_train[y_train == c].mean(axis=0) for c in classes]).mean(axis=0)
    target_only = decoder(x_train - center, y_train)
    y_eval = target.labels[evaluation]
    return {
        "target_full": float(balanced_accuracy_score(y_eval, target_only.predict(x_eval - center))),
        "source_aligned": aligned_accuracy(x_train, y_train, x_eval, y_eval, source),
    }


def matched_overlap_record(target, manifest, source):
    """Matched-budget E1/E2 anchor reuse; not the all-trial full-access oracle O."""
    evaluation = np.array(manifest["evaluation_indices"])
    cell = next(c for c in manifest["cells"] if c["seed"] == 0 and c["k"] == 8)
    if cell["calibration_indices"] is None:
        return {"status": "infeasible", "shortfall_classes": cell["calibration_shortfall_classes"]}
    if target.sampleinfo is None:
        return {"status": "infeasible", "reason": "No raw sample intervals are available to establish disjoint halves."}
    rows = np.array(cell["calibration_indices"])
    split = independent_halves(evaluation, target.labels, target.sampleinfo, seed=20261210 + int(target.participant))
    if split is None:
        return {"status": "infeasible", "reason": "No two nonoverlapping samples per class in the held-out segment."}
    k, subset1, subset2 = split
    # Freeze preprocessing on non-test calibration. Only the anchors vary across halves.
    white, scale, _ = fit_normalization(target, rows)
    coords = [np.asarray(target.transform(white, e) / scale, dtype=np.float64) for e in (subset1, subset2)]
    labels = [target.labels[subset1], target.labels[subset2]]
    score = np.array([
        [aligned_accuracy(coords[i], labels[i], coords[j], labels[j], source) for j in range(2)]
        for i in range(2)
    ])
    return {
        "status": "ok",
        "k": k,
        "subsets": [subset1.tolist(), subset2.tolist()],
        "balanced_accuracy": score.tolist(),
        "overlap_pp": float(50 * (score[0, 0] + score[1, 1] - score[0, 1] - score[1, 0])),
    }


# Keep the historical Python name and JSON stage/filenames for existing reproductions.
oracle_record = matched_overlap_record


def run(cache, output, targets, stage):
    stage = "oracle" if stage == "matched_overlap" else stage
    subjects = {p: load_subject(cache, p) for p in PARTICIPANTS}
    if stage == "prestim":
        subjects = {p: load_pre(s, cache) for p, s in subjects.items()}
    blocks = {p: randomization_blocks(s) for p, s in subjects.items()} if stage.startswith("shuffle") else {}
    sources = source_features(subjects)
    for p in targets:
        started = time.monotonic()
        target = subjects[p]
        manifest = freeze_target_split(target, (8,), SEEDS)
        evaluation = np.array(manifest["evaluation_indices"])
        source_x, source_y = source_fold(subjects, sources, p)
        intact = None if stage.startswith("shuffle") else fit_source(source_x, source_y, p)
        records = []
        if stage == "oracle":
            record = {**oracle_metadata("matched_overlap"), **matched_overlap_record(target, manifest, intact)}
        else:
            for cell in manifest["cells"]:
                seed = cell["seed"]
                if cell["calibration_indices"] is None:
                    records.append({"seed": seed, "status": "infeasible", "shortfall_classes": cell["calibration_shortfall_classes"]})
                    continue
                rows = np.array(cell["calibration_indices"])
                if stage in ("shuffle", "shuffle_full"):
                    source_labels = {q: shuffle_training(y, blocks[q], np.arange(len(y)), q, seed) for q, y in source_y.items()}
                    source = fit_source(source_x, source_labels, p)
                    if stage == "shuffle_full":
                        ytrain = target.labels[rows]
                        rows = shuffled_feature_rows(blocks[p], rows, manifest["non_test_indices"], p, seed)
                    else:
                        ytrain = shuffle_training(target.labels, blocks[p], rows, p, seed)
                else:
                    source, ytrain = intact, target.labels[rows]
                result = core_score(target, rows, evaluation, ytrain, source)
                order = np.arange(len(target.labels)) % 16
                order_pred = order_predictions(ytrain, order[rows], order[evaluation], np.unique(ytrain))
                result["order_only"] = float(balanced_accuracy_score(target.labels[evaluation], order_pred))
                records.append({"seed": seed, "balanced_accuracy": result})
            record = {"cells": records}
        _write_json(
            output / f"{stage}-{p}.json",
            {"participant": p, "stage": stage, "evaluation_sha256": manifest["evaluation_sha256"], "elapsed_seconds": time.monotonic() - started, **record},
        )
        print(f"Finished {stage}, target {p}", flush=True)


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--targets", type=int, nargs="+", choices=PARTICIPANTS, default=PARTICIPANTS)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("matched_overlap", "oracle", "prestim", "shuffle", "shuffle_full", "postcheck"), required=True,
        help="matched_overlap (legacy alias oracle) runs the fixed-budget E1/E2 control",
    )
    add_run_arguments(parser)
    args = parser.parse_args(argv)
    run(args.cache_dir, args.output_dir, args.targets, args.stage)


if __name__ == "__main__":
    main()
