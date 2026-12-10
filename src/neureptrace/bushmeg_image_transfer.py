"""Eight-to-eight image transfer, frozen-span diagnostics and source-template controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.linalg import helmert

from neureptrace.bushmeg_paired_protocols import PARTICIPANTS, _training_rms, _write_json, freeze_target_split
from neureptrace.bushmeg_protocol_controls import _fit_decoder
from neureptrace.bushmeg_protocol_features import fit_source_template, fit_whitener, load_subject

SEED = 20261210
SEEDS = (0, 1, 2, 3, 4)
BUDGETS = (1, 2, 4, 8, 16)


def image_partitions(classes):
    """Draw ten unordered balanced partitions, then evaluate both directions."""
    classes = np.sort(classes)
    if len(classes) != 16 or len(np.unique(classes)) != 16:
        raise ValueError("The study expects 16 distinct images")
    rng = np.random.default_rng(SEED)
    seen = set()
    partitions = []
    while len(partitions) < 10:
        a = np.sort(rng.choice(classes, 8, replace=False))
        b = np.setdiff1d(classes, a)
        if a[0] != classes[0]:
            a, b = b, a
        if tuple(a) not in seen:
            seen.add(tuple(a))
            partitions.append((a, b))
    return partitions


def assignments(m, count=100):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, m, 100]))
    seen = {tuple(range(m))}
    result = []
    while len(result) < count:
        p = tuple(rng.permutation(m))
        if p not in seen:
            seen.add(p)
            result.append(p)
    return np.array(result)


def class_means(x, y, classes):
    return np.stack([x[y == c].mean(axis=0, dtype=np.float64) for c in classes])


def anchor_span(anchors):
    """Keep the identified class contrasts; absence of full rank is explicit."""
    mean = anchors.mean(axis=0)
    u, s, vt = np.linalg.svd(anchors - mean, full_matrices=False)
    rank = int(np.sum(s > s[0] * 1e-10))
    if rank != len(anchors) - 1:
        raise ValueError(f"Expected {len(anchors) - 1} centered anchor contrasts, found {rank}")
    return mean, vt[:rank].T, u[:, :rank] * s[:rank]


def rotations(anchor_coordinates, templates):
    """Batched polar factors in the identified target span for small template permutations."""
    centered = templates - templates.mean(axis=1, keepdims=True)
    cross = anchor_coordinates.T @ centered
    u, s, vt = np.linalg.svd(cross, full_matrices=False)
    if np.any(s[:, -1] <= 1e-10 * s[:, 0]):
        raise ValueError("An anchor cross-product is rank deficient")
    return u @ vt


def nearest_points(x, points):
    """Euclidean nearest-point indices; points ordered by the target class tie rule."""
    return (x @ np.swapaxes(points, -1, -2) - 0.5 * (points * points).sum(-1)[..., None, :]).argmax(-1)


def balanced(prediction, truth, classes):
    if not np.array_equal(np.unique(truth), classes):
        raise ValueError("Missing or unexpected evaluation classes")
    return np.mean(np.stack([(prediction[..., truth == c] == c).mean(-1) for c in classes]), axis=0)


def whitened_training_records(subjects):
    result = {}
    for pid, subject in subjects.items():
        features = subject.transform(subject.fit_whitener(np.arange(len(subject.labels))))
        result[pid] = features / _training_rms(features)
    return result


def _scale_template(template, norm):
    centered = template - template.mean(axis=0)
    return norm * centered / np.linalg.norm(centered)


def geometry_predictions(anchors, evaluation, source_template, permutations):
    mean, basis, coords = anchor_span(anchors)
    evaluation_sub = (evaluation - mean) @ basis
    norm = np.linalg.norm(source_template - source_template.mean(0))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Degenerate source template")
    true = _scale_template(source_template, norm)
    simplex = _scale_template(helmert(len(anchors)).T, norm)

    def assign(points):
        fitted = rotations(coords, points)
        # Reordering the template puts its vertices in target-label order and
        # is exactly inverse-permuting the winning source vertex after fitting.
        return nearest_points(evaluation_sub @ fitted, points)

    correct = assign(true[None])[0]
    scrambled = assign(true[permutations])
    return {
        "target_centroid": nearest_points(evaluation, anchors),
        "source_template": correct,
        "simplex": assign(simplex[None])[0],
        "reassigned": scrambled,
    }


def _geometry_fold(pid, target, xs, ys, manifest, perms, out):
    classes = np.unique(target.labels)
    template = fit_source_template(xs, ys).template
    e = np.array(manifest["evaluation_indices"])
    cells = []
    for cell in manifest["cells"]:
        if cell["calibration_indices"] is None:
            cells.append({"k": cell["k"], "seed": cell["seed"], "status": "infeasible", "shortfall_classes": cell["calibration_shortfall_classes"]})
            continue
        cal = np.array(cell["calibration_indices"])
        white = target.fit_whitener(cal)
        xc = target.transform(white, rows=cal)
        scale = _training_rms(xc)
        pred = geometry_predictions(
            class_means(xc / scale, target.labels[cal], classes),
            target.transform(white, rows=e) / scale,
            template,
            perms,
        )
        scores = {key: np.asarray(balanced(classes[val], target.labels[e], classes)).tolist() for key, val in pred.items()}
        cells.append({"k": cell["k"], "seed": cell["seed"], "scores": scores})
    _write_json(out, {"participant": pid, "evaluation_sha256": manifest["evaluation_sha256"], "cells": cells})


def pooled_sources(source_subjects):
    white = fit_whitener(np.concatenate([s.baseline for s in source_subjects]))
    x = np.concatenate([s.transform(white) for s in source_subjects])
    scale = _training_rms(x)
    x /= scale
    return x, np.concatenate([s.labels for s in source_subjects]), white, scale


def unlabeled_a_draw(a_pool, count, pid, partition, direction, seed):
    """The eligible A pool is known; selection does not use any individual A identity."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, pid, partition, direction, seed]))
    return rng.permutation(a_pool)[:count]


def _source_models(a, b, xs, ys, pooled):
    raw, labels, _, _ = pooled
    b_mask = np.isin(labels, b)
    b_y = labels[b_mask]
    source_b = raw[b_mask]
    full = _fit_decoder(source_b, b_y, b)
    mean, basis, _ = anchor_span(class_means(raw, labels, a))
    reduced = _fit_decoder((source_b - mean) @ basis, b_y, b)
    transfer = fit_source_template(xs, ys, anchor_classes=a)
    align_b = np.concatenate([transfer.aligned_by_subject[p][np.isin(ys[p], b)] for p in xs])
    align_y = np.concatenate([ys[p][np.isin(ys[p], b)] for p in xs])
    decoder = _fit_decoder(align_b, align_y, b)
    return full, reduced, mean, basis, transfer.template, decoder


def split_roles(target, manifest, cell, a, b):
    pool, e = (np.array(manifest[key]) for key in ("non_test_indices", "evaluation_indices"))
    cal = np.array(cell["calibration_indices"])
    a_cal = cal[np.isin(target.labels[cal], a)]
    pool_a = pool[np.isin(target.labels[pool], a)]
    pool_b = pool[np.isin(target.labels[pool], b)]
    e_b = e[np.isin(target.labels[e], b)]
    if np.intersect1d(a, b).size or np.intersect1d(pool, e).size:
        raise ValueError("Target image roles or evaluation and non-test rows overlap")
    if not all((target.labels[a_cal] == c).sum() == cell["k"] for c in a):
        raise ValueError("Unexpected target anchor-label budget")
    return a_cal, pool_a, pool_b, e_b


def _transfer_predictions(target, a_cal, e_b, a, models, perms):
    """This path receives only labeled A calibration and unlabelled B evaluation observations."""
    _, _, _, _, template, decoder = models
    whitener = target.fit_whitener(a_cal)
    x_cal = target.transform(whitener, rows=a_cal)
    scale = _training_rms(x_cal)
    x_eval = target.transform(whitener, rows=e_b) / scale
    mean, basis, coords = anchor_span(class_means(x_cal / scale, target.labels[a_cal], a))
    eval_sub = (x_eval - mean) @ basis
    templates = np.concatenate([template[None], template[perms]], axis=0)
    aligned = eval_sub @ rotations(coords, templates) + template.mean(0)
    pred = decoder.predict(aligned.reshape(-1, aligned.shape[-1])).reshape(aligned.shape[:2])
    return pred, (whitener, scale, mean, basis, x_eval, eval_sub)


def _same_person_diagnostic(target, pool_b, b, transform):
    """Target B training labels are used only by this isolated diagnostic."""
    white, scale, mean, basis, x_eval, eval_sub = transform
    x = target.transform(white, rows=pool_b) / scale
    yp = target.labels[pool_b]
    # Exact orthonormal representation of the training-row span. Isotropic L2
    # forces all fitted coefficients outside it to zero. This preserves the
    # full-feature objective while reducing the repeated optimization cost.
    centered = np.asarray(x, dtype=np.float64) - x.mean(0, dtype=np.float64)
    s2, u = np.linalg.eigh(centered @ centered.T)
    keep = s2 > s2.max() * np.finfo(float).eps * max(centered.shape)
    s, u = np.sqrt(s2[keep]), u[:, keep]
    features = u * s
    eval_features = ((x_eval - x.mean(0, dtype=np.float64)) @ centered.T) @ (u / s)
    full = _fit_decoder(features, yp, b).predict(eval_features)
    reduced = _fit_decoder((x - mean) @ basis, yp, b).predict(eval_sub)
    return full, reduced


def _direction(pid, target, manifest, a, b, split_id, direction, pooled, xs, ys, perms, dest):
    start = time.perf_counter()
    full, reduced, source_mean, source_basis, _template, _decoder = models = _source_models(a, b, xs, ys, pooled)
    _, _, source_white, source_scale = pooled
    e = np.array(manifest["evaluation_indices"])
    e_b = e[np.isin(target.labels[e], b)]
    y = target.labels[e_b]

    def references(white):
        xe = target.transform(white, rows=e_b) / source_scale
        return float(balanced(full.predict(xe), y, b)), float(balanced(reduced.predict((xe - source_mean) @ source_basis), y, b))

    p1, p1_rank = references(source_white)
    cells = []
    for cell in manifest["cells"]:
        if cell["k"] not in (8, 16):
            continue
        if cell["calibration_indices"] is None:
            cells.append({"k": cell["k"], "seed": cell["seed"], "status": "infeasible", "shortfall_classes": cell["calibration_shortfall_classes"]})
            continue
        a_cal, pool_a, pool_b, e_b = split_roles(target, manifest, cell, a, b)
        rows = unlabeled_a_draw(pool_a, len(a_cal), pid, split_id, direction, cell["seed"])
        p2, p2_rank = references(target.fit_whitener(rows))
        preds, transform = _transfer_predictions(target, a_cal, e_b, a, models, perms)
        scores = balanced(preds, y, b)
        p4, p4_span = _same_person_diagnostic(target, pool_b, b, transform)
        cells.append(
            {
                "k": cell["k"],
                "seed": cell["seed"],
                "anchor_rank": transform[3].shape[1],
                "n_target_a_labels": len(a_cal),
                "n_target_b_diagnostic_labels": len(pool_b),
                "scores": {
                    "p1_full": p1,
                    "p1_rank": p1_rank,
                    "p2_full": p2,
                    "p2_rank": p2_rank,
                    "p3_correct": float(scores[0]),
                    "scrambled": scores[1:].tolist(),
                    "p4_full": float(balanced(p4, y, b)),
                    "p4_span": float(balanced(p4_span, y, b)),
                },
            }
        )
    _write_json(
        dest,
        {
            "participant": pid,
            "partition": split_id,
            "direction": direction,
            "evaluation_sha256": manifest["evaluation_sha256"],
            "n_eval": len(e_b),
            "elapsed_seconds": time.perf_counter() - start,
            "cells": cells,
        },
    )


def protocol_design():
    classes = np.arange(1, 17)
    module_dir = Path(__file__).parent
    dependencies = (
        Path(__file__).name,
        "bushmeg_paired_protocols.py",
        "bushmeg_protocol_splits.py",
        "bushmeg_protocol_features.py",
        "bushmeg_protocol_controls.py",
        "bushmeg_source_loso.py",
        "mne_time_decode.py",
        "decoding/source_alignment.py",
        "decoding/hyperalignment.py",
    )
    return {
        "module_sha256": {name: hashlib.sha256((module_dir / name).read_bytes()).hexdigest() for name in dependencies},
        "seed": SEED,
        "calibration_seeds": list(SEEDS),
        "geometry_budgets": list(BUDGETS),
        "transfer_budgets": [8, 16],
        "partitions": [[a.tolist(), b.tolist()] for a, b in image_partitions(classes)],
        "assignments8": assignments(8).tolist(),
        "assignments16": assignments(16).tolist(),
        "environment": [platform.python_version(), np.__version__, scipy.__version__, sklearn.__version__],
    }


def run(cache, out, mode, targets, directions):
    subjects = {p: load_subject(cache, p) for p in PARTICIPANTS}
    classes = np.arange(1, 17)
    first = next(iter(subjects.values()))
    for s in subjects.values():
        if not np.array_equal(s.channels, first.channels) or not np.array_equal(s.times, first.times) or not np.array_equal(np.unique(s.labels), classes):
            raise ValueError("Incompatible cohort sensor, time, or label ordering")
    out.mkdir(parents=True, exist_ok=True)
    design = protocol_design()
    design["hashes"] = {p: s.sha256 for p, s in subjects.items()}
    # Use string keys throughout to support a JSON round trip in the resume check.
    design = json.loads(json.dumps(design))
    path = out / "design.json"
    if path.exists() and json.loads(path.read_text()) != design:
        raise ValueError("Run configuration differs from the frozen design; use a new output directory")
    _write_json(path, design)
    records = whitened_training_records(subjects)
    ps8, ps16 = assignments(8), assignments(16)
    for pid in targets:
        s = subjects[pid]
        manifest = freeze_target_split(s, BUDGETS, SEEDS)
        xs = {p: x for p, x in records.items() if p != pid}
        ys = {p: subjects[p].labels for p in xs}
        if mode in ("geometry", "both"):
            dest = out / f"geometry-{pid}.json"
            if not dest.exists():
                _geometry_fold(pid, s, xs, ys, manifest, ps16, dest)
                print(f"Completed geometry participant {pid}", flush=True)
        if mode in ("transfer", "both"):
            pooled = pooled_sources([subjects[p] for p in xs])
            for idx, (a, b) in enumerate(image_partitions(classes)):
                for d, (aa, bb) in enumerate(((a, b), (b, a))):
                    dest = out / f"transfer-{pid}-{idx}-{d}.json"
                    if dest.exists() or (directions is not None and 2 * idx + d not in directions):
                        continue
                    _direction(pid, s, manifest, aa, bb, idx, d, pooled, xs, ys, ps8, dest)
                    print(f"Completed participant {pid}, partition {idx}, direction {d}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("geometry", "transfer", "both"), default="both")
    p.add_argument("--targets", nargs="+", type=int, choices=PARTICIPANTS, default=PARTICIPANTS)
    p.add_argument("--directions", nargs="+", type=int, choices=range(20))
    args = p.parse_args()
    run(args.cache_dir, args.output_dir, args.mode, args.targets, args.directions)


if __name__ == "__main__":
    main()
