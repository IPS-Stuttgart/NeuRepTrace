"""Fit the P1, P2 and P4 controls for a frozen BUSH-MEG target split."""

from __future__ import annotations

import argparse
import hashlib
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from neureptrace.bushmeg_paired_protocols import PARTICIPANTS, _training_rms, _write_json, freeze_target_split
from neureptrace.bushmeg_protocol_features import fit_whitener, load_subject
from neureptrace.bushmeg_protocol_splits import write_protocol_manifest


def _fit_decoder(features, labels, classes):
    observed, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if not np.array_equal(observed, classes):
        raise ValueError("Training rows must contain every class in the fixed comparison.")
    weights = 128.0 / (len(classes) * counts[inverse])
    decoder = LogisticRegression(C=1.0, solver="lbfgs", tol=1e-9, max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        decoder.fit(features, labels, sample_weight=weights)
    return decoder


def _indices(values, n, name):
    rows = np.asarray(values)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows) or len(rows) != len(np.unique(rows)) or rows.min() < 0 or rows.max() >= n:
        raise ValueError(f"{name} must be unique, valid trial indices.")
    return rows


def predict_controls(target, sources, manifest):
    """Return scores' input probabilities for a fixed split, without consulting E labels.

    The source classifier uses a single baseline whitening transform and scalar RMS
    fitted across source training trials. Both P2 arms change only the whitening of
    the target input. The manifest defines nested label-blind draws from non-test rows.
    P4 fits its own full labeled target training set, whitener, scalar RMS and decoder.
    """
    sources = list(sources)
    if not sources or len({str(subject.participant) for subject in [target, *sources]}) != len(sources) + 1:
        raise ValueError("Source participants must be distinct and exclude the target.")
    if str(target.participant) != str(manifest["participant"]) or list(target.trial_ids) != manifest["trial_ids"]:
        raise ValueError("Target participant and ordered trial IDs must match the frozen manifest.")
    for subject in sources:
        if not np.array_equal(subject.channels, target.channels) or not np.array_equal(subject.times, target.times):
            raise ValueError("Source and target sensor order and sample times must match.")
    classes = np.unique(sources[0].labels)
    if not all(np.array_equal(np.unique(subject.labels), classes) for subject in sources):
        raise ValueError("Every source must include the same classes.")
    n = len(target.trial_ids)
    evaluation = _indices(manifest["evaluation_indices"], n, "evaluation")
    pool = _indices(manifest["non_test_indices"], n, "non-test")
    if len(pool) + len(evaluation) != n or np.intersect1d(pool, evaluation).size:
        raise ValueError("Evaluation and non-test indices must partition the target trials.")

    # One common source transform yields a fully inductive P1 and exactly the
    # same source model, scaling and sensor basis in every P2 comparison.
    source_whitener = fit_whitener(np.concatenate([subject.baseline for subject in sources]))
    source_y = np.concatenate([subject.labels for subject in sources])
    width = np.prod(sources[0].dct.shape[1:])
    source_x = np.empty((len(source_y), width), dtype=np.float32)
    offset = 0
    sum_squares = 0.0
    for subject in sources:
        features = subject.transform(source_whitener)
        source_x[offset : offset + len(features)] = features
        sum_squares += np.einsum("ij,ij->", features, features, dtype=np.float64)
        offset += len(features)
    source_scale = float(np.sqrt(sum_squares / source_x.size))
    if not np.isfinite(source_scale) or source_scale <= 0:
        raise ValueError("Source training RMS must be finite and positive.")
    source_x /= source_scale
    source_decoder = _fit_decoder(source_x, source_y, classes)
    del source_x

    def source_prediction(whitener):
        return source_decoder.predict_proba(target.transform(whitener, rows=evaluation) / source_scale)

    target_whitener = target.fit_whitener(pool)
    outputs = [
        {"arm": "P1", "target_labeled": 0, "target_unlabeled": 0, "probabilities": source_prediction(source_whitener)},
        {"arm": "P2_full", "target_labeled": 0, "target_unlabeled": len(pool), "probabilities": source_prediction(target_whitener)},
    ]
    for cell in manifest["cells"]:
        record = {"arm": "P2_matched", "k": cell["k"], "seed": cell["seed"], "target_labeled": 0}
        if cell["unlabeled_indices"] is None:
            record.update(status="infeasible", shortfall=cell["unlabeled_shortfall_count"])
        else:
            unlabeled = _indices(cell["unlabeled_indices"], n, "unlabeled")
            if len(unlabeled) != len(classes) * cell["k"] or not np.isin(unlabeled, pool).all():
                raise ValueError("Matched P2 must use the planned count of unlabeled non-test rows.")
            record.update(target_unlabeled=len(unlabeled), probabilities=source_prediction(target.fit_whitener(unlabeled)))
        outputs.append(record)

    # P4 is the first fit in this function to read any target labels.
    x_train = target.transform(target_whitener, rows=pool)
    target_scale = _training_rms(x_train)
    target_decoder = _fit_decoder(x_train / target_scale, target.labels[pool], classes)
    x_eval = target.transform(target_whitener, rows=evaluation) / target_scale
    outputs.append({"arm": "P4", "target_labeled": len(pool), "target_unlabeled": 0, "probabilities": target_decoder.predict_proba(x_eval)})
    diagnostics = {
        "source_rms": source_scale,
        "target_full_rms": target_scale,
        "source_training_rows": len(source_y),
        "source_iterations": int(max(source_decoder.n_iter_)),
        "target_full_iterations": int(max(target_decoder.n_iter_)),
        "C": 1.0,
        "total_weight": 128.0,
        "solver": "lbfgs",
        "solver_tol": 1e-9,
        "max_iter": 2000,
    }
    return classes, outputs, diagnostics


def run(cache_dir, output_dir, targets, budgets, seeds):
    subjects = {pid: load_subject(cache_dir, pid) for pid in PARTICIPANTS}
    for pid in targets:
        start = time.perf_counter()
        target = subjects[pid]
        manifest = freeze_target_split(target, budgets, seeds)
        write_protocol_manifest(output_dir / "manifests" / f"part-{pid}.json", manifest)
        print(f"Fitting P1/P2 shared source classifier and P4 for target {pid}", flush=True)
        classes, records, diagnostics = predict_controls(target, [s for p, s in subjects.items() if p != pid], manifest)
        y_eval = target.labels[manifest["evaluation_indices"]]
        for record in records:
            if "probabilities" in record:
                probs = record.pop("probabilities")
                record.update(
                    status="ok",
                    balanced_accuracy=float(balanced_accuracy_score(y_eval, classes[probs.argmax(axis=1)])),
                    probability_sha256=hashlib.sha256(probs.tobytes()).hexdigest(),
                )
        modules = ["bushmeg_protocol_controls.py", "bushmeg_protocol_features.py", "bushmeg_protocol_splits.py", "bushmeg_paired_protocols.py"]
        _write_json(
            output_dir / f"controls-{pid}.json",
            {
                "target": pid,
                "classes": classes.tolist(),
                "n_test": len(y_eval),
                "n_sources": len(subjects) - 1,
                "evaluation_sha256": manifest["evaluation_sha256"],
                "manifest_sha256": manifest["manifest_sha256"],
                "split_unit": manifest["split_unit"],
                "held_out_group": manifest["held_out_group"],
                "elapsed_seconds": time.perf_counter() - start,
                "diagnostics": diagnostics,
                "controls": records,
                "input_sha256": {str(p): s.sha256 for p, s in subjects.items()},
                "module_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in modules},
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__, "scipy": scipy.__version__},
            },
        )
        print(f"Saved P1/P2/P4 for target {pid}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--targets", type=int, nargs="+", choices=PARTICIPANTS, default=PARTICIPANTS)
    parser.add_argument("--budgets", type=int, nargs="+", default=[8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args(argv)
    if len(set(args.targets)) != len(args.targets):
        parser.error("--targets must be unique")
    run(args.cache_dir, args.output_dir, args.targets, args.budgets, args.seeds)


if __name__ == "__main__":
    main()
