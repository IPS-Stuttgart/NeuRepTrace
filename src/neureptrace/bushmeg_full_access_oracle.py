"""Full-access BUSH-MEG oracle O; deliberately reuses all scored target trials.

Port of the manuscript's reproducibility/review/full_access_oracle.py
(blob e1a02de1ae5dbaf36efe9f0a6c41303f7d6288f5).
This is an aligned-source diagnostic, NOT a generalization estimate.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from neureptrace.bushmeg_paired_protocols import PARTICIPANTS, _training_rms, _write_json, freeze_target_split
from neureptrace.bushmeg_protocol_features import load_subject
from neureptrace.bushmeg_task_control_cue import score_anchors
from neureptrace.bushmeg_task_controls import SEEDS, fit_source

BOOTSTRAP_SEED = 20261210
BOOTSTRAP_DRAWS = 10000


def _summary(scores):
    """Descriptive percentile interval over participants, in percentage units."""
    values = np.asarray(scores, dtype=np.float64)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(values), size=(BOOTSTRAP_DRAWS, len(values)))
    lo, hi = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return {"n": len(values), "mean": float(values.mean()), "lower95": float(lo), "upper95": float(hi)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hash_set(digests):
    return hashlib.sha256("\n".join(sorted(digests)).encode("ascii")).hexdigest()


def verify(primary, subjects, primary_manifest):
    """Check the exact frozen k=8 split and published input/split hash sets."""
    inputs = {str(p): s.sha256 for p, s in subjects.items()}
    if inputs != read(primary / "provenance.json")["input_sha256"]:
        raise ValueError("Cache input hashes differ from the primary run")
    first = subjects[PARTICIPANTS[0]]
    classes = np.unique(first.labels)
    splits, references = {}, {}
    for p, subject in subjects.items():
        split = freeze_target_split(subject, (8,), SEEDS)
        fold = read(primary / f"fold-{p}.json")
        if (fold["target"] != p or fold["n_sources"] != len(subjects) - 1
                or read(primary / "manifests" / f"part-{p}.json") != split
                or any(fold[key] != split[key] for key in ("manifest_sha256", "evaluation_sha256"))):
            raise ValueError(f"Primary split mismatch for participant {p}")
        evaluation = np.asarray(split["evaluation_indices"])
        if (len(classes) != 16 or not np.array_equal(np.sort(subject.labels), np.repeat(classes, 45))
                or not np.array_equal(np.sort(subject.labels[evaluation]), np.repeat(classes, 9))
                or split["split_unit"] != "group" or not np.array_equal(subject.channels, first.channels)
                or not np.array_equal(subject.times, first.times)):
            raise ValueError(f"Unexpected BUSH trial counts, segment or sensor grid for participant {p}")
        cells = fold["cells"]
        if (len(cells) != len(SEEDS) or {c["seed"] for c in cells} != set(SEEDS)
                or any(c["k"] != 8 or c["status"] != "ok" or c["n_test"] != 144 for c in cells)):
            raise ValueError(f"Incomplete primary fold for participant {p}")
        references[p] = {c["seed"]: c["balanced_accuracy"]["source_aligned"] for c in cells}
        splits[p] = split

    hashes = {"input_sha256_set": hash_set(inputs.values())}
    for key in ("manifest_sha256", "evaluation_sha256"):
        hashes[key + "_set"] = hash_set(split[key] for split in splits.values())
    published = read(primary_manifest)
    if any(published[key] != value for key, value in hashes.items()):
        raise ValueError("Inputs or splits differ from the paper's primary manifest")
    return splits, references, hashes


def run(cache_dir, primary, private, output, primary_manifest):
    """Replay the primary controls and score O once per target, with no public row-level data."""
    cache_dir, primary, private, output, primary_manifest = map(Path, (cache_dir, primary, private, output, primary_manifest))
    receipt_paths = {p: private / f"full-access-oracle-{p}.json" for p in PARTICIPANTS}
    if output.resolve().is_relative_to(private.resolve()):
        raise ValueError("Aggregate output must be separate from the private receipt directory")
    if output.exists() or any(path.exists() for path in receipt_paths.values()):
        raise FileExistsError("Use fresh aggregate and receipt paths; refusing to overwrite an earlier run")
    subjects = {p: load_subject(cache_dir, p) for p in PARTICIPANTS}
    splits, references, hashes = verify(primary, subjects, primary_manifest)
    labels = {p: s.labels for p, s in subjects.items()}
    sources = {}
    for p, subject in subjects.items():
        x = subject.transform(subject.fit_whitener(np.arange(len(subject.labels))))
        sources[p] = x / _training_rms(x)

    scores, receipts = [], {}
    for p, target in subjects.items():
        split = splits[p]
        evaluation = np.asarray(split["evaluation_indices"])
        # Exclude p at the call boundary as well as inside fit_source. Its
        # all-trial representation above is permitted only as another fold's source.
        source_x = {q: x for q, x in sources.items() if q != p}
        source_y = {q: labels[q] for q in source_x}
        source = fit_source(source_x, source_y, p)
        for cell in split["cells"]:
            rows = np.asarray(cell["calibration_indices"])
            replay = score_anchors(target, rows, target, evaluation, source)
            if not np.isclose(replay, references[p][cell["seed"]], rtol=0, atol=1e-12):
                raise ValueError(f"Primary replay mismatch for participant {p}, seed {cell['seed']}")

        # Only O refits whitening, RMS and class means on all trials, including evaluation.
        all_rows = np.arange(len(target.labels))
        score = score_anchors(target, all_rows, target, evaluation, source)
        scores.append(100 * score)
        receipts[p] = {
            "protocol": "O", "generalization_estimate": False, "target": p, "input_sha256": target.sha256, "manifest_sha256": split["manifest_sha256"],
            "evaluation_sha256": split["evaluation_sha256"], "evaluation_indices": evaluation.tolist(),
            "target_fit_indices": all_rows.tolist(), "balanced_accuracy": score,
        }

    # No new receipts or aggregate are written if any primary replay fails.
    for p, receipt in receipts.items():
        _write_json(receipt_paths[p], receipt)
    _write_json(output, {
        "protocol": "O", "diagnostic": "full-access aligned source", "generalization_estimate": False,
        "source_trials_per_fold": 720 * (len(subjects) - 1), "target_fit_trials": 720,
        "target_scored_trials": 144, "target_reused_trials": 144,
        "verified_primary_cells": len(subjects) * len(SEEDS), **hashes,
        "balanced_accuracy_percent": _summary(scores),
        "participant_bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True, help="Private primary-k8 run")
    parser.add_argument("--primary-manifest", type=Path, required=True, help="Published paper run_manifest.json")
    parser.add_argument("--private", type=Path, required=True, help="Private directory for per-person receipts")
    parser.add_argument("--output", type=Path, required=True, help="Aggregate diagnostic JSON file")
    with threadpool_limits(limits=1):
        run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
