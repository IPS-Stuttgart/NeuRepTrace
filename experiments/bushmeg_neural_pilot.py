"""Three-person BUSH-MEG neural pilot. All private inputs remain in memory."""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, log_loss

from neureptrace.bushmeg_paired_protocols import freeze_target_split
from neureptrace.bushmeg_protocol_controls import predict_controls
from neureptrace.bushmeg_protocol_features import CENTERS, WIDTH, extract_subject
from neureptrace.bushmeg_source_loso import WindowSpec, _sample_indices_for_window
from neureptrace.io import fieldtrip_mat as ft

PARTICIPANTS = (1, 2, 3)
SEED = 13
EPOCHS = 20


def data_dir():
    roots = [Path(os.environ["BUSH_MEG_DATA_DIR"])] if os.getenv("BUSH_MEG_DATA_DIR") else []
    for folder in ("/home/github-runner/.cache/datasets", "/mnt/lexar4tb/datasets"):
        roots.extend(p.parent for p in Path(folder).glob("**/Part1Data.mat"))
    for root in roots:
        if all((root / f"Part{pid}Data.mat").is_file() for pid in PARTICIPANTS):
            return root
    raise FileNotFoundError("The selected BUSH-MEG main-task recordings must already be cached.")


def load_cohort():
    root = data_dir()
    cohort, splits = [], []
    for pid in PARTICIPANTS:
        subject = extract_subject(root / f"Part{pid}Data.mat", pid, "main", digest="in-memory")
        split = freeze_target_split(subject, (8,), (0,))
        evaluation = split["evaluation_indices"]
        assert split["split_unit"] == "group" and split["sample_overlap_check"]["intervals_checked"] == 720
        assert len(split["non_test_indices"]) == 576 and len(evaluation) == 144
        assert len(subject.channels) == 273 and len(np.unique(subject.labels)) == 16
        assert np.all(np.unique(subject.labels[evaluation], return_counts=True)[1] == 9)
        if cohort:
            assert np.array_equal(subject.channels, cohort[0].channels)
            assert np.array_equal(subject.times, cohort[0].times)
            assert np.array_equal(np.unique(subject.labels), np.unique(cohort[0].labels))
        cohort.append(subject)
        splits.append(split)
    grid = cohort[0].times
    print("Validated 3 grouped splits, samples, Hz, epoch bounds", len(grid), ft._sampling_frequency(grid), grid[[0, -1]])
    return cohort, splits


def metrics(labels, classes, probabilities):
    assert probabilities.shape == (144, 16) and np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    return balanced_accuracy_score(labels, classes[probabilities.argmax(1)]), log_loss(labels, probabilities, labels=classes)


def summarize(arm, model, scores, start, window="response"):
    assert len(scores) == len(PARTICIPANTS)
    ba, loss = np.mean(scores, axis=0)
    result = dict(protocol=arm, model=model, window=window, targets=len(scores), train_per_target=576 if arm == "P4" else 1440,
                  test_per_target=144, balanced_accuracy=ba, log_loss=loss, elapsed_seconds=round(time.monotonic() - start, 2))
    print("AGGREGATE", result, flush=True)
    return result


def write_summary(rows, path):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def baseline(cohort, splits):
    start = time.monotonic()
    scores = {"P1": [], "P4": []}
    for i, (target, split) in enumerate(zip(cohort, splits, strict=True)):
        classes, controls, _ = predict_controls(target, [other for j, other in enumerate(cohort) if j != i], split)
        for record in controls:
            if record["arm"] in scores:
                scores[record["arm"]].append(metrics(target.labels[split["evaluation_indices"]], classes, record["probabilities"]))
    return [summarize(arm, "dct-logistic", values, start) for arm, values in scores.items()]


def raw_epochs(subject, full=False):
    path = data_dir() / f"Part{subject.participant}Data.mat"
    raw = ft._select_mat_variable(ft._loadmat(path), "data")
    trials = ft._normalize_trials(ft._get_field(raw, "trial"))
    assert len(trials) == len(subject.labels)
    # The contiguous union of the same five response windows used for the DCT control.
    grid = subject.times
    idx = np.arange(len(grid)) if full else np.unique(np.concatenate([_sample_indices_for_window(grid, WindowSpec(c, WIDTH)) for c in CENTERS]))
    assert np.all(np.diff(idx) == 1)
    epochs = np.empty((len(trials), len(subject.channels), len(idx)), dtype=np.float32)
    for i, trial in enumerate(trials):
        epochs[i] = trial[:, idx[0] : idx[-1] + 1]
    assert np.isfinite(epochs).all()
    return epochs


if __name__ == "__main__":
    subjects, splits = load_cohort()
    print("Response shape", raw_epochs(subjects[0]).shape)
    baseline(subjects, splits)

