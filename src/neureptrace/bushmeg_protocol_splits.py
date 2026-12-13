"""Freeze participant-local evaluation and adaptation rows for a BUSH-MEG comparison."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def _digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _identifier(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str) and value.strip():
        return value
    if type(value) is int:
        return value
    if type(value) is float and math.isfinite(value):
        return int(value) if value.is_integer() else value
    raise ValueError(f"Expected a non-missing scalar identifier, got {value!r}")


def _design_integers(values, minimum, name):
    values = tuple(values)
    if not values or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < minimum for v in values):
        raise ValueError(f"{name} must contain integers >= {minimum}")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must be unique")
    return sorted(map(int, values))


def _shuffle(rows, participant, seed, role, label=None):
    stream = int(_digest([participant, seed, role, label])[:32], 16)
    return np.random.default_rng(stream).permutation(rows).tolist()


def _reserve_evaluation(rows, labels, groups, participant, evaluation_seed, held_out_group):
    by_class = defaultdict(list)
    for row in rows:
        by_class[labels[row]].append(row)
    if any(len(indices) < 2 for indices in by_class.values()):
        raise ValueError("Every class needs at least two trials for disjoint training and evaluation")

    if groups is None:
        if held_out_group is not None:
            raise ValueError("A specific held-out group requires group identifiers")
        evaluation = []
        for label, indices in by_class.items():
            count = max(1, round(len(indices) / 3))
            evaluation.extend(_shuffle(indices, participant, evaluation_seed, "evaluation", label)[:count])
        return evaluation, None

    by_group = defaultdict(list)
    for row in rows:
        by_group[groups[row]].append(row)
    candidates = []
    for group, indices in by_group.items():
        if held_out_group is not None and group != held_out_group:
            continue
        counts = defaultdict(int)
        for row in indices:
            counts[labels[row]] += 1
        if all(0 < counts[label] < len(class_rows) for label, class_rows in by_class.items()):
            # Prefer a complete group closest to one third of the trials; break ties reproducibly.
            key = abs(3 * len(indices) - len(rows)), _digest([participant, evaluation_seed, group])
            candidates.append((key, group))
    if not candidates:
        raise ValueError("No complete held-out group leaves every class in both evaluation and training")
    group = min(candidates)[1]
    return by_group[group], group


def _check_sample_intervals(intervals, clock_ids, trial_ids, evaluation):
    """Reject shared raw samples across sides within the same recording clock."""
    bounds = np.asarray(intervals)
    if bounds.shape != (len(trial_ids), 2) or bounds.dtype.kind not in "iuf":
        raise ValueError("sample_intervals must have one numeric start/stop pair per trial")
    if not np.all(np.isfinite(bounds)) or np.any(bounds != np.trunc(bounds)) or np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError("Sample intervals must have ordered, finite integer endpoints")
    clocks = [0] * len(trial_ids) if clock_ids is None else [_identifier(clock) for clock in clock_ids]
    if len(clocks) != len(trial_ids):
        raise ValueError("sample_clock_ids must supply one identifier per trial")
    by_clock = defaultdict(list)
    for row, (start, stop) in enumerate(bounds):
        by_clock[clocks[row]].append((int(start), int(stop), row))
    for segments in by_clock.values():
        last_stop = {}
        for start, stop, row in sorted(segments):
            in_evaluation = row in evaluation
            other_side = last_stop.get(not in_evaluation)
            if other_side is not None and start <= other_side:
                raise ValueError("Raw sample intervals overlap between evaluation and non-test rows in a recording clock")
            last_stop[in_evaluation] = max(last_stop.get(in_evaluation, stop), stop)
    return {
        "distinct_clocks": len(by_clock),
        "intervals_checked": len(trial_ids),
        "intervals_sha256": _digest([trial_ids, clocks, bounds.tolist()]),
    }


def build_protocol_splits(
    participant,
    trial_ids: Sequence,
    labels: Sequence,
    *,
    groups: Sequence | None = None,
    sample_intervals: Sequence | None = None,
    sample_clock_ids: Sequence | None = None,
    budgets: Sequence[int] = (1, 2, 4, 8, 16),
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    evaluation_seed: int = 20261210,
    held_out_group=None,
) -> dict:
    """Return a JSON-ready manifest with indices into the supplied rows.

    Grouped splits hold out one entire supplied group. Pass held_out_group to
    choose its identity, for example when rotating through recording segments.
    In the absence of group identifiers, reserve a stratified third per participant.
    Pass inclusive raw sample intervals to check disjointness. Use distinct
    clock IDs only for independently established recordings with separate clocks.
    Unlabeled draws are permutations of the entire non-test pool. Within a seed
    both draw types are prefixes across budgets. Unavailable arms have null rows
    and an explicit reason, allowing a feasible unlabeled arm to run separately.
    """
    participant = _identifier(participant)
    trial_ids = [_identifier(trial) for trial in trial_ids]
    labels = [_identifier(label) for label in labels]
    groups = None if groups is None else [_identifier(group) for group in groups]
    if not trial_ids or len(trial_ids) != len(labels) or (groups is not None and len(groups) != len(trial_ids)):
        raise ValueError("Trial IDs, labels and any groups must describe the same non-empty registry")
    if len(set(trial_ids)) != len(trial_ids):
        raise ValueError("Duplicate participant-local trial ID")
    if len(set(labels)) < 2:
        raise ValueError("Decoding requires at least two classes")
    budgets = _design_integers(budgets, 1, "budgets")
    seeds = _design_integers(seeds, 0, "seeds")
    evaluation_seed = _design_integers([evaluation_seed], 0, "evaluation_seed")[0]
    # Stable ID order makes the selected trial identities independent of input row order.
    rows = sorted(range(len(trial_ids)), key=lambda row: json.dumps(trial_ids[row]))
    evaluation, group = _reserve_evaluation(rows, labels, groups, participant, evaluation_seed, held_out_group)
    evaluation_set = set(evaluation)
    if sample_clock_ids is not None and sample_intervals is None:
        raise ValueError("Must supply sample_intervals when specifying recording clocks")
    overlap_check = None if sample_intervals is None else _check_sample_intervals(sample_intervals, sample_clock_ids, trial_ids, evaluation_set)
    pool = [row for row in rows if row not in evaluation_set]
    by_class = defaultdict(list)
    for row in pool:
        by_class[labels[row]].append(row)
    cells = []
    for seed in seeds:
        shuffled = {label: _shuffle(indices, participant, seed, "labeled", label) for label, indices in by_class.items()}
        unlabeled = _shuffle(pool, participant, seed, "unlabeled")
        for k in budgets:
            scarce = [label for label, indices in shuffled.items() if len(indices) < k]
            count = len(shuffled) * k
            enough_unlabeled = len(pool) >= count
            cells.append(
                {
                    "seed": seed,
                    "k": k,
                    "status": "infeasible" if scarce or not enough_unlabeled else "ok",
                    "calibration_indices": None if scarce else sorted(row for indices in shuffled.values() for row in indices[:k]),
                    "unlabeled_indices": sorted(unlabeled[:count]) if enough_unlabeled else None,
                    "calibration_shortfall_classes": scarce,
                    "unlabeled_shortfall_count": max(0, count - len(pool)),
                }
            )
    manifest = {
        "version": 1,
        "participant": participant,
        "trial_ids": trial_ids,
        "registry_sha256": _digest([participant, trial_ids, labels, groups]),
        "split_unit": "stratified_trial" if groups is None else "group",
        "held_out_group": group,
        "sample_overlap_check": overlap_check,
        "evaluation_seed": evaluation_seed,
        "evaluation_indices": sorted(evaluation),
        "evaluation_sha256": _digest([participant, [trial_ids[row] for row in rows if row in evaluation_set]]),
        "non_test_indices": sorted(pool),
        "classes": sorted(by_class, key=lambda label: (isinstance(label, str), label)),
        "cells": cells,
    }
    manifest["manifest_sha256"] = _digest(manifest)
    return manifest


def write_protocol_manifest(path: Path | str, manifest: dict) -> None:
    """Atomically save the split manifest."""
    path = Path(path)
    content = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if manifest.get("manifest_sha256") != _digest(content):
        raise ValueError("Manifest content disagrees with its digest")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
