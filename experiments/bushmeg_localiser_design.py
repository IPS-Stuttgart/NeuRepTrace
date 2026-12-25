"""Frozen, retrospective fixed-donor localiser design (no decoder fitting)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

PARTICIPANTS = (1, 2, 3, 4, 6, 8, 9, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27)
DESIGN_SEED = 20261214
BUDGETS = (1, 2, 4, 8, 16, 24, 36)
CLASSICAL_METHODS = (
    "target_logistic", "target_lda", "target_span",
    "aligned_source", "pooled_equal", "unlabelled_whitening",
)


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def rows_digest(subject, rows):
    """Canonical trial-membership hash; no features or labels in the public hash."""
    return digest(sorted(str(x) for x in subject.trial_ids[np.asarray(rows, dtype=int)]))


def donor_panel(seed=DESIGN_SEED, participants=PARTICIPANTS, n_donors=5):
    cohort = np.asarray(sorted(set(int(p) for p in participants)), dtype=int)
    if len(cohort) != len(participants) or not 1 <= n_donors < len(cohort):
        raise ValueError("A panel needs a unique cohort and disjoint nonempty donor/target sets")
    donors = sorted(int(p) for p in np.random.default_rng(seed).permutation(cohort)[:n_donors])
    return {"donors": donors, "targets": [int(p) for p in cohort if p not in donors]}


def study_spec():
    return {
        "version": 1,
        "design_seed": DESIGN_SEED,
        "panels": {"primary": donor_panel()},
        "budgets": list(BUDGETS),
        "policies": ["chronological", "random"],
        "seeds_by_policy": {"chronological": [0], "random": [0, 1, 2, 3, 4]},
        "n_stimuli": 16,
        "donor_trials_per_stimulus": 45,
        "reference_budget": 36,
        "evaluation_trials_per_stimulus": 9,
        "evaluation_group": 4,
        "primary": {
            "method": "pooled_equal", "reference": "target_logistic",
            "budget": 2, "policy": "chronological", "endpoint": "passive",
        },
        "replacement_margin": None,
        "descriptive_margin_sensitivity_pp": [2, 5, 10],
        "chronology_status": "export_order_proxy; original acquisition order not independently verified",
        "photograph_identity_status": "cross_participant_code_to_photograph_lookup_not_verified",
        "upstream_preprocessing_status": "claims_begin_at_supplied_arrays; raw_to_FieldTrip_history_incomplete",
        "analysis_status": "retrospective_extension_on_previously_analysed_recordings",
        "neural": {
            "budgets": [1, 2], "policies": ["chronological"], "seed": 13,
            "source_epochs": 20, "adaptation_epochs": 20, "scratch_epochs": 80,
            "selection": "fixed_exploratory_policy; not_tuned_on_recipient_evaluation",
        },
    }


def validate_spec(spec):
    if spec["version"] != 1 or spec["n_stimuli"] != 16:
        raise ValueError("Unsupported study design")
    if spec["reference_budget"] + spec["evaluation_trials_per_stimulus"] != 45:
        raise ValueError("Training and evaluation budgets must partition the 45 trials")
    if spec.get("replacement_margin") is not None:
        raise ValueError("No replacement/noninferiority margin has been agreed for this study")
    budgets = spec["budgets"]
    if len(set(budgets)) != len(budgets) or any(k < 1 or k > 36 for k in budgets):
        raise ValueError("Budgets must be unique and in [1,36]")
    if set(spec["policies"]) != {"chronological", "random"}:
        raise ValueError("Both primary chronology proxy and random sensitivity must be declared")
    for panel in spec["panels"].values():
        donors, targets = panel["donors"], panel["targets"]
        if len(donors) != 5 or len(targets) != 18:
            raise ValueError("The fixed-bank design requires five donors and eighteen recipients")
        if set(donors) & set(targets) or sorted(donors + targets) != list(PARTICIPANTS):
            raise ValueError("Each panel must partition the fixed cohort without overlap")
    return spec


def load_spec(path=None):
    return validate_spec(json.loads(Path(path).read_text()) if path else study_spec())


def target_manifest(subject, spec, *, policies=None, budgets=None):
    """Choose all permitted rows before fitting; chronology is only an export-order proxy."""
    validate_spec(spec)
    labels = np.asarray(subject.labels)
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) != 16 or len(labels) != 720 or not np.all(counts == 45):
        raise ValueError(f"{subject.participant}: expected 16 classes with 45 trials each")
    groups = np.asarray(subject.groups)
    if groups.shape != labels.shape or not np.array_equal(np.unique(groups), np.arange(5)):
        raise ValueError("Five sample-clock reset groups are required")
    if np.any(np.diff(groups) < 0):
        raise ValueError("Export group order is not monotone")
    for group in range(5):
        group_labels = labels[groups == group]
        group_classes, group_counts = np.unique(group_labels, return_counts=True)
        if len(group_labels) != 144 or not np.array_equal(group_classes, classes) or not np.all(group_counts == 9):
            raise ValueError("Each group must have nine trials per stimulus")
    for start in range(0, len(labels), 16):
        if not np.array_equal(np.sort(labels[start:start + 16]), classes):
            raise ValueError("Export is not a sequence of complete sixteen-stimulus mini-blocks")
    evaluation = np.flatnonzero(groups == spec["evaluation_group"])
    pool = np.flatnonzero(groups < spec["evaluation_group"])
    if len(pool) != 576 or len(evaluation) != 144 or np.intersect1d(pool, evaluation).size:
        raise ValueError("Frozen 36+9 split is unavailable")
    policies = list(spec["policies"] if policies is None else policies)
    budgets = list(spec["budgets"] if budgets is None else budgets)
    if not set(policies) <= set(spec["policies"]) or not set(budgets) <= set(spec["budgets"]):
        raise ValueError("Requested cells are outside the frozen design")
    cells = []
    for policy in policies:
        for seed in spec["seeds_by_policy"][policy]:
            rng = np.random.default_rng(np.random.SeedSequence([spec["design_seed"], int(subject.participant), seed]))
            per_class = {c: rng.permutation(pool[labels[pool] == c]) for c in classes}
            blind_rng = np.random.default_rng(np.random.SeedSequence([spec["design_seed"], int(subject.participant), seed, 911]))
            blind_rows = blind_rng.permutation(pool)
            for budget in budgets:
                if policy == "chronological":
                    calibration = pool[:16 * budget]
                    unlabelled = calibration.copy()
                else:
                    calibration = np.sort(np.concatenate([per_class[c][:budget] for c in classes]))
                    unlabelled = np.sort(blind_rows[:16 * budget])
                observed, n = np.unique(labels[calibration], return_counts=True)
                if not np.array_equal(observed, classes) or not np.all(n == budget):
                    raise ValueError("Calibration coverage does not match the permitted budget")
                cells.append({
                    "policy": policy, "budget": int(budget), "seed": int(seed),
                    "calibration_indices": calibration.tolist(), "unlabelled_indices": unlabelled.tolist(),
                    "calibration_hash": rows_digest(subject, calibration),
                    "unlabelled_hash": rows_digest(subject, unlabelled),
                    "n_calibration": len(calibration),
                    "calibration_acquisition": (
                        "first_complete_mini_blocks" if policy == "chronological"
                        else "nested_retrospective_class_balanced_draw"
                    ),
                })
    return {
        "participant": int(subject.participant), "classes": [int(c) for c in classes],
        "non_test_indices": pool.tolist(), "evaluation_indices": evaluation.tolist(),
        "evaluation_hash": rows_digest(subject, evaluation), "cells": cells,
        "group_kind": subject.group_kind, "chronology_status": spec["chronology_status"],
        "n_training": len(pool), "n_evaluation": len(evaluation), "input_sha256": subject.sha256,
    }


def cell_identity(record):
    return tuple(record[k] for k in ("panel", "target", "policy", "endpoint", "budget", "seed", "method"))


def expected_cells(spec, manifests, endpoint_targets, *, stage="classical", policies=None, budgets=None):
    """Explicit, independently generated grid: a wholly missing seed cannot look complete."""
    policies = list(spec["policies"] if policies is None else policies)
    budgets = list(spec["budgets"] if budgets is None else budgets)
    result = []
    for panel_name, panel in spec["panels"].items():
        for target in panel["targets"]:
            for endpoint, eligible in endpoint_targets.items():
                if target not in eligible:
                    continue
                base = {"panel": panel_name, "target": target, "endpoint": endpoint}
                if stage == "classical":
                    for policy in policies:
                        for method, budget in (
                            ("source_only", 0), ("full_target_logistic", 36), ("full_target_lda", 36),
                        ):
                            result.append(dict(base, policy=policy, budget=budget, seed=0, method=method))
                    for cell in manifests[target]["cells"]:
                        if cell["policy"] in policies and cell["budget"] in budgets:
                            for method in CLASSICAL_METHODS:
                                result.append(dict(base, **{k: cell[k] for k in ("policy", "budget", "seed")}, method=method))
                elif stage == "neural":
                    for policy in policies:
                        if policy in spec["neural"]["policies"]:
                            result.append(dict(base, policy=policy, budget=0, seed=0, method="neural_source_only"))
                    for cell in manifests[target]["cells"]:
                        if cell["policy"] in policies and cell["policy"] in spec["neural"]["policies"] and cell["budget"] in budgets and cell["budget"] in spec["neural"]["budgets"]:
                            for method in ("p3_finetune", "neural_target_only"):
                                result.append(dict(base, **{k: cell[k] for k in ("policy", "budget", "seed")}, method=method))
                else:
                    raise ValueError("Unknown stage")
    identities = [cell_identity(cell) for cell in result]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate expected cells")
    return result
