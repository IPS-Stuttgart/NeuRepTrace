"""Frozen donor identities, actual trial budgets and label-blind P2 access."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from bushmeg_localiser_design import (
    BUDGETS, CLASSICAL_METHODS, PARTICIPANTS, cell_identity, donor_panel,
    expected_cells, rows_digest, study_spec, target_manifest, validate_spec,
)
from neureptrace.bushmeg_protocol_features import SubjectFeatures


def synthetic_subject(participant, *, task="main", n_blocks=45):
    """Real SubjectFeatures layout: 20 DCT coefficients by four channels."""
    rng = np.random.default_rng(7000 + int(participant) + (1000 if task == "cue" else 0))
    classes = np.arange(1, 17)
    labels = np.concatenate([rng.permutation(classes) for _ in range(n_blocks)])
    templates = np.random.default_rng(113).normal(scale=0.65, size=(16, 20, 4))
    baseline = rng.normal(scale=0.7, size=(len(labels), 4))
    dc_scale = np.tile([1.0, 0.0, 0.0, 0.0], 5)
    dct = templates[labels - 1] + rng.normal(scale=0.8, size=(len(labels), 20, 4))
    dct += dc_scale[None, :, None] * baseline[:, None, :] * 0.15
    groups = np.repeat(np.arange(5), 144) if n_blocks == 45 else None
    return SubjectFeatures(
        participant=str(participant), task=task, dct=dct.astype(np.float32), baseline=baseline.astype(np.float32),
        dc_scale=dc_scale, labels=labels, trial_ids=np.array([f"p{participant}:{task}:{i}" for i in range(len(labels))]),
        groups=groups, sampleinfo=None, channels=np.array([f"MEG{i}" for i in range(4)]),
        times=np.linspace(-0.4, 0.4, 481), sha256=f"synthetic-{participant}-{task}",
    )


def test_donor_selection_is_frozen_disjoint_and_input_order_independent():
    panel = donor_panel()
    assert panel["donors"] == [1, 9, 24, 26, 27]
    assert len(panel["targets"]) == 18
    assert not set(panel["donors"]) & set(panel["targets"])
    assert sorted(panel["donors"] + panel["targets"]) == list(PARTICIPANTS)
    assert donor_panel(participants=PARTICIPANTS[::-1]) == panel
    assert study_spec()["panels"]["primary"] == panel
    with pytest.raises(ValueError):
        donor_panel(participants=[1, 1, 2, 3])
    with pytest.raises(ValueError):
        donor_panel(participants=[1, 2, 3], n_donors=3)


def test_chronological_calibration_and_evaluation_use_disjoint_complete_blocks():
    subject = synthetic_subject(2)
    manifest = target_manifest(subject, study_spec())
    np.testing.assert_array_equal(manifest["evaluation_indices"], np.arange(576, 720))
    np.testing.assert_array_equal(manifest["non_test_indices"], np.arange(576))
    assert manifest["n_training"] == 576 and manifest["n_evaluation"] == 144
    assert "proxy" in manifest["chronology_status"]
    for cell in manifest["cells"]:
        if cell["policy"] != "chronological":
            continue
        assert cell["seed"] == 0
        np.testing.assert_array_equal(cell["calibration_indices"], np.arange(16 * cell["budget"]))
        np.testing.assert_array_equal(cell["unlabelled_indices"], cell["calibration_indices"])
        assert not set(cell["calibration_indices"]) & set(manifest["evaluation_indices"])
        _, counts = np.unique(subject.labels[cell["calibration_indices"]], return_counts=True)
        np.testing.assert_array_equal(counts, np.full(16, cell["budget"]))
        assert cell["calibration_hash"] == rows_digest(subject, cell["calibration_indices"])


def test_random_calibration_is_nested_and_p2_indices_do_not_use_labels():
    subject = synthetic_subject(2)
    first = target_manifest(subject, study_spec())
    assert target_manifest(subject, study_spec()) == first
    # Preserve the fixed experimental design while changing every class-to-row mapping.
    relabelled = subject.labels.reshape(-1, 16)[:, ::-1].copy().ravel()
    second = target_manifest(replace(subject, labels=relabelled), study_spec())
    for seed in range(5):
        selected = sorted((c for c in first["cells"] if c["policy"] == "random" and c["seed"] == seed), key=lambda c: c["budget"])
        for left, right in zip(selected, selected[1:]):
            assert set(left["calibration_indices"]) < set(right["calibration_indices"])
            assert set(left["unlabelled_indices"]) < set(right["unlabelled_indices"])
        for cell in selected:
            assert len(cell["calibration_indices"]) == len(cell["unlabelled_indices"]) == 16 * cell["budget"]
            assert max(cell["calibration_indices"]) < 576 and max(cell["unlabelled_indices"]) < 576
            _, counts = np.unique(subject.labels[cell["calibration_indices"]], return_counts=True)
            np.testing.assert_array_equal(counts, np.full(16, cell["budget"]))
            if cell["budget"] == 36:
                np.testing.assert_array_equal(cell["calibration_indices"], np.arange(576))
                np.testing.assert_array_equal(cell["unlabelled_indices"], np.arange(576))
    pairs = list(zip(first["cells"], second["cells"], strict=True))
    assert all(a["unlabelled_indices"] == b["unlabelled_indices"] for a, b in pairs)
    assert any(a["calibration_indices"] != b["calibration_indices"] for a, b in pairs if a["policy"] == "random" and a["budget"] < 36)


def test_expected_grid_counts_every_seed_and_honours_endpoint_eligibility():
    spec = study_spec()
    targets = spec["panels"]["primary"]["targets"][:2]
    manifests = {pid: target_manifest(synthetic_subject(pid), spec) for pid in targets}
    endpoints = {"passive": targets, "cue": targets[:1]}
    cells = expected_cells(spec, manifests, endpoints)
    # Three endpoint/recipient pairs; six zero/full references and 6*7*(1+5) arms each.
    assert len(cells) == 3 * (6 + len(CLASSICAL_METHODS) * len(BUDGETS) * 6) == 774
    assert len({cell_identity(c) for c in cells}) == len(cells)
    counts = Counter((c["policy"], c["seed"], c["method"]) for c in cells)
    assert counts["chronological", 0, "pooled_equal"] == 3 * 7
    for seed in range(5):
        assert counts["random", seed, "pooled_equal"] == 3 * 7
    assert not any(c["target"] == targets[1] and c["endpoint"] == "cue" for c in cells)
    neural = expected_cells(spec, manifests, endpoints, stage="neural")
    assert len(neural) == 3 * 5
    assert {c["policy"] for c in neural} == {"chronological"}
    assert {c["method"] for c in neural} == {"neural_source_only", "neural_target_only", "p3_finetune"}
    assert not {cell_identity(c) for c in cells} & {cell_identity(c) for c in neural}


@pytest.mark.parametrize("change", [
    {"budgets": [0, 1]}, {"budgets": [1, 37]}, {"budgets": [1, 1]},
    {"reference_budget": 45}, {"replacement_margin": 5},
])
def test_invalid_or_unapproved_design_is_rejected(change):
    spec = study_spec()
    spec.update(change)
    with pytest.raises(ValueError):
        validate_spec(spec)


def test_manifest_rejects_broken_block_order_and_infeasible_split():
    subject = synthetic_subject(2)
    labels = subject.labels.copy()
    # Swap unlike labels across blocks, preserving the total class counts.
    left = 0
    right = next(i for i in range(16, 32) if labels[i] != labels[left])
    labels[left], labels[right] = labels[right], labels[left]
    with pytest.raises(ValueError, match="complete sixteen-stimulus"):
        target_manifest(replace(subject, labels=labels), study_spec())
    spec = study_spec()
    spec["evaluation_group"] = 3
    with pytest.raises(ValueError, match=r"36\+9"):
        target_manifest(subject, spec)
