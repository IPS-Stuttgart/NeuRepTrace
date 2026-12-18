"""Checks against hand-computed log scores and the actual evidence CLI."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from neureptrace import cli
from neureptrace.evidence import analyze_evidence, main
from neureptrace.evidence_scores import score_evidence
from neureptrace.observations import ProbabilityObservationTable

CLASSES = ["LI", "LM", "RI", "RM"]
GROUPS = dict(zip(CLASSES, ["L", "L", "R", "R"], strict=True))
WINDOWS = [("early", -0.2, 0), ("late", 0, 0.2)]
PLAN = dict(windows=WINDOWS, contrasts=[("late", "early")], class_groups=GROUPS)


def forecasts():
    # Hand-only information early. Both hand and finger information late.
    rows = []
    for subject, n in [("001", 4), ("NA", 12)]:
        y = np.arange(n) % 4
        for t in (-0.1, 0.1):
            p = np.where((y[:, None] // 2) == (np.arange(4) // 2), 0.4, 0.1)
            if t > 0:
                p[np.arange(n), y] += 0.2
                p[np.arange(n), y ^ 1] -= 0.2
            table = ProbabilityObservationTable.from_decoded_fold(
                probabilities=p,
                predictions=p.argmax(axis=1),
                test_labels=y,
                class_names=CLASSES,
                test_indices=np.arange(n),
                subject=subject,
                fold=0,
                split_id="within:participant:run",
                decoder="model",
                backend="sklearn",
                emission_mode="uncalibrated",
                time=t,
                window_start=t - 0.1,
                window_stop=t + 0.1,
                seed=13,
                model_hash=f"{subject}-{t}",
                preprocessing_hash="preprocess",
            )
            rows.append(table.frame)
    return pd.concat(rows, ignore_index=True)


def test_partition_additive_and_paired_dynamics():
    frame = forecasts().sample(frac=1, random_state=7)
    scores = score_evidence(frame, **PLAN)
    early, late = np.log2(0.4 / 0.25), np.log2(0.6 / 0.25)
    expected = [early, late, late - early, early, early, 0, 0, late - early, late - early]
    np.testing.assert_allclose(scores.effects, [expected, expected], atol=1e-14)
    assert scores.audit["class_counts"] == [4] * 4
    assert scores.audit["trials_per_subject"] == {"001": 4, "NA": 12}
    assert scores.endpoints.kind.tolist() == ["window", "window", "contrast"] * 3
    trace = scores.timecourse
    np.testing.assert_allclose(trace.total, trace.between + trace.within)
    np.testing.assert_allclose(trace.loc[trace.time > 0, "brier_gain"], 0.75 - (0.4**2 + 0.2**2 + 2 * 0.1**2))


def test_imbalance_is_not_incremental_evidence():
    # All forecasts agree with the task prior. Label frequencies alone beat uniform.
    frame = forecasts().drop(columns=["predicted_label", "probability_true_class", "confidence"])
    frame = frame[frame.true_label == 0].copy()
    prior = [0.7, 0.1, 0.1, 0.1]
    frame[[f"prob_class_{i}" for i in range(4)]] = prior
    uniform = analyze_evidence(frame)
    np.testing.assert_allclose(uniform.endpoints.mean_effect, np.log2(0.7 / 0.25))
    assert uniform.endpoints.p_fwer.isna().all()
    for scores in (
        score_evidence(frame, prior=prior),
        score_evidence(frame, reference=frame.iloc[::-1]),
        score_evidence(pd.concat([frame, frame.assign(decoder="task")]), reference_decoder="task"),
    ):
        np.testing.assert_allclose(scores.effects, 0)
        assert scores.effects.shape == (2, 2)


@pytest.mark.parametrize("name", ["feature_preprocessor", "label_column", "task", "normalization", "protocol", "shots", "calibration"])
def test_refit_requires_same_settings_across_entire_draw(name):
    observed = forecasts().assign(**{name: "original"})
    for changed in [observed.assign(**{name: "changed"}), observed.drop(columns=name)]:
        with pytest.raises(ValueError, match="analysis settings"):
            analyze_evidence(observed, method="refit", refits=[changed], n_permutations=1)


def test_refit_checks_reference_settings_and_allows_new_fit_hashes():
    model = forecasts().assign(feature_preprocessor="pca")
    comparator = forecasts().assign(decoder="task", feature_preprocessor="none")
    frame = pd.concat([model, comparator], ignore_index=True)
    options = dict(method="refit", reference_decoder="task", n_permutations=1)
    changed = pd.concat([model, comparator.assign(feature_preprocessor="pca")], ignore_index=True)
    with pytest.raises(ValueError, match="comparator analysis settings"):
        analyze_evidence(frame, refits=[changed], **options)

    refit = frame.assign(model_hash="updated", preprocessing_hash="updated")
    result = analyze_evidence(frame, refits=[refit], **options)
    design = result.manifest["design"]
    assert design["conditions"][0]["settings"]["feature_preprocessor"] == "pca"
    assert design["reference"]["settings"]["feature_preprocessor"] == "none"


def test_subject_weighting_and_joint_family():
    frame = forecasts()
    ref = frame.copy()
    # Gain for one participant only. A trial-weighted estimate would be half as large.
    ref = ref.drop(columns=["predicted_label", "probability_true_class", "confidence"])
    ref.loc[ref.subject == "001", [f"prob_class_{i}" for i in range(4)]] = 0.25
    both = pd.concat([frame.assign(mode="linear"), frame.assign(mode="finetune")])
    result = analyze_evidence(both, reference=ref, method="sign_flip", n_bootstrap=100, **PLAN, include_times=True)
    assert result.manifest["inference"]["n_endpoints"] == 30
    assert result.manifest["inference"]["n_permutations"] == 4
    assert set(result.endpoints["mode"]) == {"linear", "finetune"}
    first = result.endpoints.iloc[0]
    assert first.mean_effect == pytest.approx(np.log2(1.6) / 2)
    assert first.omit_one_min == pytest.approx(0)
    assert first.omit_one_max == pytest.approx(np.log2(1.6))
    assert first.n_positive == 1
    assert (result.endpoints.p_fwer >= result.endpoints.p_raw).all()
    assert result.endpoints.simultaneous_low.notna().all()


def test_probability_floor_preserves_penalty_and_normalizes():
    frame = forecasts().drop(columns=["predicted_label", "probability_true_class", "confidence"])
    frame[[f"prob_class_{i}" for i in range(4)]] = [0.0, 0.0, 0.0, 1]
    scored = score_evidence(frame, floor=0.01)
    expected = 0.75 * np.log2(0.01 / 1.03 * 4) + 0.25 * np.log2(1 / 1.03 * 4)
    np.testing.assert_allclose(scored.effects, expected)
    assert scored.audit["conditions"][0]["clipped"] == 3 * len(frame)


@pytest.mark.parametrize("split", ["loso:participant", "p1:subject", "p2-full:p:r", "p3:participant:run:k2"])
def test_dependent_designs_need_other_inference(split):
    frame = forecasts()
    shared = frame.assign(split_id=split)
    with pytest.raises(ValueError, match="Shared training"):
        analyze_evidence(shared, method="sign_flip")
    with pytest.raises(ValueError, match="Shared training"):
        analyze_evidence(frame, reference=shared, n_bootstrap=10)
    result = analyze_evidence(shared, method="refit", refits=iter([shared, shared]), n_permutations=2)
    assert result.manifest["inference"]["p_omnibus"] == 1


@pytest.mark.parametrize(
    "column,value,match",
    [
        ("subject", "", "subject"),
        ("sample_index", "", "sample_index"),
        ("fold", 1, "fold"),
        ("train_time", -0.5, "training times"),
        ("class_0", "X", "mapping"),
        ("true_class", "LM", "true_class"),
        ("true_label", 99, "true_label"),
        ("model_hash", "other", "hashes"),
        ("window_start", -0.3, "support"),
        ("prob_class_0", np.nan, "probab|Probab"),
        ("prob_class_1", -1.0, "probab|Probab"),
    ],
)
def test_inconsistent_or_unusable_observations(column, value, match):
    frame = forecasts()
    if column == "class_0":
        frame = frame.drop(columns=["true_class", "predicted_class"])
    if column == "sample_index":
        frame[column] = frame[column].astype(str)
    frame.loc[0, column] = value
    with pytest.raises(ValueError, match=match):
        score_evidence(frame)


def test_no_pseudoreplication_or_partial_pairing():
    frame = forecasts()
    with pytest.raises(ValueError, match="Duplicate"):
        score_evidence(pd.concat([frame, frame.assign(fold=1)]))
    with pytest.raises(ValueError, match="grid"):
        score_evidence(frame.iloc[1:])
    with pytest.raises(ValueError, match="match"):
        score_evidence(frame, reference=frame.assign(fold=1))
    with pytest.raises(ValueError, match="class order"):
        score_evidence(frame, reference=frame.drop(columns=["true_class", "predicted_class"]).assign(class_0="other"))
    with pytest.raises(ValueError, match="reference condition"):
        score_evidence(frame, reference=pd.concat([frame, frame.assign(mode="other")]))
    with pytest.raises(ValueError, match="design"):
        analyze_evidence(frame, method="refit", refits=[frame.assign(decoder="new")], n_permutations=1)
    for other in (frame.assign(fold=1), frame.assign(sample_index=frame.sample_index + 1)):
        with pytest.raises(ValueError, match="trial identities"):
            analyze_evidence(frame, method="refit", refits=[other], n_permutations=1)
    with pytest.raises(ValueError, match="Mixed analysis settings"):
        score_evidence(frame.assign(feature_preprocessor=np.where(frame.subject == "001", "pca", "none")))
    with pytest.raises(ValueError, match="comparators"):
        analyze_evidence(frame, reference=frame, method="refit", refits=[frame], n_permutations=1)


@pytest.mark.parametrize(
    "options",
    [
        dict(class_groups={"LI": "left"}),
        dict(class_groups={name: name for name in CLASSES}),
        dict(prior=[0.3] * 4),
        dict(prior=[0.5] * 2),
        dict(floor=0),
        dict(windows=[("only_centers", -0.15, -0.05)]),
        dict(windows=[*WINDOWS, WINDOWS[0]]),
        dict(windows=WINDOWS, contrasts=[("late", "other")]),
        dict(windows=WINDOWS, contrasts=[("late", "late")]),
    ],
)
def test_invalid_design(options):
    with pytest.raises(ValueError):
        score_evidence(forecasts(), **options)


def test_cli_matched_export(tmp_path):
    path = tmp_path / "predictions.csv"
    out = tmp_path / "out"
    forecasts().to_csv(path, index=False)
    assert (
        cli.main(
            [
                "evidence",
                "--observations",
                str(path),
                "--output-dir",
                str(out),
                "--plot",
                "--reference-csv",
                str(path),
                "--window",
                "early",
                "-0.2",
                "0",
                "--window",
                "late",
                "0",
                "0.2",
                "--contrast",
                "late",
                "early",
                "--class-groups",
                json.dumps(GROUPS),
                "--method",
                "sign_flip",
            ]
        )
        == 0
    )
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["observations"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest["design"]["class_groups"] == GROUPS
    assert manifest["inference"]["p_omnibus"] == 1
    assert len(pd.read_csv(out / "endpoints.csv")) == 9
    assert len(pd.read_csv(out / "timecourse.csv")) == 4
    effects = pd.read_csv(out / "subject_effects.csv", keep_default_na=False)
    assert set(effects.subject) == {"001", "NA"}
    assert len(effects) == 18
    assert "sign symmetry" in (out / "report.md").read_text(encoding="utf-8")
    assert (out / "timecourse-1.png").read_bytes().startswith(b"\x89PNG")


def test_real_logistic_refits_from_config(tmp_path):
    import mne

    meta = pd.DataFrame({"subject": np.repeat(["a", "b"], 8), "label": ["L", "R"] * 8, "run": np.tile([1, 1, 1, 1, 2, 2, 2, 2], 2)})
    data = np.random.default_rng(2).normal(size=(16, 1, 16))
    data[:, 0, 8:] += 10 * (meta.label == "L").to_numpy()[:, None]
    mne.EpochsArray(data, mne.create_info(["Cz"], 100, "eeg"), metadata=meta, verbose=False).save(tmp_path / "test-epo.fif", verbose=False)
    config = tmp_path / "test.yml"
    config.write_text("dataset: {type: mne_epochs, epochs: test-epo.fif}\ndecoding: {label_column: label}\nneural: {models: [logistic], protocol: loso, window_ms: 80}\n")
    out = tmp_path / "result"
    assert main(["--refit-config", str(config), "--output-dir", str(out), "--block-column", "run", "--permutations", "3"]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["refit"]["block_columns"] == ["subject", "run"]
    assert len(manifest["refit"]["permutation_label_hashes"]) == 3
    assert manifest["inference"]["p_floor"] == 0.25
    assert (out / "observations.csv").exists()
    assert "cannot resolve" in (out / "report.md").read_text()
    assert pd.read_csv(out / "endpoints.csv").mean_effect.iloc[-1] > 0.5
