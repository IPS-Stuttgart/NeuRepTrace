"""Exercise scientific reporting gates with deliberately inconsistent data."""

import copy
import csv
import json

import pytest

from bushmeg_localiser_report import acquisition_costs, normalise_plan, observed_trial_savings, report, validate_records


def _experiment(*, policies=("chronological", "random"), endpoints=("passive", "cue"), panels=1):
    plan = {
        "panels": {"primary": {"donors": [1, 2, 3, 4, 5], "targets": [10, 11, 12]}},
        "policies": list(policies), "endpoints": list(endpoints), "n_stimuli": 16,
        "reference_budget": 36, "evaluation_trials_per_stimulus": 9,
        "method_specs": {"target_logistic": {"role": "target_only"}, "target_lda": {"role": "target_only"},
                         "target_span": {"role": "target_only"}, "pooled_equal": {"role": "transfer"},
                         "source_only": {"role": "source_only"}, "full_target_logistic": {"role": "full_reference"}},
        "expected_cells": [],
    }
    if panels == 2:
        plan["panels"]["sensitivity"] = {"donors": [2, 3, 4, 5, 6], "targets": [10, 11, 12]}
    records = []
    for panel, panel_spec in plan["panels"].items():
        for policy in policies:
            for method in plan["method_specs"]:
                budgets = [36] if method == "full_target_logistic" else [0] if method == "source_only" else [1, 2, 4, 36]
                seeds = [0] if policy == "chronological" or method in {"full_target_logistic", "source_only"} else [0, 1]
                for budget in budgets:
                    for seed in seeds:
                        for target in panel_spec["targets"]:
                            for endpoint in endpoints:
                                cell = dict(panel=panel, target=target, policy=policy, budget=budget, seed=seed, method=method, endpoint=endpoint)
                                plan["expected_cells"].append(cell)
                                score = {0: 0.4, 1: 0.2, 2: 0.3, 4: 0.5, 36: 0.8}[budget]
                                if method == "pooled_equal":
                                    score += {1: 0.35, 2: 0.35, 4: 0.25, 36: 0.0}[budget]
                                if method in {"target_lda", "target_span"}:
                                    score += 0.01
                                score += (target - 10) * 0.03
                                if endpoint == "cue":
                                    score -= 0.1
                                if policy == "random" and method not in {"full_target_logistic", "source_only"}:
                                    score += -0.02 if seed == 0 else 0.02
                                calibration_hash = f"all-{target}" if budget == 36 else f"{policy}-{target}-{budget}-{seed}"
                                records.append(dict(cell, donors=panel_spec["donors"], balanced_accuracy=score,
                                                    log_loss=None if method == "target_lda" else 2.2 - score,
                                                    n_calibration=budget * 16, n_evaluation=144 if endpoint == "passive" else 64 + 16 * (target - 10),
                                                    calibration_hash=calibration_hash, evaluation_hash=f"evaluation-{target}-{endpoint}",
                                                    fit_signature=f"{panel}-{policy}-{method}-{budget}-{seed}-{target}"))
    return records, plan


def _read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def _select(rows, **fields):
    return [row for row in rows if all(row[field] == str(value) for field, value in fields.items())]


def _run(records, plan, out, **kwargs):
    return report(records, out, plan=plan, bootstrap_draws=1000, make_figures=False, **kwargs)


def test_seed_averaging_then_paired_recipient_effects(tmp_path):
    records, plan = _experiment()
    # Large opposing seed effects must cancel before bootstrapping recipients.
    for row in records:
        if row["method"] == "pooled_equal" and row["policy"] == "random":
            change = -0.1 if row["seed"] == 0 else 0.1
            row["balanced_accuracy"] += change
            row["log_loss"] -= change
    metadata = _run(records[::-1], plan, tmp_path)
    group = _select(_read(tmp_path / "curves.csv"), panel="primary", policy="random", endpoint="passive", method="pooled_equal", budget=2)[0]
    assert group["n_participants"] == "3"
    assert group["n_records"] == "6"
    assert group["n_seeds_per_participant"] == "2"
    assert float(group["balanced_accuracy"]) == pytest.approx(0.68)
    contrasts = _read(tmp_path / "paired_contrasts.csv")
    matched = _select(contrasts, policy="random", endpoint="passive", method="pooled_equal", budget=2, comparison="matched_target")[0]
    assert float(matched["delta_pp"]) == pytest.approx(35)
    assert float(matched["ci_low_pp"]) == pytest.approx(35)
    assert float(matched["ci_high_pp"]) == pytest.approx(35)
    assert (matched["wins"], matched["ties"], matched["losses"]) == ("3", "0", "0")
    full = _select(contrasts, policy="random", endpoint="passive", method="pooled_equal", budget=2, comparison="full_target")[0]
    assert float(full["delta_pp"]) == pytest.approx(-15)
    assert float(full["delta_log_loss"]) == pytest.approx(0.15)
    effects = _select(_read(tmp_path / "participant_effects.csv"), policy="random", endpoint="passive", method="pooled_equal", budget=2, comparison="matched_target")
    assert len(effects) == 3 and {row["target"] for row in effects} == {"10", "11", "12"}
    assert metadata["validated_records"] == metadata["planned_records"] == len(records)
    assert metadata["status"] == "complete" and metadata["margin_author_approved"] is False
    sensitivities = _read(tmp_path / "margin_sensitivity.csv")
    assert {row["margin_pp"] for row in sensitivities} == {"2.0", "5.0", "10.0"}
    assert {row["margin_author_approved"] for row in sensitivities} == {"False"}
    assert "authors have not approved" in (tmp_path / "REPORT.md").read_text()


@pytest.mark.parametrize("remove", [
    lambda r: r["budget"] == 2,
    lambda r: r["policy"] == "random" and r["seed"] == 1,
    lambda r: r["endpoint"] == "cue",
    lambda r: r["method"] == "full_target_logistic",
    lambda r: r["target"] == 12 and r["method"] == "pooled_equal" and r["budget"] == 2,
])
def test_partial_grid_rejected_even_when_whole_blocks_are_absent(tmp_path, remove):
    records, plan = _experiment()
    out = tmp_path / "invalid"
    with pytest.raises(ValueError, match="Incomplete experiment grid"):
        _run([row for row in records if not remove(row)], plan, out)
    assert not out.exists()


def test_partial_checkpoint_can_emit_completeness_without_old_statistics(tmp_path):
    records, plan = _experiment()
    _run(records, plan, tmp_path)
    (tmp_path / "runner-checkpoint.json").write_text("{}")
    result = _run(records[:-1], plan, tmp_path, allow_incomplete=True)
    assert result["status"] == "incomplete" and result["missing_records"] == 1
    assert result["statistics_emitted"] is False
    assert not list(tmp_path.glob("*.csv"))
    assert (tmp_path / "runner-checkpoint.json").exists()
    assert len(json.loads((tmp_path / "completeness.json").read_text())["missing_cells"]) == 1


def test_endpoint_specific_pairing_and_declared_cue_eligibility(tmp_path):
    records, plan = _experiment()
    plan["expected_cells"] = [c for c in plan["expected_cells"] if not (c["endpoint"] == "cue" and c["target"] == 12)]
    records = [r for r in records if not (r["endpoint"] == "cue" and r["target"] == 12)]
    for row in records:
        if row["method"] == "pooled_equal" and row["endpoint"] == "cue":
            row["balanced_accuracy"] -= 0.05
    metadata = _run(records, plan, tmp_path)
    assert metadata["endpoint_recipient_counts"] == {"primary/passive": 3, "primary/cue": 2}
    contrasts = _read(tmp_path / "paired_contrasts.csv")
    passive = _select(contrasts, policy="random", endpoint="passive", method="pooled_equal", budget=2, comparison="matched_target")[0]
    cue = _select(contrasts, policy="random", endpoint="cue", method="pooled_equal", budget=2, comparison="matched_target")[0]
    assert float(passive["delta_pp"]) == pytest.approx(35)
    assert float(cue["delta_pp"]) == pytest.approx(30)
    assert passive["n_participants"] == "3" and cue["n_participants"] == "2"


@pytest.mark.parametrize("field,value,message", [
    ("evaluation_hash", "different-trials", "Evaluation hash"),
    ("n_evaluation", 145, "Evaluation hash"),
    ("fit_signature", "refit-using-cue", "differs between endpoints"),
])
def test_evaluation_or_endpoint_refit_mismatch_is_rejected(tmp_path, field, value, message):
    records, plan = _experiment()
    next(r for r in records if r["method"] == "pooled_equal" and r["endpoint"] == "cue")[field] = value
    with pytest.raises(ValueError, match=message):
        _run(records, plan, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_mismatched_calibration_subset_cannot_be_called_paired(tmp_path):
    records, plan = _experiment()
    for row in records:
        if row["method"] == "pooled_equal" and row["policy"] == "random" and row["seed"] == 1 and row["budget"] == 2:
            row["calibration_hash"] = "different-draw"
    with pytest.raises(ValueError, match="different calibration subsets"):
        _run(records, plan, tmp_path / "invalid")


def test_null_log_loss_does_not_invent_probabilities_or_change_accuracy_cohort(tmp_path):
    records, plan = _experiment()
    _run(records, plan, tmp_path)
    lda = _select(_read(tmp_path / "curves.csv"), method="target_lda")
    assert lda and all(r["log_loss"] == r["log_loss_ci_low"] == r["log_loss_ci_high"] == "" for r in lda)
    assert all(r["n_log_loss_participants"] == "0" and r["n_participants"] == "3" for r in lda)
    contrasts = _select(_read(tmp_path / "paired_contrasts.csv"), method="target_lda")
    assert contrasts and all(r["delta_log_loss"] == "" and r["n_log_loss_pairs"] == "0" for r in contrasts)
    for row in records:
        if row["method"] == "pooled_equal" and row["target"] == 10 and row["seed"] == 1:
            row["log_loss"] = None
    _run(records, plan, tmp_path / "missing")
    group = _select(_read(tmp_path / "missing" / "curves.csv"), method="pooled_equal", policy="random", budget=2, endpoint="passive")[0]
    assert group["n_participants"] == "3" and group["n_log_loss_participants"] == "2" and group["log_loss"] == ""


def test_donor_panels_never_become_independent_recipient_replicates(tmp_path):
    records, plan = _experiment(panels=2)
    _run(records, plan, tmp_path)
    contrasts = _select(_read(tmp_path / "paired_contrasts.csv"), policy="random", endpoint="passive", method="pooled_equal", budget=2, comparison="matched_target")
    assert len(contrasts) == 2
    assert {r["panel"] for r in contrasts} == {"primary", "sensitivity"}
    assert all(r["n_participants"] == "3" for r in contrasts)
    changed = copy.deepcopy(records)
    changed[0]["donors"] = [2, 3, 4, 5, 6]
    with pytest.raises(ValueError, match="Donor panel changed"):
        validate_records(changed, plan)


def test_method_specific_neural_baseline_is_used(tmp_path):
    records, plan = _experiment(policies=("chronological",), endpoints=("passive",))
    plan["method_specs"]["pooled_equal"]["matched_reference"] = "target_span"
    for row in records:
        if row["method"] == "target_span":
            row["balanced_accuracy"] += 0.09
    _run(records, plan, tmp_path)
    contrast = _select(_read(tmp_path / "paired_contrasts.csv"), method="pooled_equal", budget=2, comparison="matched_target")[0]
    assert contrast["reference"] == "target_span" and float(contrast["delta_pp"]) == pytest.approx(25)
    savings = _select(_read(tmp_path / "trial_savings.csv"), method="pooled_equal", budget=2)[0]
    assert savings["reference"] == "target_span"


def test_observed_trial_savings_brackets_without_extrapolation():
    curve = [(1, 0.2), (2, 0.3), (4, 0.5), (36, 0.8)]
    bracket = observed_trial_savings(curve, 0.4, 2)
    assert bracket == dict(equivalent_budget_lower=2, equivalent_budget_upper=4, saving_lower=0, saving_upper=2,
                           status="observed_bracket", baseline_curve_monotone=True)
    for score, status in ((0.95, "above_observed_range"), (0.1, "below_observed_range")):
        result = observed_trial_savings(curve, score, 2)
        assert result["status"] == status
        assert all(result[field] == "" for field in ("equivalent_budget_lower", "equivalent_budget_upper", "saving_lower", "saving_upper"))
    first = observed_trial_savings(curve, 0.2, 1)
    assert first["status"] == "at_or_before_first_observed_budget" and first["saving_lower"] == first["saving_upper"] == ""
    nonmonotone = observed_trial_savings([(1, 0.2), (2, 0.5), (4, 0.4), (36, 0.8)], 0.7, 2)
    assert nonmonotone["status"] == "nonmonotone_observed_bracket" and nonmonotone["baseline_curve_monotone"] is False
    with pytest.raises(ValueError):
        observed_trial_savings([(1, 0.2), (1, 0.3)], 0.25, 1)


@pytest.mark.parametrize("budget,proposed,all_saved,additional_saved,marginal_saved", [
    (1, 243, 792 / 1035, 0.7, 44 / 45),
    (2, 261, 774 / 1035, 549 / 810, 43 / 45),
])
def test_donor_costs_and_independent_test_acquisition(budget, proposed, all_saved, additional_saved, marginal_saved):
    rows = {r["scenario"]: r for r in acquisition_costs(budget=budget, n_stimuli=1)}
    assert rows["all_participants"]["baseline_trials"] == 1035
    assert rows["all_participants"]["proposed_trials"] == proposed
    assert rows["all_participants"]["nominal_fraction_saved"] == pytest.approx(all_saved)
    assert rows["new_donors_for_recipients"]["baseline_trials"] == 810
    assert rows["new_donors_for_recipients"]["nominal_fraction_saved"] == pytest.approx(additional_saved)
    assert rows["existing_donors"]["donor_trials_counted"] == 0
    assert rows["existing_donors"]["nominal_fraction_saved"] == pytest.approx(marginal_saved)
    assert rows["all_participants"]["additional_recipient_evaluation_trials"] == 18 * 9
    assert rows["all_participants"]["proposed_plus_evaluation_trials"] == proposed + 18 * 9
    assert rows["all_participants"]["retrospective_full_reference_acquisition_trials"] == 1035
    assert rows["all_participants"]["reference_training_trials_per_stimulus"] == 36


def test_plan_cannot_use_all_45_trials_as_an_independent_training_reference():
    records, plan = _experiment()
    for cell in plan["expected_cells"]:
        if cell["method"] == "full_target_logistic":
            cell["budget"] = 45
    with pytest.raises(ValueError, match="independent training partition"):
        normalise_plan(plan)


def test_declared_plan_cannot_silently_drop_one_methods_recipient():
    records, plan = _experiment()
    plan["expected_cells"] = [c for c in plan["expected_cells"] if not (c["method"] == "pooled_equal" and c["target"] == 12 and c["endpoint"] == "cue")]
    with pytest.raises(ValueError, match="omits eligible recipients"):
        normalise_plan(plan)


def test_publication_artifacts_and_unrelated_checkpoint_preservation(tmp_path):
    records, plan = _experiment(policies=("chronological",), endpoints=("passive",))
    records[0]["private_free_text"] = "DO_NOT_EXPORT_THIS_TEXT"
    (tmp_path / "checkpoint.json").write_text("{}")
    report(records, tmp_path, plan=plan, bootstrap_draws=100)
    for name in ("learning_curves", "paired_participant_effects", "acquisition_costs"):
        assert (tmp_path / f"{name}.png").read_bytes().startswith(b"\x89PNG")
        assert (tmp_path / f"{name}.pdf").read_bytes().startswith(b"%PDF")
        assert "<svg" in (tmp_path / f"{name}.svg").read_text()
    assert (tmp_path / "checkpoint.json").read_text() == "{}"
    for path in tmp_path.iterdir():
        if path.suffix in {".md", ".csv", ".json", ".svg"}:
            assert "DO_NOT_EXPORT_THIS_TEXT" not in path.read_text()
    metadata = json.loads((tmp_path / "report_metadata.json").read_text())
    assert metadata["margin_author_approved"] is False
