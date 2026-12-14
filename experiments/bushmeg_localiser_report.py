"""Conditional participant-level reporting for the fixed-donor localiser study.

An explicit plan prevents partial results from masquerading as a complete grid.
Seeds are averaged within recipients; donor panels and endpoints stay separate.
The 2/5/10-point margins are descriptive sensitivity thresholds, not approved
noninferiority or equivalence criteria.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from pathlib import Path

import numpy as np

CELL_FIELDS = ("panel", "target", "policy", "budget", "seed", "method", "endpoint")
GROUP_FIELDS = ("panel", "policy", "endpoint", "method", "budget")
REQUIRED_FIELDS = (*CELL_FIELDS, "donors", "balanced_accuracy", "log_loss", "n_calibration", "n_evaluation", "calibration_hash", "evaluation_hash", "fit_signature")
MARGINS_PP = (2.0, 5.0, 10.0)
ROLES = {"transfer", "target_only", "full_reference", "source_only", "unlabelled_control"}
KNOWN_ROLES = {
    "target_logistic": "target_only", "target_lda": "target_only", "target_span": "target_only",
    "full_target_logistic": "full_reference", "full_target_lda": "full_reference",
    "source_only": "source_only", "unlabelled_whitening": "unlabelled_control",
    "pooled_equal": "transfer", "aligned_source": "transfer", "p3_finetune": "transfer",
    "neural_source_only": "source_only", "neural_target_only": "target_only",
}
CURVE_COLUMNS = (*GROUP_FIELDS, "donors", "role", "n_participants", "n_records", "n_seeds_per_participant", "balanced_accuracy", "ci_low", "ci_high", "log_loss", "n_log_loss_participants", "log_loss_ci_low", "log_loss_ci_high", "n_calibration", "n_evaluation_min", "n_evaluation_max")
PARTICIPANT_COLUMNS = (*GROUP_FIELDS, "target", "donors", "role", "n_seeds", "balanced_accuracy", "log_loss", "n_log_loss_seeds", "n_calibration", "n_evaluation", "evaluation_hash")
CONTRAST_COLUMNS = (*GROUP_FIELDS, "reference", "reference_budget", "comparison", "n_participants", "delta_pp", "ci_low_pp", "ci_high_pp", "delta_log_loss", "n_log_loss_pairs", "log_loss_ci_low", "log_loss_ci_high", "wins", "ties", "losses")
EFFECT_COLUMNS = (*GROUP_FIELDS, "target", "reference", "reference_budget", "comparison", "balanced_accuracy", "reference_balanced_accuracy", "delta_pp", "delta_log_loss", "n_evaluation", "evaluation_hash")
SENSITIVITY_COLUMNS = (*GROUP_FIELDS, "reference", "reference_budget", "n_participants", "margin_pp", "delta_pp", "ci_low_pp", "ci_high_pp", "descriptive_status", "margin_author_approved")
SAVINGS_COLUMNS = (*GROUP_FIELDS, "reference", "n_participants", "balanced_accuracy", "observed_baseline_budgets", "equivalent_budget_lower", "equivalent_budget_upper", "saving_lower", "saving_upper", "status", "baseline_curve_monotone")
COST_COLUMNS = ("panel", "budget", "scenario", "n_donors", "n_recipients", "n_stimuli", "donor_trials_per_stimulus", "reference_training_trials_per_stimulus", "evaluation_trials_per_stimulus", "nominal_full_localiser_trials_per_stimulus", "donor_trials_counted", "recipient_calibration_trials", "baseline_trials", "proposed_trials", "nominal_fraction_saved", "additional_recipient_evaluation_trials", "proposed_plus_evaluation_trials", "retrospective_full_reference_acquisition_trials", "interpretation")


class IncompleteGridError(ValueError):
    """A valid checkpoint is missing declared cells; it cannot yield statistics."""

    def __init__(self, rows, plan, missing):
        super().__init__(f"Incomplete experiment grid: missing {len(missing)} of {len(plan['expected'])} planned records")
        self.rows, self.plan, self.missing = rows, plan, missing


def _integer(value, minimum=0):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= minimum


def _number(value, minimum=0.0, maximum=math.inf):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) and minimum <= value <= maximum


def _name(value, what):
    if not isinstance(value, str) or not value.strip() or any(ord(char) < 32 for char in value):
        raise ValueError(f"Invalid {what}")
    return value


def _identifier(value):
    return str(value) if _integer(value, 1) else _name(value, "participant identifier")


def _unique(values, what):
    if not isinstance(values, (list, tuple)) or not values or len(set(values)) != len(values):
        raise ValueError(f"Expected a nonempty unique {what} list")
    return tuple(values)


def normalise_plan(plan):
    """Validate metadata and enumerate expected cells without using score rows.

    The preferred plan has panels, policies, endpoints, method_specs (roles),
    and expected_cells (a list of dictionaries with CELL_FIELDS). Alternatively
    method_specs may supply budgets and seeds_by_policy for a rectangular grid.
    Cue eligibility can differ from passive eligibility, but each endpoint's
    declared recipient cohort must be identical across its methods and budgets.
    """
    if not isinstance(plan, Mapping) or not isinstance(plan.get("panels"), Mapping) or not plan["panels"]:
        raise ValueError("An explicit nonempty panel plan is required")
    result = dict(plan)
    panels = {}
    for panel, spec in plan["panels"].items():
        _name(panel, "panel")
        if not isinstance(spec, Mapping):
            raise ValueError("Invalid panel specification")
        donors = _unique([_identifier(x) for x in spec.get("donors", [])], "donor")
        targets = _unique([_identifier(x) for x in spec.get("targets", [])], "recipient")
        if set(donors).intersection(targets):
            raise ValueError("A donor cannot also be a recipient in the same panel")
        panels[panel] = {"donors": donors, "targets": targets}
    result["panels"] = panels
    result["policies"] = _unique(plan.get("policies", []), "policy")
    result["endpoints"] = _unique(plan.get("endpoints", []), "endpoint")
    if not set(result["policies"]).issubset({"chronological", "random"}):
        raise ValueError("Unknown calibration policy")
    if not set(result["endpoints"]).issubset({"passive", "cue"}):
        raise ValueError("Unknown endpoint")
    for field, default in (("n_stimuli", 16), ("donor_trials_per_stimulus", 45), ("reference_budget", 36), ("evaluation_trials_per_stimulus", 9)):
        result[field] = plan.get(field, default)
        if not _integer(result[field], 1):
            raise ValueError(f"Invalid {field}")
    result["nominal_full_localiser_budget"] = plan.get("nominal_full_localiser_budget", result["reference_budget"] + result["evaluation_trials_per_stimulus"])
    if not _integer(result["nominal_full_localiser_budget"], 1):
        raise ValueError("Invalid nominal full-localiser budget")
    result["reference_method"] = plan.get("reference_method", "full_target_logistic")
    result["matched_method"] = plan.get("matched_method", "target_logistic")
    methods = plan.get("method_specs")
    if not isinstance(methods, Mapping) or not methods:
        raise ValueError("Explicit method_specs are required")
    result["method_specs"] = {}
    for method, spec in methods.items():
        _name(method, "method")
        if not isinstance(spec, Mapping):
            raise ValueError("Invalid method specification")
        role = spec.get("role", KNOWN_ROLES.get(method))
        if role is None and method.startswith("full_target_"):
            role = "full_reference"
        if role not in ROLES:
            raise ValueError(f"Specify a valid role for method {method!r}")
        result["method_specs"][method] = dict(spec, role=role)
    cells = []
    if "expected_cells" in plan:
        if not isinstance(plan["expected_cells"], list) or not plan["expected_cells"]:
            raise ValueError("expected_cells must be a nonempty list")
        for cell in plan["expected_cells"]:
            if not isinstance(cell, Mapping) or not set(CELL_FIELDS).issubset(cell):
                raise ValueError("Incomplete planned cell")
            cells.append(tuple(_identifier(cell[f]) if f == "target" else cell[f] for f in CELL_FIELDS))
    else:
        for method, spec in result["method_specs"].items():
            budgets = _unique(spec.get("budgets", []), "budget")
            policies = _unique(spec.get("policies", result["policies"]), "method policy")
            endpoints = _unique(spec.get("endpoints", result["endpoints"]), "method endpoint")
            seeds_by_policy = spec.get("seeds_by_policy", {})
            if not isinstance(seeds_by_policy, Mapping):
                raise ValueError("seeds_by_policy must be a mapping")
            for policy in policies:
                seeds = _unique(seeds_by_policy.get(policy, []), "seed")
                for panel, panel_spec in panels.items():
                    for target in panel_spec["targets"]:
                        for budget in budgets:
                            for seed in seeds:
                                for endpoint in endpoints:
                                    cells.append((panel, target, policy, budget, seed, method, endpoint))
    expected = set()
    groups = defaultdict(lambda: defaultdict(set))
    eligible = defaultdict(set)
    for key in cells:
        panel, target, policy, budget, seed, method, endpoint = key
        if panel not in panels or target not in panels[panel]["targets"] or policy not in result["policies"] or endpoint not in result["endpoints"] or method not in methods:
            raise ValueError("Unexpected planned cell")
        if not _integer(budget) or not _integer(seed):
            raise ValueError("Planned budgets and seeds must be nonnegative integers")
        role = result["method_specs"][method]["role"]
        if role in {"transfer", "target_only", "full_reference"} and not 1 <= budget <= result["reference_budget"]:
            raise ValueError("A labelled recipient budget exceeds the independent training partition")
        if role == "full_reference" and budget != result["reference_budget"]:
            raise ValueError("Full references must use reference_budget")
        if role == "source_only" and budget != 0:
            raise ValueError("Source-only budgets must be zero")
        if key in expected:
            raise ValueError("Duplicate planned cell")
        expected.add(key)
        groups[panel, policy, endpoint, method, budget][target].add(seed)
        eligible[panel, endpoint].add(target)
    for (panel, policy, endpoint, *_), targets in groups.items():
        required_targets = set(panels[panel]["targets"]) if endpoint == "passive" else eligible[panel, endpoint]
        if set(targets) != required_targets:
            raise ValueError("Planned method/budget block omits eligible recipients")
        if len({tuple(sorted(seeds)) for seeds in targets.values()}) != 1:
            raise ValueError("Planned seeds differ between recipients")
    for panel, policy, endpoint, method, budget in groups:
        if result["method_specs"][method]["role"] != "transfer":
            continue
        matched = result["method_specs"][method].get("matched_reference", result["matched_method"])
        for reference, ref_budget in ((matched, budget), (result["reference_method"], result["reference_budget"])):
            if (panel, policy, endpoint, reference, ref_budget) not in groups:
                raise ValueError(f"Transfer block lacks its planned {reference} comparison")
    result["expected"] = expected
    result["eligible"] = {key: tuple(p for p in panels[key[0]]["targets"] if p in targets) for key, targets in eligible.items()}
    result["primary_panel"] = plan.get("primary_panel", next(iter(panels)))
    result["primary_policy"] = plan.get("primary_policy", "chronological" if "chronological" in result["policies"] else result["policies"][0])
    result["primary_endpoint"] = plan.get("primary_endpoint", "passive" if "passive" in result["endpoints"] else result["endpoints"][0])
    if result["primary_panel"] not in panels or result["primary_policy"] not in result["policies"] or result["primary_endpoint"] not in result["endpoints"]:
        raise ValueError("Invalid display context")
    result["display_budget"] = plan.get("display_budget", 2)
    if not _integer(result["display_budget"], 1):
        raise ValueError("Invalid display_budget")
    return result


def validate_records(records, plan):
    """Reject partial grids or mismatched trial access before creating files."""
    plan = normalise_plan(plan)
    if not isinstance(records, (list, tuple)):
        raise ValueError("Score records must be a list")
    rows, evaluations, fits = {}, {}, {}
    grouped = defaultdict(list)
    for source in records:
        if not isinstance(source, Mapping) or not set(REQUIRED_FIELDS).issubset(source):
            raise ValueError("Incomplete score record")
        row = dict(source, target=_identifier(source["target"]))
        key = tuple(row[f] for f in CELL_FIELDS)
        if not _integer(row["budget"]) or not _integer(row["seed"]) or key not in plan["expected"]:
            raise ValueError("Unexpected experiment cell")
        if key in rows:
            raise ValueError("Duplicate experiment cell")
        panel = plan["panels"][row["panel"]]
        if not isinstance(row["donors"], (list, tuple)):
            raise ValueError("Invalid donor list")
        donors = _unique([_identifier(x) for x in row["donors"]], "record donor")
        if set(donors) != set(panel["donors"]):
            raise ValueError("Donor panel changed between records")
        if not _number(row["balanced_accuracy"], maximum=1) or (row["log_loss"] is not None and not _number(row["log_loss"])):
            raise ValueError("Invalid balanced accuracy or log loss")
        if not _integer(row["n_calibration"]) or not _integer(row["n_evaluation"], 1):
            raise ValueError("Invalid calibration or evaluation count")
        role = plan["method_specs"][row["method"]]["role"]
        if role in {"transfer", "target_only", "full_reference", "source_only"} and row["n_calibration"] != row["budget"] * plan["n_stimuli"]:
            raise ValueError("Calibration count does not equal the declared per-stimulus budget")
        for field in ("calibration_hash", "evaluation_hash", "fit_signature"):
            _name(row[field], field)
        evaluation_key = (row["panel"], row["target"], row["endpoint"])
        evaluation = row["evaluation_hash"], row["n_evaluation"]
        if evaluation_key in evaluations and evaluations[evaluation_key] != evaluation:
            raise ValueError("Evaluation hash/count mismatch within an endpoint")
        evaluations[evaluation_key] = evaluation
        fit_key = tuple(row[f] for f in CELL_FIELDS if f != "endpoint")
        fit = row["fit_signature"], row["calibration_hash"], row["n_calibration"]
        if fit_key in fits and fits[fit_key] != fit:
            raise ValueError("Fitted model or calibration differs between endpoints")
        fits[fit_key] = fit
        row["donors"], row["role"] = panel["donors"], role
        rows[key] = row
        grouped[tuple(row[f] for f in GROUP_FIELDS) + (row["target"],)].append(row)
    missing = plan["expected"].difference(rows)
    if missing:
        raise IncompleteGridError(list(rows.values()), plan, missing)
    # Equal hash weights allow multiple model seeds on each calibration subset.
    for (panel, policy, endpoint, method, budget, target), block in grouped.items():
        if block[0]["role"] != "transfer":
            continue
        matched = plan["method_specs"][method].get("matched_reference", plan["matched_method"])
        reference = grouped[panel, policy, endpoint, matched, budget, target]
        counts = Counter(row["calibration_hash"] for row in block)
        ref_counts = Counter(row["calibration_hash"] for row in reference)
        if set(counts) != set(ref_counts) or any(counts[h] * len(reference) != ref_counts[h] * len(block) for h in counts):
            raise ValueError("Matched-budget methods use different calibration subsets or weights")
    return list(rows.values()), plan


def _interval(values, draws):
    if len(values) < 2:
        return "", ""
    low, high = np.percentile(np.asarray(values, dtype=float)[draws].mean(axis=1), (2.5, 97.5))
    return float(low), float(high)


def observed_trial_savings(baseline_curve, target_accuracy, calibration_budget):
    """Bracket the first crossing on raw mean curves, without extrapolation.

    Bounds name adjacent observed budgets, not confidence bounds or a claim
    about unmeasured integer budgets. Nonmonotone curves are explicitly flagged.
    """
    if not _number(target_accuracy, maximum=1) or not _integer(calibration_budget):
        raise ValueError("Invalid requested accuracy or calibration budget")
    curve = sorted(baseline_curve)
    if not curve or any(not _integer(k, 1) or not _number(value, maximum=1) for k, value in curve) or len({k for k, _ in curve}) != len(curve):
        raise ValueError("Invalid observed baseline curve")
    budgets, values = zip(*curve, strict=True)
    monotone = all(a <= b + 1e-12 for a, b in zip(values, values[1:]))
    result = dict(equivalent_budget_lower="", equivalent_budget_upper="", saving_lower="", saving_upper="", status="", baseline_curve_monotone=monotone)
    if target_accuracy > max(values) + 1e-12:
        result["status"] = "above_observed_range"
        return result
    if target_accuracy < min(values) - 1e-12:
        result["status"] = "below_observed_range"
        return result
    crossing = next(i for i, value in enumerate(values) if value >= target_accuracy - 1e-12)
    if crossing == 0:
        result["status"] = "at_or_before_first_observed_budget"
        result["equivalent_budget_upper"] = budgets[0]
        return result
    lower, upper = budgets[crossing - 1], budgets[crossing]
    result.update(equivalent_budget_lower=lower, equivalent_budget_upper=upper, saving_lower=lower - calibration_budget,
                  saving_upper=upper - calibration_budget, status="observed_bracket" if monotone else "nonmonotone_observed_bracket")
    return result


def acquisition_costs(n_donors=5, n_recipients=18, budget=2, *, n_stimuli=16, donor_budget=45, reference_budget=36, evaluation_budget=9, nominal_budget=45):
    """Nominal future trial counts under three explicitly different scenarios."""
    for value in (n_donors, n_recipients, n_stimuli, donor_budget, reference_budget, evaluation_budget, nominal_budget):
        if not _integer(value, 1):
            raise ValueError("Acquisition counts must be positive integers")
    if not _integer(budget) or budget > reference_budget:
        raise ValueError("Invalid recipient budget")
    donors = n_donors * donor_budget * n_stimuli
    recipient_calibration = n_recipients * budget * n_stimuli
    extra_evaluation = n_recipients * evaluation_budget * n_stimuli
    actual_reference = donors + n_recipients * (reference_budget + evaluation_budget) * n_stimuli
    rows = []
    for scenario in ("all_participants", "new_donors_for_recipients", "existing_donors"):
        counted_donors = 0 if scenario == "existing_donors" else donors
        baseline = (n_donors + n_recipients if scenario == "all_participants" else n_recipients) * nominal_budget * n_stimuli
        proposed = counted_donors + recipient_calibration
        rows.append(dict(budget=budget, scenario=scenario, n_donors=n_donors, n_recipients=n_recipients, n_stimuli=n_stimuli,
                         donor_trials_per_stimulus=donor_budget, reference_training_trials_per_stimulus=reference_budget,
                         evaluation_trials_per_stimulus=evaluation_budget, nominal_full_localiser_trials_per_stimulus=nominal_budget,
                         donor_trials_counted=counted_donors, recipient_calibration_trials=recipient_calibration, baseline_trials=baseline,
                         proposed_trials=proposed, nominal_fraction_saved=1 - proposed / baseline, additional_recipient_evaluation_trials=extra_evaluation,
                         proposed_plus_evaluation_trials=proposed + extra_evaluation, retrospective_full_reference_acquisition_trials=actual_reference,
                         interpretation="Hypothetical future trial counts; acceptable performance unestablished; no measured scanner-time saving"))
    return rows


def _aggregate(rows, plan, bootstrap_draws, seed):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[f] for f in GROUP_FIELDS) + (row["target"],)].append(row)
    people, participant_rows = {}, []
    for key, block in sorted(grouped.items()):
        panel, policy, endpoint, method, budget, target = key
        losses = [r["log_loss"] for r in block if r["log_loss"] is not None]
        row = dict(zip(GROUP_FIELDS, key[:5], strict=True), target=target, donors=";".join(plan["panels"][panel]["donors"]), role=block[0]["role"], n_seeds=len(block),
                   balanced_accuracy=float(np.mean([r["balanced_accuracy"] for r in block])), log_loss=float(np.mean(losses)) if len(losses) == len(block) else "",
                   n_log_loss_seeds=len(losses), n_calibration=block[0]["n_calibration"], n_evaluation=block[0]["n_evaluation"], evaluation_hash=block[0]["evaluation_hash"])
        people[key] = row
        participant_rows.append(row)
    panel_draws = {}
    for key, targets in sorted(plan["eligible"].items()):
        panel_seed = int.from_bytes(hashlib.sha256(f"{seed}:{key[0]}:{key[1]}".encode()).digest()[:8], "little")
        panel_draws[key] = np.random.default_rng(panel_seed).integers(len(targets), size=(bootstrap_draws, len(targets)))
    curves, contrasts, effects, sensitivity = [], [], [], []
    contexts = sorted({key[:5] for key in people})
    for context in contexts:
        panel, policy, endpoint, method, budget = context
        targets = plan["eligible"][panel, endpoint]
        draws = panel_draws[panel, endpoint]
        scores = [people[context + (target,)] for target in targets]
        ba = np.array([s["balanced_accuracy"] for s in scores])
        losses = [s["log_loss"] for s in scores if s["log_loss"] != ""]
        low, high = _interval(ba, draws)
        loss_low, loss_high = _interval(losses, draws) if len(losses) == len(targets) else ("", "")
        row = dict(zip(GROUP_FIELDS, context, strict=True), donors=scores[0]["donors"], role=scores[0]["role"], n_participants=len(targets),
                   n_records=sum(s["n_seeds"] for s in scores), n_seeds_per_participant=scores[0]["n_seeds"], balanced_accuracy=float(ba.mean()), ci_low=low, ci_high=high,
                   log_loss=float(np.mean(losses)) if len(losses) == len(targets) else "", n_log_loss_participants=len(losses), log_loss_ci_low=loss_low,
                   log_loss_ci_high=loss_high, n_calibration=scores[0]["n_calibration"], n_evaluation_min=min(s["n_evaluation"] for s in scores),
                   n_evaluation_max=max(s["n_evaluation"] for s in scores))
        curves.append(row)
        references = []
        if row["role"] == "transfer":
            matched = plan["method_specs"][method].get("matched_reference", plan["matched_method"])
            references.append(("matched_target", matched, budget))
        if row["role"] != "full_reference":
            references.append(("full_target", plan["reference_method"], plan["reference_budget"]))
        for comparison, reference, ref_budget in references:
            ref_context = (panel, policy, endpoint, reference, ref_budget)
            if ref_context + (targets[0],) not in people:
                continue
            ref_scores = [people[ref_context + (target,)] for target in targets]
            ref_ba = np.array([s["balanced_accuracy"] for s in ref_scores])
            delta = 100 * (ba - ref_ba)
            delta[np.abs(delta) < 1e-10] = 0.0
            delta_loss = [a["log_loss"] - b["log_loss"] if a["log_loss"] != "" and b["log_loss"] != "" else "" for a, b in zip(scores, ref_scores, strict=True)]
            available_loss = [v for v in delta_loss if v != ""]
            d_low, d_high = _interval(delta, draws)
            l_low, l_high = _interval(available_loss, draws) if len(available_loss) == len(targets) else ("", "")
            contrast = dict(zip(GROUP_FIELDS, context, strict=True), reference=reference, reference_budget=ref_budget, comparison=comparison,
                            n_participants=len(targets), delta_pp=float(delta.mean()), ci_low_pp=d_low, ci_high_pp=d_high,
                            delta_log_loss=float(np.mean(available_loss)) if len(available_loss) == len(targets) else "", n_log_loss_pairs=len(available_loss),
                            log_loss_ci_low=l_low, log_loss_ci_high=l_high, wins=int((delta > 0).sum()), ties=int((delta == 0).sum()), losses=int((delta < 0).sum()))
            contrasts.append(contrast)
            for i, target in enumerate(targets):
                effects.append(dict(zip(GROUP_FIELDS, context, strict=True), target=target, reference=reference, reference_budget=ref_budget, comparison=comparison,
                                    balanced_accuracy=float(ba[i]), reference_balanced_accuracy=float(ref_ba[i]), delta_pp=float(delta[i]),
                                    delta_log_loss=delta_loss[i], n_evaluation=scores[i]["n_evaluation"], evaluation_hash=scores[i]["evaluation_hash"]))
            if comparison == "full_target":
                for margin in MARGINS_PP:
                    if d_low == "":
                        status = "insufficient_recipients_for_interval"
                    elif d_low > -margin:
                        status = "interval_above_negative_margin"
                    elif d_high < -margin:
                        status = "interval_below_negative_margin"
                    else:
                        status = "interval_overlaps_negative_margin"
                    sensitivity.append({**{f: contrast[f] for f in GROUP_FIELDS}, "reference": reference, "reference_budget": ref_budget, "n_participants": len(targets),
                                        "margin_pp": margin, "delta_pp": contrast["delta_pp"], "ci_low_pp": d_low, "ci_high_pp": d_high,
                                        "descriptive_status": status, "margin_author_approved": False})
    savings, costs = [], []
    for row in curves:
        if row["role"] != "transfer":
            continue
        matched = plan["method_specs"][row["method"]].get("matched_reference", plan["matched_method"])
        baseline = [(r["budget"], r["balanced_accuracy"]) for r in curves if all(r[f] == row[f] for f in ("panel", "policy", "endpoint")) and r["method"] == matched]
        savings.append({**{f: row[f] for f in GROUP_FIELDS}, "reference": matched, "n_participants": row["n_participants"],
                        "balanced_accuracy": row["balanced_accuracy"], "observed_baseline_budgets": ";".join(str(k) for k, _ in sorted(baseline)),
                        **observed_trial_savings(baseline, row["balanced_accuracy"], row["budget"])})
    for panel, panel_spec in sorted(plan["panels"].items()):
        budgets = sorted({r["budget"] for r in curves if r["panel"] == panel and r["role"] == "transfer"})
        for budget in budgets:
            costs.extend(dict(panel=panel, **cost) for cost in acquisition_costs(len(panel_spec["donors"]), len(panel_spec["targets"]), budget,
                         n_stimuli=plan["n_stimuli"], donor_budget=plan["donor_trials_per_stimulus"], reference_budget=plan["reference_budget"],
                         evaluation_budget=plan["evaluation_trials_per_stimulus"], nominal_budget=plan["nominal_full_localiser_budget"]))
    return dict(curves=curves, participant_metrics=participant_rows, paired_contrasts=contrasts, participant_effects=effects,
                margin_sensitivity=sensitivity, trial_savings=savings, cost_estimates=costs)


def _markdown(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def _ci(row):
    return "not estimable" if row["ci_low_pp"] == "" else f"[{row['ci_low_pp']:+.2f}, {row['ci_high_pp']:+.2f}]"


def _write_report(path, data, plan, n_records, bootstrap_draws):
    lines = ["# Fixed-donor BUSH-MEG localiser experiment", "",
             f"Validated all {n_records:,} records against the explicit plan. No incomplete method, budget, seed, endpoint or recipient cells are included.", "",
             "## Interpretation status", "",
             "**Exploratory retrospective evaluation. The authors have not approved an acceptable-loss margin.** "
             "The 2, 5 and 10 percentage-point thresholds are descriptive sensitivity analyses only. "
             "No confirmatory noninferiority, equivalence, or budget-success claim is made. A nonsignificant difference is not evidence of equivalent performance.", "",
             f"Each passive full-reference fit uses {plan['reference_budget']} training trials per stimulus, with {plan['evaluation_trials_per_stimulus']} separate evaluation trials. "
             f"The {plan['nominal_full_localiser_budget']}-trial acquisition scenario is a prospective cost illustration; "
             f"it is not verified performance from training on {plan['nominal_full_localiser_budget']} examples.", "",
             "Calibration repetitions are averaged within recipients before every summary and paired contrast. "
             f"Intervals are descriptive 95% percentile intervals from {bootstrap_draws:,} paired recipient bootstrap draws, conditional on each fixed donor panel. "
             "Recipients have equal weight. Repeated seeds and overlapping donor panels never count as additional independent people. "
             "Single-recipient pilots have no between-recipient interval.", "",
             "Every paired comparison stays within the same endpoint, policy, panel and evaluation-trial hash. "
             "Transfer versus target-only comparisons additionally require identical weighted calibration-subset hashes. "
             "Passive and cue decoding are reported separately; the same fitted model must predict both endpoints. "
             "Cue decoding does not itself establish replay or other task-dynamics effects, and exported stimulus codes do not verify cross-person photograph identity.", "",
             "Unavailable log loss remains blank; hard-label LDA predictions are not converted into invented probabilities. "
             "Availability denominators accompany every log-loss summary; incomplete log-loss subsets are not substituted for the full recipient cohort.", "",
             "## Donor panels", "", "| Panel | Donors | Passive recipients | Cue recipients |", "| --- | --- | ---: | ---: |"]
    for panel, spec in plan["panels"].items():
        lines.append(f"| {_markdown(panel)} | {_markdown(', '.join(spec['donors']))} | {len(plan['eligible'].get((panel, 'passive'), ()))} | {len(plan['eligible'].get((panel, 'cue'), ()))} |")
    status_fields = ("chronology_status", "upstream_preprocessing_status", "photograph_identity_status", "analysis_status")
    declared_statuses = [(field, plan[field]) for field in status_fields if field in plan]
    if declared_statuses:
        lines += ["", "### Declared data limitations", ""]
        lines.extend(f"- {_markdown(field.replace('_', ' '))}: {_markdown(value)}." for field, value in declared_statuses)
    if isinstance(plan.get("primary"), Mapping):
        primary = plan["primary"]
        lines += ["", "Declared primary contrast: " + "; ".join(f"{_markdown(k)}={_markdown(v)}" for k, v in primary.items()) + ". This designation does not approve a replacement margin."]
    lines += ["", "## Recipient-level paired comparisons", "",
              "Differences below are balanced-accuracy percentage points after averaging seeds within each recipient. "
              "Positive differences favour the named method. Complete learning curves and log-loss differences are in the CSV files.", ""]
    for panel in plan["panels"]:
        for policy in plan["policies"]:
            for endpoint in plan["endpoints"]:
                selected = [r for r in data["paired_contrasts"] if (r["panel"], r["policy"], r["endpoint"]) == (panel, policy, endpoint) and r["budget"] in (1, 2)]
                if not selected:
                    continue
                lines += [f"### {_markdown(panel)} / {policy} / {endpoint}", "",
                          "| Method | Trials/stimulus | Reference | Participants | Difference pp | 95% interval | Wins / ties / losses |",
                          "| --- | ---: | --- | ---: | ---: | --- | --- |"]
                for row in selected:
                    lines.append(f"| {_markdown(row['method'])} | {row['budget']} | {_markdown(row['reference'])} ({row['reference_budget']}) | "
                                 f"{row['n_participants']} | {row['delta_pp']:+.2f} | {_ci(row)} | {row['wins']} / {row['ties']} / {row['losses']} |")
                lines.append("")
    lines += ["## Trial savings and acquisition costs", "",
              "`trial_savings.csv` brackets the first crossing of the observed target-only mean learning curve at the transfer method's mean accuracy. "
              "Only neighbouring measured budgets are used: no fitted curve, interpolation, or extrapolation is supplied. "
              "Out-of-range and nonmonotone curves have explicit statuses. These are descriptive observed-grid brackets, not uncertainty intervals or validated minimum trial requirements.", "",
              "`cost_estimates.csv` counts donors explicitly under three scenarios: all participants are part of the study, "
              "new donors are additional acquisitions solely for recipients, or an existing donor dataset is reused. "
              "These are hypothetical future trial counts, conditional on acceptable performance that has not been established. "
              "Additional recipient evaluation trials are listed separately. Running the retrospective full-reference comparison requires the full recorded data; "
              "this analysis has not measured actual scanner-time savings. Setup, breaks, rejected trials and variable trial durations are not converted into minutes.", "",
              "Chronological calibration uses the declared export-order proxy; original acquisition order must be independently verified before claiming a genuinely shortened initial localiser. "
              "Randomly sampling trials across a long recording measures limited-data performance, "
              "not necessarily an equally short acquisition. The number of usable trials may differ from the number that must be recorded.", "",
              "## Files", "",
              "- `curves.csv`: participant-weighted learning curves and intervals, with seed and recipient denominators.",
              "- `participant_metrics.csv` and `participant_effects.csv`: seed-averaged recipient scores and paired effects.",
              "- `paired_contrasts.csv`: matched-budget and full-reference differences, including log loss.",
              "- `margin_sensitivity.csv`: descriptive 2/5/10-point sensitivity; author approval remains pending.",
              "- `trial_savings.csv`: observed-curve brackets and out-of-range statuses.",
              "- `cost_estimates.csv`: nominal future acquisition scenarios, with independent evaluation costs.",
              "- `report_metadata.json`: plan/input fingerprints and statistical settings.", "",
              "Publication figures, when requested, show the declared primary panel. All panels remain separate in the numerical exports."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _figures(out, data, plan):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary = plan["primary_panel"]
    labels = {m: plan["method_specs"][m].get("label", m.replace("_", " ")) for m in plan["method_specs"]}
    methods = list(plan["method_specs"])
    colors = {m: plt.get_cmap("tab10")(i % 10) for i, m in enumerate(m for m in methods if plan["method_specs"][m]["role"] != "full_reference")}
    style = {"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42}

    def save(fig, name):
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(out / f"{name}.{suffix}", dpi=250, bbox_inches="tight")
        plt.close(fig)

    with plt.rc_context(style):
        endpoints, policies = plan["endpoints"], plan["policies"]
        fig, axes = plt.subplots(len(endpoints), len(policies), squeeze=False, figsize=(5.2 * len(policies), 3.8 * len(endpoints)), constrained_layout=True)
        all_handles = {}
        for i, endpoint in enumerate(endpoints):
            for j, policy in enumerate(policies):
                ax = axes[i, j]
                for method in methods:
                    records = sorted((r for r in data["curves"] if (r["panel"], r["endpoint"], r["policy"], r["method"]) == (primary, endpoint, policy, method)), key=lambda r: r["budget"])
                    if not records:
                        continue
                    if records[0]["role"] == "full_reference":
                        ax.axhline(100 * records[0]["balanced_accuracy"], color="0.35", linestyle="--" if method == plan["reference_method"] else ":", linewidth=1.1,
                                   label=f"{labels[method]} ({plan['reference_budget']})")
                        continue
                    x = np.array([r["budget"] for r in records])
                    y = np.array([100 * r["balanced_accuracy"] for r in records])
                    ax.plot(x, y, marker="o", markersize=3.3, linewidth=1.25, color=colors[method], label=labels[method])
                    if all(r["ci_low"] != "" for r in records):
                        ax.fill_between(x, [100 * r["ci_low"] for r in records], [100 * r["ci_high"] for r in records], color=colors[method], alpha=0.10, linewidth=0)
                ax.axhline(100 / plan["n_stimuli"], color="0.65", linestyle=":", linewidth=0.8, label="chance")
                ax.set(title=f"{endpoint.capitalize()} · {policy}", xlabel="Recipient trials per stimulus", ylabel="Balanced accuracy (%)", ylim=(0, 100))
                ax.grid(axis="y", alpha=0.18)
                handles, legend_labels = ax.get_legend_handles_labels()
                all_handles.update(zip(legend_labels, handles, strict=True))
        if all_handles:
            fig.legend(list(all_handles.values()), list(all_handles), loc="outside lower center", ncol=min(4, len(all_handles)), frameon=False)
        fig.suptitle(f"Fixed donor panel: {primary}\nSeeds averaged within recipients; descriptive recipient bootstrap intervals", fontsize=11)
        save(fig, "learning_curves")

        context = (primary, plan["primary_policy"], plan["primary_endpoint"], plan["display_budget"])
        selected = [r for r in data["paired_contrasts"] if (r["panel"], r["policy"], r["endpoint"], r["budget"]) == context and plan["method_specs"][r["method"]]["role"] == "transfer"]
        display_methods = [m for m in methods if any(r["method"] == m for r in selected)]
        fig, axes = plt.subplots(1, 2, figsize=(11, max(3.2, 0.55 * len(display_methods) + 1.8)), sharey=True, constrained_layout=True)
        for ax, comparison, title in zip(axes, ("matched_target", "full_target"), ("Donor benefit at the same calibration budget", "Difference from the full target reference"), strict=True):
            for position, method in enumerate(display_methods):
                row = next((r for r in selected if r["method"] == method and r["comparison"] == comparison), None)
                if row is None:
                    continue
                person = [r for r in data["participant_effects"] if (r["panel"], r["policy"], r["endpoint"], r["budget"]) == context and r["method"] == method and r["comparison"] == comparison]
                offsets = np.linspace(-0.15, 0.15, len(person))
                ax.scatter([r["delta_pp"] for r in person], position + offsets, color=colors[method], s=15, alpha=0.5, linewidths=0)
                if row["ci_low_pp"] != "":
                    ax.plot([row["ci_low_pp"], row["ci_high_pp"]], [position, position], color="black", linewidth=1.8)
                ax.scatter([row["delta_pp"]], [position], color="black", marker="D", s=24, zorder=4)
            ax.axvline(0, color="0.4", linewidth=0.8)
            if comparison == "full_target":
                for margin in MARGINS_PP:
                    ax.axvline(-margin, color="0.7", linewidth=0.7, linestyle=":")
            ax.set(title=title, xlabel="Balanced-accuracy difference (percentage points)")
            ax.grid(axis="x", alpha=0.15)
            ax.set_yticks(range(len(display_methods)), [labels[m] for m in display_methods])
            ax.set_ylim(-0.5, max(0.5, len(display_methods) - 0.5))
        if not selected:
            for ax in axes:
                ax.text(0.5, 0.5, "No transfer comparison at this display budget", transform=ax.transAxes, ha="center")
        fig.suptitle(f"{context[0]} · {context[1]} · {context[2]} · {context[3]} trials/stimulus\nPoints: recipients; diamonds: mean with descriptive 95% interval. Dotted margins are unapproved sensitivity values.", fontsize=10)
        save(fig, "paired_participant_effects")

        costs = [r for r in data["cost_estimates"] if r["panel"] == primary and r["budget"] in (1, 2)]
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True)
        scenarios = (("all_participants", "All participants in the study"), ("new_donors_for_recipients", "Donors acquired for the recipients"), ("existing_donors", "Existing donor data reused"))
        for ax, (scenario, title) in zip(axes, scenarios, strict=True):
            records = sorted((r for r in costs if r["scenario"] == scenario), key=lambda r: r["budget"])
            if not records:
                ax.text(0.5, 0.5, "No 1/2-trial budgets planned", transform=ax.transAxes, ha="center")
                ax.set_title(title)
                continue
            baseline = records[0]["baseline_trials"] / plan["n_stimuli"]
            x = np.arange(len(records) + 1)
            ax.bar(x[0], baseline, color="0.65", label="Full-localiser comparator")
            for position, row in enumerate(records, 1):
                donor = row["donor_trials_counted"] / plan["n_stimuli"]
                recipient = row["recipient_calibration_trials"] / plan["n_stimuli"]
                ax.bar(position, donor, color="#32618a", label="Donors" if position == 1 else None)
                ax.bar(position, recipient, bottom=donor, color="#d58b39", label="Recipient calibration" if position == 1 else None)
                fraction = row["nominal_fraction_saved"]
                annotation = f"{100 * abs(fraction):.1f}% {'fewer' if fraction >= 0 else 'more'}"
                ax.annotate(annotation, (position, donor + recipient), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8)
            ax.set_xticks(x, [f"Full ({plan['nominal_full_localiser_budget']})", *[f"k = {r['budget']}" for r in records]])
            ax.set(title=title, ylabel="Total acquired trials per stimulus")
            ax.set_ylim(0, max(baseline, *(r["proposed_trials"] / plan["n_stimuli"] for r in records)) * 1.18)
            ax.grid(axis="y", alpha=0.15)
        handles, legend_labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, legend_labels, loc="outside lower center", ncol=3, frameon=False)
        fig.suptitle("Nominal future acquisition scenarios, conditional on acceptable decoding\nEvaluation recordings cost extra; retrospective full-reference validation used the full acquisition.", fontsize=10)
        save(fig, "acquisition_costs")


def _write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _partial_report(error, out_dir, original_plan):
    metadata = dict(status="incomplete", saved_records=len(error.rows), validated_records=len(error.rows), planned_records=len(error.plan["expected"]),
                    missing_records=len(error.missing), statistics_emitted=False, margin_author_approved=False, plan_sha256=_fingerprint(original_plan))
    completeness = dict(metadata, missing_cells=[dict(zip(CELL_FIELDS, key, strict=True)) for key in sorted(error.missing)])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Do not let an old complete report remain beside a new incomplete status.
    names = [f"{name}.csv" for name in ("curves", "participant_metrics", "paired_contrasts", "participant_effects", "margin_sensitivity", "trial_savings", "cost_estimates")]
    names += [f"{name}.{suffix}" for name in ("learning_curves", "paired_participant_effects", "acquisition_costs") for suffix in ("png", "pdf", "svg")]
    for name in names:
        (out / name).unlink(missing_ok=True)
    (out / "completeness.json").write_text(json.dumps(completeness, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "report_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "REPORT.md").write_text(
        "# Fixed-donor localiser experiment: incomplete\n\n"
        f"Validated {len(error.rows):,} of {len(error.plan['expected']):,} planned records; {len(error.missing):,} remain missing.\n\n"
        "No statistical summaries, paired effects, learning curves or performance claims are emitted from this partial grid. "
        "The missing cells are listed in `completeness.json`. Runner checkpoints are preserved. "
        "The acceptable-loss margin remains unapproved.\n", encoding="utf-8")
    return metadata


def report(records, out_dir, *, plan, bootstrap_draws=10_000, seed=20261214, make_figures=True, allow_incomplete=False):
    """Write a complete planned grid's report, preserving runner checkpoints.

    Validation and calculations finish before creating output. Rendering uses a
    temporary directory; unrelated files already in out_dir remain untouched.
    """
    if not _integer(bootstrap_draws, 100) or not _integer(seed):
        raise ValueError("Use at least 100 bootstrap draws and a nonnegative seed")
    try:
        rows, checked_plan = validate_records(records, plan)
    except IncompleteGridError as error:
        if not allow_incomplete:
            raise
        return _partial_report(error, out_dir, plan)
    data = _aggregate(rows, checked_plan, bootstrap_draws, seed)
    columns = dict(curves=CURVE_COLUMNS, participant_metrics=PARTICIPANT_COLUMNS, paired_contrasts=CONTRAST_COLUMNS,
                   participant_effects=EFFECT_COLUMNS, margin_sensitivity=SENSITIVITY_COLUMNS, trial_savings=SAVINGS_COLUMNS, cost_estimates=COST_COLUMNS)
    canonical = [{f: row[f] for f in REQUIRED_FIELDS} for row in sorted(rows, key=lambda row: tuple(row[f] for f in CELL_FIELDS))]
    metadata = dict(status="complete", saved_records=len(rows), missing_records=0, statistics_emitted=True,
                    planned_records=len(checked_plan["expected"]), validated_records=len(rows), plan_sha256=_fingerprint(plan), scores_sha256=_fingerprint(canonical),
                    bootstrap_draws=bootstrap_draws, bootstrap_seed=seed, inference_unit="recipient, conditional on fixed donor panel", seed_aggregation="mean within recipient",
                    margins_pp=list(MARGINS_PP), margin_author_approved=False, interpretation="descriptive retrospective sensitivity; no confirmatory equivalence/noninferiority claim",
                    n_panels=len(checked_plan["panels"]), recipient_counts={p: len(s["targets"]) for p, s in checked_plan["panels"].items()},
                    endpoint_recipient_counts={f"{p}/{e}": len(targets) for (p, e), targets in checked_plan["eligible"].items()})
    out = Path(out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="localiser-report-", dir=out.parent) as temp:
        staging = Path(temp)
        for name, records_for_file in data.items():
            _write_csv(staging / f"{name}.csv", records_for_file, columns[name])
        _write_report(staging / "REPORT.md", data, checked_plan, len(rows), bootstrap_draws)
        (staging / "report_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (staging / "completeness.json").write_text(json.dumps(dict(metadata, missing_cells=[]), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if make_figures:
            _figures(staging, data, checked_plan)
        out.mkdir(parents=True, exist_ok=True)
        for path in staging.iterdir():
            os.replace(path, out / path.name)
    return metadata


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True, help="JSON list of scalar score records")
    parser.add_argument("--plan", type=Path, required=True, help="Explicit JSON experiment plan")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true", help="Write a completeness-only report and exit 2 for a valid partial checkpoint")
    args = parser.parse_args(argv)
    records = json.loads(args.records.read_text(encoding="utf-8"))
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    metadata = report(records, args.out, plan=plan, bootstrap_draws=args.bootstrap_draws, seed=args.seed, make_figures=not args.no_figures, allow_incomplete=args.allow_incomplete)
    print(json.dumps(metadata, sort_keys=True))
    return 0 if metadata["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
