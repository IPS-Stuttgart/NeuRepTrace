"""Frozen five-donor/eighteen-recipient BUSH-MEG localiser experiment.

Private arrays, trial manifests and checkpoints remain in --private-dir.
--output-dir receives only anonymous scalar metrics, aggregate plots and audits.
"""
from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss

from bushmeg_localiser_design import (
    BUDGETS, cell_identity, digest,
    expected_cells, rows_digest,
)
from neureptrace.bushmeg_budget_pooling import PooledReadout
from neureptrace.bushmeg_paired_protocols import _training_rms, _write_json, fit_normalization
from neureptrace.bushmeg_protocol_controls import _fit_decoder
from neureptrace.bushmeg_protocol_features import fit_source_template, fit_whitener
from neureptrace.bushmeg_target_baselines import predict_target_baselines
from neureptrace.decoding.target_subspace import fit_target_subspace_readouts

METHOD_SPECS = {
    "source_only": {"role": "source_only"},
    "unlabelled_whitening": {"role": "unlabelled_control"},
    "target_logistic": {"role": "target_only"},
    "target_lda": {"role": "target_only"},
    "target_span": {"role": "target_only"},
    "aligned_source": {"role": "transfer", "matched_reference": "target_logistic"},
    "pooled_equal": {"role": "transfer", "matched_reference": "target_logistic"},
    "full_target_logistic": {"role": "full_reference"},
    "full_target_lda": {"role": "full_reference"},
    "neural_source_only": {"role": "source_only"},
    "neural_target_only": {"role": "target_only"},
    "p3_finetune": {"role": "transfer", "matched_reference": "neural_target_only"},
}


@dataclass
class Endpoint:
    subject: object
    rows: np.ndarray

    @property
    def membership_hash(self):
        return rows_digest(self.subject, self.rows)


@dataclass
class SourceBank:
    classes: np.ndarray
    donor_ids: tuple
    template: object
    aligned: np.ndarray
    labels: np.ndarray
    pooled: object
    common_whitener: object
    common_scale: float
    common_decoder: object


def fit_source_bank(subjects, donors, *, device="cpu"):
    """Only supplied donor objects enter any source/template fit."""
    donor_subjects = {pid: subjects[pid] for pid in donors}
    classes = np.unique(next(iter(donor_subjects.values())).labels)
    if any(not np.array_equal(np.unique(s.labels), classes) for s in donor_subjects.values()):
        raise ValueError("Donor class sets differ")
    labels = np.concatenate([s.labels for s in donor_subjects.values()])
    common_whitener = fit_whitener(np.concatenate([s.baseline for s in donor_subjects.values()]))
    common_x = np.concatenate([s.transform(common_whitener) for s in donor_subjects.values()])
    common_scale = _training_rms(common_x)
    common_decoder = _fit_decoder(common_x / common_scale, labels, classes)
    del common_x
    individual = {pid: fit_normalization(s, np.arange(len(s.labels)))[2] for pid, s in donor_subjects.items()}
    template = fit_source_template(individual, {pid: s.labels for pid, s in donor_subjects.items()})
    aligned = np.concatenate([template.aligned_by_subject[p] for p in donor_subjects])
    pooled = PooledReadout(np.concatenate(list(individual.values())), labels, classes, device=device)
    return SourceBank(classes, tuple(donors), template, aligned, labels, pooled, common_whitener, common_scale, common_decoder)


def _queries(endpoints, whitener, scale):
    arrays, slices, offset = [], {}, 0
    for name, endpoint in endpoints.items():
        features = endpoint.subject.transform(whitener, endpoint.rows) / scale
        arrays.append(features)
        slices[name] = slice(offset, offset + len(features))
        offset += len(features)
    return np.concatenate(arrays), slices


def _split_predictions(probabilities, predictions, slices):
    return {
        endpoint: {
            "probabilities": {name: p[rows] for name, p in probabilities.items()},
            "predictions": {name: p[rows] for name, p in predictions.items()},
        }
        for endpoint, rows in slices.items()
    }


def predict_source(bank, endpoints):
    features, slices = _queries(endpoints, bank.common_whitener, bank.common_scale)
    return _split_predictions({"source_only": bank.common_decoder.predict_proba(features)}, {}, slices)


def predict_reference(target, rows, endpoints, classes):
    """Independent target-only reference, identical objective to target_full below."""
    rows = np.asarray(rows, dtype=int)
    whitener, scale, train = fit_normalization(target, rows)
    train = np.asarray(train, dtype=np.float64)
    labels = target.labels[rows]
    observed, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if not np.array_equal(observed, classes):
        raise ValueError("Reference training lacks a planned class")
    center = np.stack([train[labels == c].mean(axis=0) for c in classes]).mean(axis=0)
    features, slices = _queries(endpoints, whitener, scale)
    features = np.asarray(features, dtype=np.float64)
    decoder = LogisticRegression(C=1.0, solver="newton-cg", tol=1e-11, max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        decoder.fit(train - center, labels, sample_weight=128.0 / (len(classes) * counts[inverse]))
    probabilities = {"full_target_logistic": decoder.predict_proba(features - center)}
    predictions = {"full_target_lda": predict_target_baselines(train, labels, features)["target_shrinkage_lda"]}
    return _split_predictions(probabilities, predictions, slices), {"iterations": int(max(decoder.n_iter_)), "target_rms": scale}


def predict_calibrated(bank, target, cell, endpoints):
    """No scored labels enter this function; all target fits use declared rows."""
    rows = np.asarray(cell["calibration_indices"], dtype=int)
    whitener, scale, train = fit_normalization(target, rows)
    labels = target.labels[rows]
    features, slices = _queries(endpoints, whitener, scale)
    fit = fit_target_subspace_readouts(
        bank.aligned, bank.labels, bank.template.template, train, labels, features, classes=bank.classes,
    )
    if not all(fit.diagnostics["converged"].values()):
        raise RuntimeError("A calibrated logistic fit did not converge")
    if fit.diagnostics["rotation_probability_error"] > 1e-6 or (fit.diagnostics["one_shot_probability_error"] or 0) > 1e-6:
        raise RuntimeError("Class-mean-subspace invariance check failed")
    coefficients, pooling_diagnostics = bank.pooled.fit(train, labels, target_share=0.5)
    probabilities = {
        "target_logistic": fit.probabilities["target_full"],
        "target_span": fit.probabilities["target_subspace"],
        "aligned_source": fit.probabilities["source_aligned"],
        "pooled_equal": bank.pooled.predict(coefficients, features),
    }
    predictions = {"target_lda": predict_target_baselines(train, labels, features)["target_shrinkage_lda"]}
    blind_whitener = target.fit_whitener(np.asarray(cell["unlabelled_indices"], dtype=int))
    blind_features, blind_slices = _queries(endpoints, blind_whitener, bank.common_scale)
    if slices != blind_slices:
        raise RuntimeError("Prediction endpoints changed during fitting")
    probabilities["unlabelled_whitening"] = bank.common_decoder.predict_proba(blind_features)
    return _split_predictions(probabilities, predictions, slices), {
        "subspace": fit.diagnostics, "pooling": pooling_diagnostics, "target_rms": scale,
        "total_weight": 128, "C": 1.0, "source_target_loss_weight": [0.5, 0.5],
    }


def score_predictions(outputs, endpoints, classes):
    """Scored labels enter here, after all fitting and prediction."""
    scores = {}
    for endpoint_name, output in outputs.items():
        endpoint = endpoints[endpoint_name]
        labels = endpoint.subject.labels[endpoint.rows]
        if not np.array_equal(np.unique(labels), classes):
            raise ValueError("Evaluation endpoint must cover every planned stimulus")
        for method, probabilities in output["probabilities"].items():
            if probabilities.shape != (len(labels), len(classes)) or not np.isfinite(probabilities).all():
                raise ValueError("Invalid prediction array")
            if np.any(probabilities < 0) or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6):
                raise ValueError("Probabilities must be normalized")
            predictions = classes[probabilities.argmax(axis=1)]
            scores[endpoint_name, method] = {
                "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
                "log_loss": float(log_loss(labels, probabilities, labels=classes)),
            }
        for method, predictions in output["predictions"].items():
            scores[endpoint_name, method] = {
                "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
                # OAS hard decisions are valid; its omitted precision scale
                # does not permit treating softmax scores as calibrated probabilities.
                "log_loss": None,
            }
    return scores


def classical(context, args):
    from bushmeg_localiser_state import _cached, endpoints_for, make_records, public_id, publish_progress

    for panel, panel_spec in context["spec"]["panels"].items():
        print(f"Fitting fixed source bank {panel}: {len(panel_spec['donors'])} donors", flush=True)
        bank = fit_source_bank(context["subjects"], panel_spec["donors"], device=args.device)
        for target in panel_spec["targets"]:
            subject, manifest = context["subjects"][target], context["manifests"][target]
            endpoints = endpoints_for(context, target)
            if not endpoints:
                continue
            for policy in args.policies:
                for kind in ("source", "reference"):
                    key = {"panel": panel, "target": target, "policy": policy, "kind": kind}

                    def compute_control(kind=kind, policy=policy, key=key):
                        if kind == "source":
                            rows = np.array([], dtype=int)
                            outputs, diagnostics = predict_source(bank, endpoints), {}
                            budget = 0
                        else:
                            rows = np.asarray(manifest["non_test_indices"], dtype=int)
                            outputs, diagnostics = predict_reference(subject, rows, endpoints, bank.classes)
                            budget = context["spec"]["reference_budget"]
                        membership = rows_digest(subject, rows)
                        cell = {
                            "policy": policy, "seed": 0, "budget": budget, "n_calibration": len(rows),
                            "calibration_hash": membership, "unlabelled_hash": membership,
                        }
                        scores = score_predictions(outputs, endpoints, bank.classes)
                        return make_records(context, panel, target, cell, scores, endpoints, digest([context["identity"], key]), diagnostics=diagnostics)

                    _cached(context, "classical", key, compute_control)
            for cell in manifest["cells"]:
                if cell["policy"] not in args.policies or cell["budget"] not in args.budgets:
                    continue
                key = {"panel": panel, "target": target, "kind": "calibrated", **{k: cell[k] for k in ("policy", "budget", "seed")}}

                def compute_cell(cell=cell, key=key):
                    outputs, diagnostics = predict_calibrated(bank, subject, cell, endpoints)
                    scores = score_predictions(outputs, endpoints, bank.classes)
                    return make_records(context, panel, target, cell, scores, endpoints, digest([context["identity"], key]), diagnostics=diagnostics)

                _cached(context, "classical", key, compute_cell)
                print(f"Saved classical {public_id(target)} {cell['policy']} k={cell['budget']} seed={cell['seed']}", flush=True)
            publish_progress(context)


def neural(context, args):
    from bushmeg_localiser_data import load_raw_subject
    from bushmeg_localiser_neural import (
        ATCNetPolicy, fit_calibrated_model, fit_donor_model, fit_target_model, predict,
    )
    from bushmeg_localiser_state import _cached, endpoints_for, make_records, public_id, publish_progress

    neural_spec = context["spec"]["neural"]
    policy = ATCNetPolicy(**{k: neural_spec[k] for k in ("source_epochs", "adaptation_epochs", "scratch_epochs")})
    model_seed = neural_spec["seed"]
    raw_cache = context["private"] / "raw"
    for panel, panel_spec in context["spec"]["panels"].items():
        source_arrays, source_labels, frequencies = [], [], []
        for donor in panel_spec["donors"]:
            subject = context["subjects"][donor]
            raw, frequency, _ = load_raw_subject(context["data_dir"], donor, "main", subject, raw_cache)
            source_arrays.append(raw)
            source_labels.append(subject.labels)
            frequencies.append(frequency)
        if not np.allclose(frequencies, frequencies[0], rtol=0, atol=1e-8):
            raise ValueError("Donor sampling frequencies differ")
        source_x = np.concatenate(source_arrays)
        source_y = np.concatenate(source_labels)
        del source_arrays
        checkpoint = context["study_dir"] / "neural" / f"{panel}-donor.pt"
        source = fit_donor_model(
            source_x, source_y, sfreq=frequencies[0], seed=model_seed,
            policy=policy, device=args.device, checkpoint_path=checkpoint,
        )
        del source_x, source_y
        for target in panel_spec["targets"]:
            subject, manifest = context["subjects"][target], context["manifests"][target]
            endpoints = endpoints_for(context, target)
            if not endpoints:
                continue
            raw, sfreq, raw_metadata = load_raw_subject(context["data_dir"], target, "main", subject, raw_cache)
            if not np.isclose(sfreq, source.sfreq, rtol=0, atol=1e-8):
                raise ValueError("Recipient sampling frequency differs from donors")
            evaluation_arrays, slices, offset = [], {}, 0
            for name, endpoint in endpoints.items():
                if name == "passive":
                    values = raw[endpoint.rows]
                else:
                    cue, cue_sfreq, _ = load_raw_subject(context["data_dir"], target, "cue", endpoint.subject, raw_cache)
                    if not np.isclose(cue_sfreq, sfreq, rtol=0, atol=1e-8):
                        raise ValueError("Cue sampling frequency differs from passive localiser")
                    values = cue[endpoint.rows]
                if values.shape[1:] != source.epoch_shape:
                    raise ValueError("Raw endpoint axes differ from donor axes")
                evaluation_arrays.append(values)
                slices[name] = slice(offset, offset + len(values))
                offset += len(values)
            evaluation = np.concatenate(evaluation_arrays)
            del evaluation_arrays
            for calibration_policy in args.policies:
                if calibration_policy not in neural_spec["policies"]:
                    continue
                key = {"panel": panel, "target": target, "policy": calibration_policy, "kind": "neural_source"}

                def compute_source(key=key, calibration_policy=calibration_policy):
                    outputs = _split_predictions({"neural_source_only": predict(source, evaluation, device=args.device)}, {}, slices)
                    scores = score_predictions(outputs, endpoints, source.classes)
                    cell = {"policy": calibration_policy, "seed": 0, "budget": 0, "n_calibration": 0,
                            "calibration_hash": rows_digest(subject, []), "unlabelled_hash": rows_digest(subject, [])}
                    return make_records(context, panel, target, cell, scores, endpoints, digest([context["identity"], key]),
                                        diagnostics={"model_seed": model_seed, "fit": source.metadata, "raw_window": raw_metadata})

                _cached(context, "neural", key, compute_source)
            for cell in manifest["cells"]:
                if cell["policy"] not in args.policies or cell["policy"] not in neural_spec["policies"]:
                    continue
                if cell["budget"] not in args.budgets or cell["budget"] not in neural_spec["budgets"]:
                    continue
                key = {"panel": panel, "target": target, "kind": "neural_calibrated", **{k: cell[k] for k in ("policy", "budget", "seed")}}

                def compute_neural(cell=cell, key=key):
                    rows = np.asarray(cell["calibration_indices"], dtype=int)
                    calibration, labels = raw[rows], subject.labels[rows]
                    models = {
                        "p3_finetune": fit_calibrated_model(source, calibration, labels, seed=model_seed, policy=policy, device=args.device),
                        "neural_target_only": fit_target_model(calibration, labels, sfreq=sfreq, seed=model_seed, policy=policy, device=args.device),
                    }
                    if any(not np.array_equal(model.classes, source.classes) for model in models.values()):
                        raise ValueError("Neural probability columns changed")
                    probabilities = {name: predict(model, evaluation, device=args.device) for name, model in models.items()}
                    outputs = _split_predictions(probabilities, {}, slices)
                    scores = score_predictions(outputs, endpoints, source.classes)
                    return make_records(
                        context, panel, target, cell, scores, endpoints, digest([context["identity"], key]),
                        diagnostics={"model_seed": model_seed, "fits": {name: model.metadata for name, model in models.items()},
                                     "raw_window": raw_metadata},
                    )

                _cached(context, "neural", key, compute_neural)
                print(f"Saved neural {public_id(target)} k={cell['budget']}", flush=True)
            publish_progress(context)


def reporting_plan(context, *, stages, policies, budgets):
    expected = []
    for stage in stages:
        expected.extend(expected_cells(
            context["spec"], context["manifests"], context["endpoint_targets"],
            stage=stage, policies=policies, budgets=budgets,
        ))
    methods = sorted({cell["method"] for cell in expected})
    return {
        **context["spec"], "policies": list(policies), "endpoints": list(context["endpoint_targets"]),
        "method_specs": {name: METHOD_SPECS[name] for name in methods},
        "expected_cells": expected, "study_identity": context["identity"],
        "nominal_full_localiser_budget": 45, "matched_method": "target_logistic",
        "reference_method": "full_target_logistic",
    }


def produce_report(context, args, *, require_complete=False):
    from bushmeg_localiser_report import report
    from bushmeg_localiser_state import anonymise, collect_records, publish_progress

    plan = reporting_plan(context, stages=args.stages, policies=args.policies, budgets=args.budgets)
    wanted = {cell_identity(c) for c in plan["expected_cells"]}
    records = [r for r in collect_records(context, args.stages) if cell_identity(r) in wanted]
    name = "-".join(args.stages) + "-" + "-".join(args.policies)
    destination = context["output_dir"] / "reports" / name
    _write_json(destination / "plan.json", anonymise(plan))
    result = report(
        anonymise(records), destination, plan=anonymise(plan),
        bootstrap_draws=args.bootstrap_draws, seed=context["spec"]["design_seed"],
        allow_incomplete=True,
    )
    publish_progress(context)
    _write_json(context["output_dir"] / "last_report.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)
    if require_complete and result["status"] != "complete":
        raise RuntimeError("Experiment is incomplete; see completeness.json for missing planned cells")
    return result


def main(argv=None):
    from bushmeg_localiser_state import prepare

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "classical", "neural", "report", "finish"))
    parser.add_argument("--config", type=Path, default=Path(__file__).parents[1] / "configs" / "bush_meg" / "fixed_donor_localisers.json")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--private-dir", type=Path, default=Path.home() / ".cache" / "neureptrace" / "fixed-donor-localisers")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--policies", nargs="+", choices=("chronological", "random"), default=["chronological", "random"])
    parser.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    parser.add_argument("--endpoints", nargs="+", choices=("passive", "cue"), default=["passive", "cue"])
    parser.add_argument("--stages", nargs="+", choices=("classical", "neural"), default=["classical", "neural"])
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    args = parser.parse_args(argv)
    if len(set(args.budgets)) != len(args.budgets) or not set(args.budgets) <= set(BUDGETS):
        parser.error("Use unique budgets from the frozen design")
    if any(len(set(getattr(args, field))) != len(getattr(args, field)) for field in ("policies", "endpoints", "stages")):
        parser.error("Policy, endpoint and stage lists must be unique")
    if args.command in ("report", "finish") and "neural" in args.stages and "classical" not in args.stages:
        parser.error("A neural report also requires the classical full-target reference")
    context = prepare(args)
    if args.command == "classical":
        classical(context, args)
    elif args.command == "neural":
        neural(context, args)
    elif args.command in ("report", "finish"):
        produce_report(context, args, require_complete=args.command == "finish")
    else:
        print(f"Frozen study prepared: {context['identity']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
