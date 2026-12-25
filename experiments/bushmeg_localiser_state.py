"""Private study state and limited public output for localiser fits."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from bushmeg_localiser_design import PARTICIPANTS, cell_identity, digest, load_spec, target_manifest
from neureptrace.bushmeg_paired_protocols import _write_json
from neureptrace.bushmeg_protocol_features import cache_subject, load_subject


def _private_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)
    return path


def public_id(pid):
    if isinstance(pid, str) and pid.startswith("participant-"):
        return pid
    return f"participant-{PARTICIPANTS.index(int(pid)) + 1:02d}"


def anonymise(value):
    """Translate identity fields without changing diagnostics['ranks']['target']."""
    if isinstance(value, dict):
        result = {key: anonymise(item) for key, item in value.items()}
        for key in ("donors", "targets"):
            if key in value and isinstance(value[key], (list, tuple)):
                result[key] = [public_id(pid) for pid in value[key]]
        if "target" in value and "panel" in value:
            result["target"] = public_id(value["target"])
        if "participant" in value and "task" in value:
            result["participant"] = public_id(value["participant"])
        return result
    if isinstance(value, (list, tuple)):
        return [anonymise(item) for item in value]
    return value


def _versions():
    result = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "scikit-learn", "mne", "pandas", "h5py", "torch", "braindecode", "cupy-cuda12x"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def code_fingerprint():
    import neureptrace.bushmeg_protocol_features as features
    source, local = Path(features.__file__).parent, Path(__file__).parent
    paths = {
        f"experiment/{name}": local / name for name in (
            "bushmeg_localiser_design.py", "bushmeg_localiser_run.py", "bushmeg_localiser_state.py",
            "bushmeg_localiser_data.py", "bushmeg_localiser_neural.py",
            "bushmeg_localiser_report.py", "bushmeg_localiser_provenance.py",
        )
    }
    for name in (
        "bushmeg_protocol_features.py", "bushmeg_paired_protocols.py", "bushmeg_protocol_controls.py",
        "bushmeg_budget_pooling.py", "bushmeg_target_baselines.py", "bushmeg_source_loso.py",
        "mne_time_decode.py", "decoding/target_subspace.py", "decoding/hyperalignment.py",
        "decoding/source_alignment.py", "decoding/brain_models.py", "io/fieldtrip_mat.py",
    ):
        paths[f"neureptrace/{name}"] = source / name
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


def _same_grid(left, right):
    return left.shape == right.shape and np.allclose(left, right, rtol=0, atol=1e-12)


def prepare(args):
    from bushmeg_localiser_data import _response_indices, discover_data_dir

    os.umask(0o077)
    spec = load_spec(args.config)
    private = Path(args.private_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    if private.is_relative_to(output) or output.is_relative_to(private):
        raise ValueError("Private and public directories must be separate, without nesting")
    private = _private_directory(private)
    data_dir = discover_data_dir(args.data_dir)
    modules, versions = code_fingerprint(), _versions()
    feature_identity = digest({
        "code": {name: modules[f"neureptrace/{name}"] for name in (
            "bushmeg_protocol_features.py", "io/fieldtrip_mat.py", "mne_time_decode.py", "bushmeg_source_loso.py",
        )},
        "versions": {name: versions[name] for name in ("python", "numpy", "scipy", "mne", "pandas", "h5py")},
    })
    feature_dir = _private_directory(private / "features" / feature_identity)
    subjects, cue_subjects, cue_audit = {}, {}, {}
    for pid in PARTICIPANTS:
        cache_subject(data_dir, feature_dir, pid, "main")
        subjects[pid] = load_subject(feature_dir, pid)
        cue_path = data_dir / f"Part{pid}CueData.mat"
        if "cue" not in args.endpoints:
            cue_audit[pid] = "not_requested"
        elif not cue_path.is_file():
            cue_audit[pid] = "missing_cue_file"
        else:
            cache_subject(data_dir, feature_dir, pid, "cue")
            cue = load_subject(feature_dir, pid, "cue")
            passive = subjects[pid]
            if not np.array_equal(np.unique(cue.labels), np.unique(passive.labels)):
                cue_audit[pid] = "ineligible_incomplete_or_different_stimulus_code_set"
            elif not np.array_equal(cue.channels, passive.channels) or not np.array_equal(cue.dc_scale, passive.dc_scale):
                raise ValueError("Cue feature axes differ from the passive localiser")
            elif not _same_grid(cue.times[_response_indices(cue.times)], passive.times[_response_indices(passive.times)]):
                raise ValueError("Cue response time samples differ from the passive localiser")
            else:
                cue_subjects[pid] = cue
                cue_audit[pid] = "eligible_all_sixteen_codes"
        print(f"Validated supplied arrays for {public_id(pid)}", flush=True)
    first = subjects[PARTICIPANTS[0]]
    for subject in subjects.values():
        if not np.array_equal(subject.channels, first.channels) or not _same_grid(subject.times, first.times):
            raise ValueError("Passive sensor order or time grids differ across people")
        if not np.array_equal(np.unique(subject.labels), np.unique(first.labels)):
            raise ValueError("Passive stimulus-code sets differ across people")
    manifests = {pid: target_manifest(subject, spec) for pid, subject in subjects.items()}
    provenance = {
        "spec": spec, "code_sha256": modules, "versions": versions, "feature_identity": feature_identity,
        "inputs": {str(p): s.sha256 for p, s in subjects.items()},
        "cue_inputs": {str(p): s.sha256 for p, s in cue_subjects.items()},
        "endpoints_requested": list(args.endpoints), "device": args.device,
        "manifest_hashes": {str(p): digest(m) for p, m in manifests.items()},
    }
    identity = digest(provenance)
    if (output / "audit.json").is_file():
        existing = json.loads((output / "audit.json").read_text())
        if existing.get("study_identity") != identity:
            raise ValueError("Public output belongs to a different study identity; choose a fresh output directory")
    study_dir = _private_directory(private / "studies" / identity)
    _write_json(study_dir / "provenance.json", provenance)
    for pid, manifest in manifests.items():
        _write_json(study_dir / "manifests" / f"part-{pid}.json", manifest)
    endpoint_targets = {}
    if "passive" in args.endpoints:
        endpoint_targets["passive"] = list(PARTICIPANTS)
    if cue_subjects:
        endpoint_targets["cue"] = sorted(cue_subjects)
    if not endpoint_targets:
        raise ValueError("No eligible evaluation endpoints")
    context = {
        "spec": spec, "data_dir": data_dir, "private": private, "study_dir": study_dir,
        "identity": identity, "subjects": subjects, "cue_subjects": cue_subjects,
        "manifests": manifests, "output_dir": output, "endpoint_targets": endpoint_targets,
        "provenance": provenance,
    }
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "design.json", anonymise(spec))
    _write_json(output / "audit.json", {
        "study_identity": identity, "versions": provenance["versions"],
        "code_sha256": provenance["code_sha256"],
        "source_data_fingerprint": digest(provenance["inputs"]),
        "cue_data_fingerprint": digest(provenance["cue_inputs"]),
        "cohort_size": len(PARTICIPANTS), "n_stimuli": 16,
        "passive_trials_per_person": 720, "training_trials_per_code": 36,
        "evaluation_trials_per_code": 9,
        "group_meaning": "sample-clock reset segment; not verified acquisition run or date",
        "chronology_status": spec["chronology_status"],
        "photograph_identity_status": spec["photograph_identity_status"],
        "upstream_preprocessing_status": spec["upstream_preprocessing_status"],
        "cue_eligibility": {public_id(p): status for p, status in cue_audit.items()},
        "cue_direction": "passive localiser calibration to separate navigation cue evaluation",
        "validation_trials_are_additional_to_proposed_calibration": True,
    })
    return context


def endpoints_for(context, target):
    from bushmeg_localiser_run import Endpoint

    result = {}
    if target in context["endpoint_targets"].get("passive", []):
        rows = np.asarray(context["manifests"][target]["evaluation_indices"], dtype=int)
        result["passive"] = Endpoint(context["subjects"][target], rows)
    if target in context["endpoint_targets"].get("cue", []):
        cue = context["cue_subjects"][target]
        result["cue"] = Endpoint(cue, np.arange(len(cue.labels)))
    return result


def make_records(context, panel, target, cell, scores, endpoints, fit_signature, *, diagnostics=None):
    from bushmeg_localiser_run import METHOD_SPECS

    records = []
    donors = context["spec"]["panels"][panel]["donors"]
    for (endpoint_name, method), score in scores.items():
        endpoint = endpoints[endpoint_name]
        is_blind = method == "unlabelled_whitening"
        source_access = METHOD_SPECS[method]["role"] in ("transfer", "source_only", "unlabelled_control")
        records.append({
            "panel": panel, "donors": list(donors), "target": target,
            "policy": cell["policy"], "budget": cell["budget"], "seed": cell["seed"],
            "method": method, "endpoint": endpoint_name, **score,
            "n_calibration": cell["n_calibration"], "n_evaluation": len(endpoint.rows),
            "calibration_hash": cell["unlabelled_hash"] if is_blind else cell["calibration_hash"],
            "evaluation_hash": endpoint.membership_hash, "fit_signature": fit_signature,
            "access": {
                "target_labelled_trials": 0 if is_blind or "source_only" in method else cell["n_calibration"],
                "target_unlabelled_trials": cell["n_calibration"] if is_blind else 0,
                "donor_trials": sum(len(context["subjects"][p].labels) for p in donors) if source_access else 0,
                "evaluation_features_fit": False, "evaluation_labels_fit": False,
            },
            "diagnostics": diagnostics or {},
        })
    return records


def _cache_path(context, stage, key):
    if stage not in ("classical", "neural"):
        raise ValueError("Unknown fitting stage")
    return context["study_dir"] / "scores" / stage / f"{digest(key)}.json"


def _read_cache(context, path, key=None):
    payload = json.loads(path.read_text())
    if payload["study_identity"] != context["identity"] or (key is not None and payload["key"] != key):
        raise ValueError("Score cache identity mismatch")
    if payload["records_sha256"] != digest(payload["records"]):
        raise ValueError("Score cache checksum mismatch")
    if path.stem != digest(payload["key"]):
        raise ValueError("Score cache filename does not match its key")
    return payload


def _cached(context, stage, key, compute):
    path = _cache_path(context, stage, key)
    if path.is_file():
        return _read_cache(context, path, key)["records"]
    started = time.monotonic()
    records = compute()
    if not isinstance(records, list) or not records:
        raise ValueError("A completed fit must return scalar score records")
    payload = {
        "study_identity": context["identity"], "key": key,
        "elapsed_seconds": time.monotonic() - started,
        "records": records, "records_sha256": digest(records),
    }
    _write_json(path, payload)
    return records


def collect_records(context, stages=("classical", "neural")):
    records, seen = [], set()
    for stage in stages:
        if stage not in ("classical", "neural"):
            raise ValueError("Unknown fitting stage")
        for path in sorted((context["study_dir"] / "scores" / stage).glob("*.json")):
            for record in _read_cache(context, path)["records"]:
                identity = cell_identity(record)
                if identity in seen:
                    raise ValueError(f"Duplicate result cell: {identity}")
                seen.add(identity)
                records.append(record)
    return records


def publish_progress(context):
    from bushmeg_localiser_report import REQUIRED_FIELDS

    records = collect_records(context)
    # No raw identities, per-trial rows/probabilities, training histories,
    # scaler parameters or model states leave the private directory.
    public = [{key: row[key] for key in (*REQUIRED_FIELDS, "access") if key in row} for row in records]
    _write_json(context["output_dir"] / "scores.json", anonymise(public))
    _write_json(context["output_dir"] / "progress.json", {
        "study_identity": context["identity"], "saved_records": len(records),
        "targets_with_some_scores": len({r["target"] for r in records}),
        "status": "in_progress; completeness requires the explicit planned grid",
    })
