"""Bounded private-runner entry point for the matched BUSH-MEG GPU pilot.

Run the phases in order: verify, evoked, spectral, report. Detailed logs, input
inventories, caches and original identifiers remain below the private work dir.
Only its explicitly constructed public/ directory is suitable for artifacts.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import platform
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CACHE_ROOTS = (Path("/home/github-runner/.cache/datasets"), Path("/mnt/lexar4tb/datasets"))
MODELS = {
    "evoked": ["raw_logistic", "dct_logistic", "dct_lda", "eegnet", "eegnex", "eegtcnet", "ctnet", "atcnet"],
    "spectral": ["raw_logistic", "bandpower_logistic", "bandpower_lda", "shallownet", "fbcnet"],
}
BASELINES = {track: values[:3] for track, values in MODELS.items()}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def pilot_config(track):
    config = json.loads((REPO / f"configs/bush_meg/neural_{track}.json").read_text())
    config.update(targets=[1, 2], protocols=["target_full"], models=MODELS[track], model_seeds=[13], segments="original")
    config["training"].update(epochs=5, batch_size=16 if track == "evoked" else 4, device="cuda", threads=4)
    return config


def locate_data(participants, roots=CACHE_ROOTS):
    """Use only the two observed cache locations or an explicit environment path."""
    explicit = os.environ.get("BUSH_MEG_DATA_DIR") or os.environ.get("BUSHMEG_DATA_DIR")
    candidates = [Path(explicit)] if explicit else []
    for root in roots:
        if root.is_dir():
            candidates.extend(path.parent for path in root.rglob("Part1Data.mat"))
    for directory in dict.fromkeys(candidates):
        if all((directory / f"Part{pid}Data.mat").is_file() for pid in participants):
            return directory
    raise FileNotFoundError("Complete private main-task cache required")


def verify_inventory(directory, participants, expected):
    """Read file bytes for identity only; no source trial arrays enter training."""
    inventory = {}
    for participant in participants:
        path = directory / f"Part{participant}Data.mat"
        before = path.stat()
        with path.open("rb") as handle:
            inventory[str(participant)] = hashlib.file_digest(handle, "sha256").hexdigest()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Input changed during verification")
    aggregate = hashlib.sha256("\n".join(sorted(inventory.values())).encode("ascii")).hexdigest()
    if aggregate != expected:
        raise ValueError("Published input identity mismatch")
    return inventory


def failure_code(exc):
    """Return fixed codes only, never paths, identifiers or raw exception text."""
    if isinstance(exc, FileNotFoundError):
        return "private_input_or_required_file_unavailable"
    if isinstance(exc, ValueError) and str(exc) == "Published input identity mismatch":
        return "published_input_identity_mismatch"
    if isinstance(exc, ValueError) and "Epochs do not cover the complete interval" in str(exc):
        return "ineligible_epoch_coverage"
    if isinstance(exc, MemoryError):
        return "host_memory_exhausted"
    return "execution_error_details_kept_private"


@contextlib.contextmanager
def private_output(log):
    """Capture pre-bound log handlers and native writes as well as print()."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = {}
    redirected_handlers = []
    streams = (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__)
    try:
        loggers = [logging.getLogger(), *logging.Logger.manager.loggerDict.values()]
        for logger in loggers:
            if isinstance(logger, logging.Logger):
                for handler in logger.handlers:
                    if isinstance(handler, logging.StreamHandler) and any(handler.stream is stream for stream in streams):
                        redirected_handlers.append((handler, handler.stream))
                        handler.setStream(log)
        for descriptor in (1, 2):
            saved[descriptor] = os.dup(descriptor)
            os.dup2(log.fileno(), descriptor)
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            yield
    finally:
        log.flush()
        for handler, stream in redirected_handlers:
            handler.setStream(stream)
        for descriptor, previous in saved.items():
            os.dup2(previous, descriptor)
            os.close(previous)


def verify(work):
    import importlib.metadata

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("GPU job requires CUDA")
    for name, expected in (("torch", "2.6.0"), ("torchaudio", "2.6.0"), ("braindecode", "2.1.0")):
        if importlib.metadata.version(name).split("+")[0] != expected:
            raise RuntimeError("Pinned neural backend differs")
    reference = json.loads((REPO / "configs/bush_meg/neural_reference.json").read_text())
    participants = reference["cohort"]["participant_ids"]
    data = locate_data(participants)
    inventory = verify_inventory(data, participants, reference["split"]["input_sha256_set"])
    write_json(work / "private_inventory.json", inventory)
    write_json(work / "private_source.json", {"directory": str(data)})
    packages = {name: importlib.metadata.version(name) for name in (
        "torch", "torchaudio", "braindecode", "skorch", "numpy", "scipy", "scikit-learn", "mne", "pandas"
    )}
    result = {
        "status": "ok", "data_kind": "real_private", "cuda_available": True,
        "device_name": torch.cuda.get_device_name(0), "torch_cuda": torch.version.cuda,
        "python": platform.python_version(), "packages": packages,
        "published_full_cohort_fingerprints_verified": True, "files_verified": len(inventory),
        "participants_used_for_fits": 2, "source_trials_used_for_fits": 0,
        "expected_fits": 26, "expected_neural_fits": 14,
        "epochs": 5, "model_seeds": [13], "protocol": "target_full",
        "training_trials_per_participant": 576, "test_trials_per_participant": 144,
        "max_seconds_per_track": 1800,
    }
    for variable in ("GITHUB_SHA", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT"):
        if value := os.environ.get(variable):
            result[variable.lower()] = value
    return result


def run_track(work, track):
    from neureptrace.bushmeg_neural_benchmark import run

    source = json.loads((work / "private_source.json").read_text())
    inventory = json.loads((work / "private_inventory.json").read_text())
    config = pilot_config(track)
    counts = run(
        config, data_dir=source["directory"], cache_dir=work / "cache", output_dir=work / track,
        reference_path=REPO / "configs/bush_meg/neural_reference.json", expected_inputs=inventory,
        save_predictions=False, max_seconds=1800,
    )
    result = {"status": "ok" if counts.get("ok") == 2 * len(MODELS[track]) else "incomplete",
              "data_kind": "real_private", "track": track, "expected_fits": 2 * len(MODELS[track]), "counts": counts}
    receipt = json.loads((work / track / "run_manifest.json").read_text())
    actual = next(iter(receipt["actual_inputs"].values()))
    result["temporal_input"] = {key: actual[key] for key in ("n_chans", "n_times", "sfreq", "time_start", "time_stop")}
    result["historical_inputs_verified"] = receipt["verification"]["historical_inputs_verified"]
    result["models"] = MODELS[track]
    return result


def report(work):
    from neureptrace.bushmeg_neural_public import export_public
    from neureptrace.bushmeg_neural_report import write_report

    inputs = []
    report_status = {}
    for track in MODELS:
        destination = work / f"{track}_report"
        inputs.append(destination)
        try:
            write_report([work / track], destination, baselines=BASELINES[track], bootstrap=10_000, seed=20261210)
            report_status[track] = "ok"
        except Exception as exc:
            report_status[track] = failure_code(exc)
    public_manifest = export_public(inputs, work / "public" / "summaries")
    phases = {}
    for phase in ("verify", "evoked", "spectral"):
        path = work / "public" / f"{phase}_status.json"
        phases[phase] = json.loads(path.read_text()) if path.exists() else {"status": "not_run"}
    completed = sum(phases[t].get("counts", {}).get("ok", 0) for t in MODELS)
    complete = completed == 26 and public_manifest["status"] == "complete" and all(v == "ok" for v in report_status.values()) and all(v["status"] == "ok" for v in phases.values())
    return {"status": "ok" if complete else "incomplete",
            "data_kind": "real_private", "expected_fits": 26, "completed_fits": completed,
            "reports": report_status, "public_export_status": public_manifest["status"], "stage_statuses": {key: value["status"] for key, value in phases.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("verify", "evoked", "spectral", "report"), required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    args.work_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.work_dir / "public").mkdir(exist_ok=True, mode=0o700)
    with (args.work_dir / f"private_{args.phase}.log").open("a") as log:
        try:
            with private_output(log):
                if args.phase == "verify":
                    result = verify(args.work_dir)
                elif args.phase == "report":
                    result = report(args.work_dir)
                else:
                    result = run_track(args.work_dir, args.phase)
        except Exception as exc:
            import traceback

            traceback.print_exc(file=log)
            result = {"status": "error", "data_kind": "real_private", "reason": failure_code(exc)}
    write_json(args.work_dir / "public" / f"{args.phase}_status.json", result)
    print(json.dumps({"phase": args.phase, **result}, sort_keys=True), flush=True)
    return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())
