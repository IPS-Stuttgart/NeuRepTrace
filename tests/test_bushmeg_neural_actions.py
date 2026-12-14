"""Private-runner identity, cost and publication boundaries without recordings."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from neureptrace import bushmeg_neural_benchmark as benchmark
from neureptrace import bushmeg_neural_report as reporting


REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("bushmeg_actions_pilot", REPO / "scripts/bushmeg/run_neural_actions_pilot.py")
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)
REFERENCE = json.loads((REPO / "configs/bush_meg/neural_reference.json").read_text())
PARTICIPANTS = REFERENCE["cohort"]["participant_ids"]


@pytest.fixture
def private_files(tmp_path):
    """Plain artificial bytes, never FieldTrip recordings or participant data."""
    directory = tmp_path / "private-cache" / "nested"
    directory.mkdir(parents=True)
    inventory = {}
    for participant in PARTICIPANTS:
        value = f"artificial checksum fixture {participant}".encode("ascii")
        (directory / f"Part{participant}Data.mat").write_bytes(value)
        inventory[str(participant)] = hashlib.sha256(value).hexdigest()
    aggregate = hashlib.sha256("\n".join(sorted(inventory.values())).encode("ascii")).hexdigest()
    return directory, inventory, aggregate


@pytest.fixture(autouse=True)
def restore_process_umask():
    original = os.umask(0o077)
    os.umask(original)
    yield
    os.umask(original)


def test_pilot_is_bounded_to_26_fits_and_five_epochs_on_two_targets():
    planned, neural = 0, 0
    for track in ("evoked", "spectral"):
        config = benchmark.validate_config(pilot.pilot_config(track))
        assert config["data_kind"] == "real"
        assert config["participants"] == PARTICIPANTS
        assert config["targets"] == [1, 2]
        assert config["protocols"] == ["target_full"]
        assert config["segments"] == "original"
        assert config["model_seeds"] == [13]
        assert config["training"]["epochs"] == 5
        assert config["training"]["device"] == "cuda"
        assert config["training"]["threads"] == 4
        planned += 2 * len(config["models"])
        neural += 2 * len(set(config["models"]) & set(benchmark.BRAIN_MODELS))
    assert planned == 26
    assert neural == 14
    assert set(pilot.MODELS["spectral"]) == {"raw_logistic", "bandpower_logistic", "bandpower_lda", "shallownet", "fbcnet"}


def test_discovery_only_searches_supplied_roots_and_complete_cohorts(monkeypatch, private_files, tmp_path):
    directory, _, _ = private_files
    monkeypatch.delenv("BUSH_MEG_DATA_DIR", raising=False)
    monkeypatch.delenv("BUSHMEG_DATA_DIR", raising=False)
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    with pytest.raises(FileNotFoundError, match="Complete private main-task cache"):
        pilot.locate_data(PARTICIPANTS, roots=(unrelated,))
    assert pilot.locate_data(PARTICIPANTS, roots=(directory.parent,)) == directory
    (directory / f"Part{PARTICIPANTS[-1]}Data.mat").unlink()
    with pytest.raises(FileNotFoundError, match="Complete private main-task cache"):
        pilot.locate_data(PARTICIPANTS, roots=(directory.parent,))


def test_inventory_checks_non_target_files_and_rejects_changed_identity(private_files):
    directory, inventory, aggregate = private_files
    assert pilot.verify_inventory(directory, PARTICIPANTS, aggregate) == inventory
    # A non-target source file is checked for provenance, without training on it.
    (directory / f"Part{PARTICIPANTS[-1]}Data.mat").write_bytes(b"changed artificial bytes")
    with pytest.raises(ValueError, match="Published input identity mismatch"):
        pilot.verify_inventory(directory, PARTICIPANTS, aggregate)


def test_inventory_rejects_an_input_changing_during_hashing(monkeypatch, private_files):
    directory, _, aggregate = private_files
    original = hashlib.file_digest

    def altered(handle, algorithm):
        with Path(handle.name).open("ab") as writer:
            writer.write(b"changed during read")
        return original(handle, algorithm)

    monkeypatch.setattr(pilot.hashlib, "file_digest", altered)
    with pytest.raises(ValueError, match="Input changed during verification"):
        pilot.verify_inventory(directory, PARTICIPANTS, aggregate)


@pytest.mark.parametrize("identity_matches", [True, False])
def test_verify_requires_full_published_identity_before_private_receipts(monkeypatch, private_files, tmp_path, identity_matches):
    directory, inventory, aggregate = private_files
    reference = json.loads(json.dumps(REFERENCE))
    reference["split"]["input_sha256_set"] = aggregate if identity_matches else "0" * 64
    repo = tmp_path / "repo"
    pilot.write_json(repo / "configs/bush_meg/neural_reference.json", reference)
    monkeypatch.setattr(pilot, "REPO", repo)
    monkeypatch.setattr(pilot, "locate_data", lambda participants: directory)
    versions = {"torch": "2.6.0+cu124", "torchaudio": "2.6.0+cu124", "braindecode": "2.1.0"}
    monkeypatch.setattr(importlib.metadata, "version", lambda name: versions.get(name, "fixture"))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: "artificial CUDA device"),
        version=SimpleNamespace(cuda="12.4"),
    ))
    work = tmp_path / "work"
    if not identity_matches:
        with pytest.raises(ValueError, match="Published input identity mismatch"):
            pilot.verify(work)
        assert not (work / "private_inventory.json").exists()
        assert not (work / "private_source.json").exists()
        return
    status = pilot.verify(work)
    assert status["files_verified"] == 23
    assert status["published_full_cohort_fingerprints_verified"] is True
    assert status["source_trials_used_for_fits"] == 0
    assert status["participants_used_for_fits"] == 2
    assert status["expected_fits"] == 26
    assert json.loads((work / "private_inventory.json").read_text()) == inventory
    assert str(directory) not in json.dumps(status)
    assert not any(digest in json.dumps(status) for digest in inventory.values())


@pytest.mark.parametrize(("completed", "expected_status"), [(16, "ok"), (15, "incomplete")])
def test_track_preserves_identity_gate_cost_limits_and_incomplete_counts(monkeypatch, tmp_path, completed, expected_status):
    work = tmp_path / "work"
    private_path = str(tmp_path / "PRIVATE-SOURCE-SENTINEL")
    inventory = {str(person): str(person) * 64 for person in PARTICIPANTS}
    pilot.write_json(work / "private_source.json", {"directory": private_path})
    pilot.write_json(work / "private_inventory.json", inventory)
    observed = {}

    def run(config, **kwargs):
        observed.update(config=config, **kwargs)
        pilot.write_json(kwargs["output_dir"] / "run_manifest.json", {
            "actual_inputs": {"1": {"n_chans": 273, "n_times": 176, "sfreq": 600.0,
                                    "time_start": 23 / 600, "time_stop": 198 / 600,
                                    "private_detail": "PRIVATE-TRIAL-SENTINEL"}},
            "verification": {"historical_inputs_verified": True},
        })
        return {"ok": completed, "error": 16 - completed, "not_run": 0, "infeasible": 0}

    monkeypatch.setattr(benchmark, "run", run)
    status = pilot.run_track(work, "evoked")
    assert status["status"] == expected_status
    assert status["counts"]["ok"] == completed
    assert status["expected_fits"] == 16
    assert observed["config"]["targets"] == [1, 2]
    assert observed["config"]["protocols"] == ["target_full"]
    assert observed["expected_inputs"] == inventory
    assert observed["save_predictions"] is False
    assert observed["max_seconds"] == 1800
    assert "PRIVATE-" not in json.dumps(status)
    assert status["temporal_input"] == {"n_chans": 273, "n_times": 176, "sfreq": 600.0,
                                        "time_start": 23 / 600, "time_stop": 198 / 600}


@pytest.mark.parametrize(("exception", "code"), [
    (ValueError("Published input identity mismatch"), "published_input_identity_mismatch"),
    (FileNotFoundError("PRIVATE-SENTINEL/Part27Data.mat"), "private_input_or_required_file_unavailable"),
    (ValueError("Epochs do not cover the complete interval: PRIVATE-SENTINEL"), "ineligible_epoch_coverage"),
    (MemoryError("PRIVATE-SENTINEL"), "host_memory_exhausted"),
    (RuntimeError("PRIVATE-SENTINEL"), "execution_error_details_kept_private"),
])
def test_failure_codes_never_return_raw_exception_details(exception, code):
    assert pilot.failure_code(exception) == code


def test_main_keeps_python_bound_logger_and_native_fd_output_private(monkeypatch, tmp_path, capfd):
    secret = "PRIVATE-IDENTIFIER-AND-TOKEN-SENTINEL"
    logger = logging.getLogger("bushmeg-actions-test-private")
    handler = logging.StreamHandler(sys.stdout)  # Bound before redirect_stdout.
    logger.addHandler(handler)
    logger.propagate = False

    def fail(_):
        print(f"python stdout {secret}")
        print(f"python stderr {secret}", file=sys.stderr)
        logger.warning("pre-bound handler %s", secret)
        os.write(1, f"native stdout {secret}\n".encode())
        os.write(2, f"native stderr {secret}\n".encode())
        raise ValueError(f"private exception {secret}")

    monkeypatch.setattr(pilot, "verify", fail)
    work = tmp_path / "work"
    try:
        code = pilot.main(["--work-dir", str(work), "--phase", "verify"])
    finally:
        logger.removeHandler(handler)
        handler.close()
    captured = capfd.readouterr()
    assert code == 2
    assert secret not in captured.out + captured.err
    public = json.loads((work / "public/verify_status.json").read_text())
    assert public == {"status": "error", "data_kind": "real_private", "reason": "execution_error_details_kept_private"}
    assert secret not in "".join(p.read_text() for p in (work / "public").rglob("*") if p.is_file())
    private = (work / "private_verify.log").read_text()
    for channel in ("python stdout", "python stderr", "pre-bound handler", "native stdout", "native stderr", "private exception"):
        assert f"{channel} {secret}" in private
    assert json.loads(captured.out)["reason"] == public["reason"]


@pytest.mark.parametrize(("verify_status", "spectral_count", "export_status", "expected"), [("ok", 10, "complete", "ok"), ("ok", 9, "partial", "incomplete"), ("error", 10, "complete", "incomplete"), ("ok", 10, "partial", "incomplete")])
def test_report_cannot_mark_missing_fits_or_failed_identity_as_complete(monkeypatch, tmp_path, verify_status, spectral_count, export_status, expected):
    work = tmp_path / "work"
    pilot.write_json(work / "public/verify_status.json", {"status": verify_status})
    pilot.write_json(work / "public/evoked_status.json", {"status": "ok", "counts": {"ok": 16}})
    pilot.write_json(work / "public/spectral_status.json", {"status": "ok" if spectral_count == 10 else "incomplete", "counts": {"ok": spectral_count}})
    monkeypatch.setattr(reporting, "write_report", lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, "neureptrace.bushmeg_neural_public", SimpleNamespace(export_public=lambda *args: {"status": export_status}))
    status = pilot.report(work)
    assert status["status"] == expected
    assert status["completed_fits"] == 16 + spectral_count
    assert status["expected_fits"] == 26
    assert status["stage_statuses"]["verify"] == verify_status
