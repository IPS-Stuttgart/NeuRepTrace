"""Audit optional private stimulus/session registries without exporting row data.

Registry consistency is distinct from independent source verification. A complete
table of provider IDs does not establish that the stimulus asset files match.
Missing or header-only registries are unknown and do not block exploratory runs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from bushmeg_localiser_design import PARTICIPANTS

PHOTO_COLUMNS = ("participant", "code", "physical_image_id", "evidence_ref")
SESSION_COLUMNS = ("participant", "session_id", "acquisition_date", "task", "stimulus_set_id", "evidence_ref")
DEFAULT_CODES = tuple(range(1, 17))
DEFAULT_STIMULUS_SET = "bushmeg_16_codes"


def _read_registry(path, required):
    result = {"status": "unknown", "sha256": None, "rows": 0, "issues": {}}
    if not path.exists():
        return [], result
    try:
        payload = path.read_bytes()
        result["sha256"] = hashlib.sha256(payload).hexdigest()
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")), strict=True)
        header = reader.fieldnames or []
        rows = [row for row in reader if any(str(value or "").strip() for value in row.values())]
    except (OSError, UnicodeError, csv.Error):
        result.update(status="inconsistent", issues={"unreadable_registry": 1})
        return [], result
    result["rows"] = len(rows)
    if len(set(header)) != len(header) or not set(required).issubset(header):
        result.update(status="inconsistent", issues={"invalid_header": 1})
        return [], result
    if not rows:
        return [], result
    malformed = sum(None in row or any(value is None for value in row.values()) for row in rows)
    if malformed:
        result.update(status="inconsistent", issues={"malformed_rows": malformed})
        return [], result
    return [{key: value.strip() for key, value in row.items()} for row in rows], result


def _positive_integer(value):
    return int(value) if re.fullmatch(r"[1-9][0-9]*", value or "") else None


def _hash_value(value):
    value = value.removeprefix("sha256:").lower()
    return value if re.fullmatch(r"[0-9a-f]{64}", value) else None


def _status(result, issues, *, incomplete=False):
    result["issues"] = dict(sorted((key, int(value)) for key, value in issues.items() if value))
    result["status"] = "inconsistent" if result["issues"] else "incomplete" if incomplete else "consistent"


def _verify_asset(row, declared_hash, asset_root):
    """Never read a registry-supplied path outside an explicit asset root."""
    if asset_root is None or not row.get("asset_path") or not declared_hash:
        return False, None
    try:
        root = Path(asset_root).resolve(strict=True)
        path = (root / row["asset_path"]).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            return False, "asset_path_outside_root_or_not_file"
        with path.open("rb") as stream:
            observed = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError:
        return False, "asset_unavailable"
    return (True, None) if observed == declared_hash else (False, "asset_hash_mismatch")


def audit_photographs(path, *, participants=PARTICIPANTS, codes=DEFAULT_CODES, asset_root=None):
    """Check every planned person/code cell and its cross-person identity."""
    participants, codes = tuple(participants), tuple(codes)
    if not participants or not codes or len(set(participants)) != len(participants) or len(set(codes)) != len(codes):
        raise ValueError("Expected participant and code lists must be nonempty and unique")
    rows, result = _read_registry(Path(path), PHOTO_COLUMNS)
    result.update(expected_participants=len(participants), expected_codes=len(codes), expected_rows=len(participants) * len(codes),
                  observed_cells=0, missing_cells=len(participants) * len(codes), participants_with_complete_mapping=0,
                  hash_backed_rows=0, asset_bytes_verified_rows=0, registry_mapping_consistent=False,
                  physical_assets_verified=False, evidence_quality="unknown")
    if not rows:
        return result
    issues = Counter()
    cells, code_ids, code_hashes, id_codes, hash_codes = {}, defaultdict(set), defaultdict(set), defaultdict(set), defaultdict(set)
    for row in rows:
        participant, code = _positive_integer(row["participant"]), _positive_integer(row["code"])
        if participant not in participants:
            issues["unexpected_or_invalid_participant"] += 1
        if code not in codes:
            issues["unexpected_or_invalid_code"] += 1
        if participant not in participants or code not in codes:
            continue
        key = participant, code
        if key in cells:
            issues["duplicate_person_code_rows"] += 1
            continue
        if not row["physical_image_id"] or not row["evidence_ref"]:
            issues["missing_identity_or_evidence"] += 1
            continue
        physical_id = row["physical_image_id"]
        id_hash = _hash_value(physical_id)
        declared_hash = _hash_value(row.get("asset_sha256", "")) or id_hash
        if row.get("asset_sha256") and _hash_value(row["asset_sha256"]) is None:
            issues["invalid_asset_sha256"] += 1
        if id_hash and declared_hash != id_hash:
            issues["identity_and_asset_hash_disagree"] += 1
        normalized_id = f"sha256:{id_hash}" if id_hash else physical_id
        cells[key] = normalized_id
        code_ids[code].add(normalized_id)
        id_codes[normalized_id].add(code)
        if declared_hash:
            result["hash_backed_rows"] += 1
            code_hashes[code].add(declared_hash)
            hash_codes[declared_hash].add(code)
        verified, error = _verify_asset(row, declared_hash, asset_root)
        result["asset_bytes_verified_rows"] += int(verified)
        if error:
            issues[error] += 1
    issues["codes_with_conflicting_image_ids"] = sum(len(values) != 1 for values in code_ids.values())
    issues["codes_with_conflicting_asset_hashes"] = sum(len(values) != 1 for values in code_hashes.values())
    issues["image_ids_reused_across_codes"] = sum(len(values) > 1 for values in id_codes.values())
    issues["asset_hashes_reused_across_codes"] = sum(len(values) > 1 for values in hash_codes.values())
    result["observed_cells"] = len(cells)
    result["missing_cells"] = result["expected_rows"] - len(cells)
    result["participants_with_complete_mapping"] = sum(all((p, c) in cells for c in codes) for p in participants)
    _status(result, issues, incomplete=result["missing_cells"] > 0)
    result["registry_mapping_consistent"] = result["status"] == "consistent"
    result["physical_assets_verified"] = result["registry_mapping_consistent"] and result["asset_bytes_verified_rows"] == result["expected_rows"]
    if result["physical_assets_verified"]:
        result["evidence_quality"] = "local_asset_bytes_match_supplied_sha256"
    elif result["hash_backed_rows"] == result["expected_rows"]:
        result["evidence_quality"] = "sha256_backed_registry; asset_bytes_not_independently_verified"
    elif result["hash_backed_rows"]:
        result["evidence_quality"] = "mixed_ids_and_supplied_sha256; asset_identity_not_independently_verified"
    else:
        result["evidence_quality"] = "provider_ids_only; physical_identity_not_independently_verified"
    return result


def audit_sessions(path, *, participants=PARTICIPANTS, study_stimulus_set=DEFAULT_STIMULUS_SET, localiser_task="main"):
    """Count registry-supported repeat visits, never infer visits from filenames.

    Rows for other stimulus sets, including a separately labelled nine-object
    archive, cannot supply repeat visits for the sixteen-code study.
    """
    rows, result = _read_registry(Path(path), SESSION_COLUMNS)
    result.update(expected_participants=len(participants), study_rows=0, other_stimulus_set_rows=0,
                  participants_with_study_records=0, participants_without_study_records=len(participants),
                  participants_with_repeated_localiser_dates=0, participants_without_repeated_localiser_dates=0,
                  repeat_pairs=0, registry_supports_repeat_sessions=False, repeat_session_status="unknown",
                  source_documents_independently_verified=False, longitudinal_performance_established=False)
    if not rows:
        return result
    issues = Counter()
    seen, session_dates, localiser_dates, study_people = set(), defaultdict(set), defaultdict(dict), set()
    for row in rows:
        if not row["stimulus_set_id"]:
            issues["missing_stimulus_set"] += 1
            continue
        if row["stimulus_set_id"] != study_stimulus_set:
            result["other_stimulus_set_rows"] += 1
            continue
        result["study_rows"] += 1
        participant = _positive_integer(row["participant"])
        if participant not in participants:
            issues["unexpected_or_invalid_participant"] += 1
            continue
        if any(not row[key] for key in SESSION_COLUMNS):
            issues["missing_session_fields"] += 1
            continue
        try:
            acquired = date.fromisoformat(row["acquisition_date"])
            if acquired.isoformat() != row["acquisition_date"]:
                raise ValueError("Use ISO date syntax")
        except ValueError:
            issues["invalid_acquisition_date"] += 1
            continue
        key = participant, row["session_id"], row["task"]
        if key in seen:
            issues["duplicate_session_task_rows"] += 1
            continue
        seen.add(key)
        study_people.add(participant)
        session_dates[participant, row["session_id"]].add(acquired)
        if row["task"] == localiser_task:
            localiser_dates[participant][row["session_id"]] = acquired
    issues["sessions_with_conflicting_dates"] = sum(len(values) > 1 for values in session_dates.values())
    candidate_pairs = 0
    repeat_people = 0
    for visits in localiser_dates.values():
        dates = list(visits.values())
        pairs = sum(a != b for i, a in enumerate(dates) for b in dates[i + 1:])
        candidate_pairs += pairs
        repeat_people += int(pairs > 0)
    result.update(participants_with_study_records=len(study_people), participants_without_study_records=len(participants) - len(study_people),
                  participants_with_repeated_localiser_dates=repeat_people,
                  participants_without_repeated_localiser_dates=len(study_people) - repeat_people,
                  repeat_pairs=candidate_pairs)
    _status(result, issues)
    if result["status"] == "consistent" and result["study_rows"] == 0:
        result["status"] = "unknown"
    result["registry_supports_repeat_sessions"] = result["status"] == "consistent" and repeat_people > 0
    result["repeat_session_status"] = (
        "registry_supported_subset; source_documents_and_recording_links_unverified" if result["registry_supports_repeat_sessions"]
        else "not_established" if result["status"] != "unknown" else "unknown"
    )
    return result


def audit_registries(registry_dir, *, asset_root=None, study_stimulus_set=DEFAULT_STIMULUS_SET, localiser_task="main", codes=DEFAULT_CODES):
    directory = Path(registry_dir)
    photographs = audit_photographs(directory / "photograph_mapping.csv", asset_root=asset_root, codes=codes)
    sessions = audit_sessions(directory / "sessions.csv", study_stimulus_set=study_stimulus_set, localiser_task=localiser_task)
    statuses = {photographs["status"], sessions["status"]}
    status = next((value for value in ("inconsistent", "incomplete", "unknown", "consistent") if value in statuses), "unknown")
    return {
        "schema": 1, "status": status, "photographs": photographs, "sessions": sessions,
        "public_output": "aggregate_counts_status_and_registry_hashes_only",
        "claim_scope": "Registry checks do not verify acquisition order, upstream preprocessing, or longitudinal decoding performance.",
        "audit_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".provenance-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-dir", type=Path, default=Path(__file__).parents[1] / "configs/bush_meg/localiser_provenance")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, help="Optional private root for recomputing supplied asset SHA256 values")
    parser.add_argument("--study-stimulus-set-id", default=DEFAULT_STIMULUS_SET, help="Local registry key for the sixteen-code study, not a provider identifier")
    parser.add_argument("--localiser-task", default="main")
    parser.add_argument("--codes", type=int, nargs="+", default=list(DEFAULT_CODES), help="Exact exported code set; default 1 through 16")
    args = parser.parse_args(argv)
    if len(args.codes) != 16 or len(set(args.codes)) != 16 or min(args.codes) < 1:
        parser.error("Exactly sixteen unique positive stimulus codes are required")
    if not args.study_stimulus_set_id.strip() or not args.localiser_task.strip():
        parser.error("Stimulus-set and task keys cannot be empty")
    result = audit_registries(args.registry_dir, asset_root=args.asset_root, study_stimulus_set=args.study_stimulus_set_id,
                              localiser_task=args.localiser_task, codes=args.codes)
    _write_report(args.output, result)
    print(json.dumps({"status": result["status"], "photographs": result["photographs"]["status"], "sessions": result["sessions"]["status"]}))
    return 2 if result["status"] in {"inconsistent", "incomplete"} else 0


if __name__ == "__main__":
    raise SystemExit(main())
