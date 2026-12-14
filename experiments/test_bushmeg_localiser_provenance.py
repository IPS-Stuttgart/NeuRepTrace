"""Provenance evidence cannot be upgraded by incomplete rows or file counts."""

import csv
import hashlib
import json

import pytest

from bushmeg_localiser_design import PARTICIPANTS
from bushmeg_localiser_provenance import (
    DEFAULT_STIMULUS_SET, PHOTO_COLUMNS, SESSION_COLUMNS,
    audit_photographs, audit_registries, audit_sessions, main,
)


def write_rows(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def photograph_rows():
    return [dict(participant=pid, code=code, physical_image_id=f"PRIVATE-ASSET-{code}", evidence_ref="PRIVATE-SOURCE")
            for pid in PARTICIPANTS for code in range(1, 17)]


def session(*, session_id="PRIVATE-VISIT-A", acquired="2021-01-03", task="main", stimulus_set=DEFAULT_STIMULUS_SET):
    return dict(participant=PARTICIPANTS[0], session_id=session_id, acquisition_date=acquired, task=task,
                stimulus_set_id=stimulus_set, evidence_ref="PRIVATE-SESSION-SOURCE")


def test_missing_and_header_only_registries_stay_unknown_and_cli_succeeds(tmp_path, capsys):
    registry = tmp_path / "private"
    report = tmp_path / "public.json"
    assert main(["--registry-dir", str(registry), "--output", str(report)]) == 0
    absent = json.loads(report.read_text())
    assert absent["status"] == "unknown"
    assert absent["photographs"]["sha256"] is None
    assert absent["sessions"]["registry_supports_repeat_sessions"] is False
    write_rows(registry / "photograph_mapping.csv", PHOTO_COLUMNS, [])
    write_rows(registry / "sessions.csv", SESSION_COLUMNS, [])
    assert main(["--registry-dir", str(registry), "--output", str(report)]) == 0
    header_only = json.loads(report.read_text())
    assert header_only["status"] == "unknown"
    assert header_only["photographs"]["sha256"] is not None
    assert "private" not in capsys.readouterr().out


def test_complete_provider_mapping_is_consistent_but_assets_are_not_verified(tmp_path):
    path = tmp_path / "photograph_mapping.csv"
    rows = photograph_rows()
    write_rows(path, PHOTO_COLUMNS, rows)
    result = audit_photographs(path)
    assert result["status"] == "consistent"
    assert result["observed_cells"] == result["expected_rows"] == 23 * 16
    assert result["participants_with_complete_mapping"] == 23
    assert result["registry_mapping_consistent"] is True
    assert result["physical_assets_verified"] is False
    assert result["hash_backed_rows"] == 0
    assert "not_independently_verified" in result["evidence_quality"]
    assert "PRIVATE" not in json.dumps(result)


def test_partial_or_conflicting_mapping_never_passes_the_claim_gate(tmp_path):
    path = tmp_path / "photograph_mapping.csv"
    rows = photograph_rows()
    write_rows(path, PHOTO_COLUMNS, rows[:-1])
    result = audit_photographs(path)
    assert result["status"] == "incomplete" and result["missing_cells"] == 1
    assert result["registry_mapping_consistent"] is False
    rows[-1]["physical_image_id"] = rows[-2]["physical_image_id"]
    write_rows(path, PHOTO_COLUMNS, rows)
    result = audit_photographs(path)
    assert result["status"] == "inconsistent"
    assert result["issues"]["codes_with_conflicting_image_ids"] == 1
    assert result["issues"]["image_ids_reused_across_codes"] == 1
    assert result["physical_assets_verified"] is False


@pytest.mark.parametrize("change,issue", [
    ({"code": "1.0"}, "unexpected_or_invalid_code"),
    ({"code": 17}, "unexpected_or_invalid_code"),
    ({"participant": 5}, "unexpected_or_invalid_participant"),
    ({"physical_image_id": ""}, "missing_identity_or_evidence"),
    ({"evidence_ref": ""}, "missing_identity_or_evidence"),
])
def test_invalid_or_missing_registry_fields_do_not_establish_identity(tmp_path, change, issue):
    path = tmp_path / "photograph_mapping.csv"
    rows = photograph_rows()
    rows[0].update(change)
    write_rows(path, PHOTO_COLUMNS, rows)
    result = audit_photographs(path)
    assert result["status"] == "inconsistent"
    assert result["issues"][issue] == 1
    assert not result["registry_mapping_consistent"]


def test_duplicate_cells_and_malformed_csv_are_rejected_without_raw_output(tmp_path):
    path = tmp_path / "photograph_mapping.csv"
    rows = photograph_rows()
    write_rows(path, PHOTO_COLUMNS, rows + rows[:1])
    result = audit_photographs(path)
    assert result["issues"]["duplicate_person_code_rows"] == 1
    path.write_text("participant,code,physical_image_id,evidence_ref\n1,2,PRIVATE,PRIVATE,PRIVATE-EXTRA\n")
    result = audit_photographs(path)
    assert result["issues"] == {"malformed_rows": 1}
    assert "PRIVATE" not in json.dumps(result)


def test_declared_hashes_need_asset_bytes_for_independent_verification(tmp_path):
    path = tmp_path / "photograph_mapping.csv"
    assets = tmp_path / "private_assets"
    assets.mkdir()
    rows = photograph_rows()
    for code in range(1, 17):
        (assets / f"image-{code}.bin").write_bytes(f"synthetic-image-{code}".encode())
    for row in rows:
        asset = assets / f"image-{row['code']}.bin"
        row["asset_sha256"] = hashlib.sha256(asset.read_bytes()).hexdigest()
        row["asset_path"] = asset.name
    columns = (*PHOTO_COLUMNS, "asset_sha256", "asset_path")
    write_rows(path, columns, rows)
    declared = audit_photographs(path)
    assert declared["status"] == "consistent" and declared["hash_backed_rows"] == 368
    assert not declared["physical_assets_verified"]
    verified = audit_photographs(path, asset_root=assets)
    assert verified["physical_assets_verified"] and verified["asset_bytes_verified_rows"] == 368
    (assets / "image-3.bin").write_bytes(b"changed")
    changed = audit_photographs(path, asset_root=assets)
    assert changed["status"] == "inconsistent" and changed["issues"]["asset_hash_mismatch"] == 23
    assert not changed["physical_assets_verified"]


def test_hash_only_identifiers_are_recognized_and_conflicting_hashes_fail(tmp_path):
    path = tmp_path / "photograph_mapping.csv"
    rows = photograph_rows()
    for row in rows:
        row["physical_image_id"] = "sha256:" + hashlib.sha256(f"image-{row['code']}".encode()).hexdigest()
    write_rows(path, PHOTO_COLUMNS, rows)
    result = audit_photographs(path)
    assert result["status"] == "consistent" and result["hash_backed_rows"] == 368
    assert result["physical_assets_verified"] is False
    for row in rows:
        row["asset_sha256"] = row["physical_image_id"].removeprefix("sha256:")
    rows[0]["asset_sha256"] = "0" * 64
    write_rows(path, (*PHOTO_COLUMNS, "asset_sha256"), rows)
    result = audit_photographs(path)
    assert result["status"] == "inconsistent"
    assert result["issues"]["identity_and_asset_hash_disagree"] == 1


def test_asset_paths_cannot_escape_the_explicit_private_root(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    (tmp_path / "outside.bin").write_bytes(b"private")
    row = photograph_rows()[0]
    row.update(asset_sha256=hashlib.sha256(b"private").hexdigest(), asset_path="../outside.bin")
    path = tmp_path / "photograph_mapping.csv"
    write_rows(path, (*PHOTO_COLUMNS, "asset_sha256", "asset_path"), [row])
    result = audit_photographs(path, asset_root=assets)
    assert result["issues"]["asset_path_outside_root_or_not_file"] == 1
    assert result["asset_bytes_verified_rows"] == 0


def test_two_files_or_same_date_visits_do_not_establish_repeated_localisers(tmp_path):
    path = tmp_path / "sessions.csv"
    rows = [session(), session(task="cue"), session(session_id="PRIVATE-VISIT-B")]
    write_rows(path, SESSION_COLUMNS, rows)
    result = audit_sessions(path)
    assert result["status"] == "consistent"
    assert result["repeat_pairs"] == 0
    assert result["registry_supports_repeat_sessions"] is False
    rows[-1]["acquisition_date"] = "2021-02-04"
    write_rows(path, SESSION_COLUMNS, rows)
    result = audit_sessions(path)
    assert result["registry_supports_repeat_sessions"] is True
    assert result["participants_with_repeated_localiser_dates"] == result["repeat_pairs"] == 1
    assert result["participants_without_study_records"] == 22
    assert result["source_documents_independently_verified"] is False
    assert result["longitudinal_performance_established"] is False
    encoded = json.dumps(result)
    assert "PRIVATE" not in encoded and "2021" not in encoded


def test_nine_object_records_never_supply_sixteen_code_repeat_visits(tmp_path):
    path = tmp_path / "sessions.csv"
    rows = [session(stimulus_set="nine_object_archive"),
            session(session_id="PRIVATE-VISIT-B", acquired="2021-02-04", stimulus_set="nine_object_archive")]
    write_rows(path, SESSION_COLUMNS, rows)
    result = audit_sessions(path)
    assert result["status"] == "unknown" and result["other_stimulus_set_rows"] == 2
    assert result["registry_supports_repeat_sessions"] is False
    rows.append(session())
    write_rows(path, SESSION_COLUMNS, rows)
    result = audit_sessions(path)
    assert result["study_rows"] == 1 and result["repeat_pairs"] == 0
    assert result["registry_supports_repeat_sessions"] is False


@pytest.mark.parametrize("change,issue", [
    ({"acquisition_date": "2021-02-30"}, "invalid_acquisition_date"),
    ({"acquisition_date": "20210204"}, "invalid_acquisition_date"),
    ({"evidence_ref": ""}, "missing_session_fields"),
    ({"participant": 5}, "unexpected_or_invalid_participant"),
])
def test_bad_repeat_evidence_never_passes(tmp_path, change, issue):
    path = tmp_path / "sessions.csv"
    rows = [session(), session(session_id="PRIVATE-VISIT-B", acquired="2021-02-04")]
    rows[-1].update(change)
    write_rows(path, SESSION_COLUMNS, rows)
    result = audit_sessions(path)
    assert result["status"] == "inconsistent" and result["issues"][issue] == 1
    assert result["registry_supports_repeat_sessions"] is False


def test_conflicting_dates_for_one_visit_invalidate_otherwise_plausible_pairs(tmp_path):
    path = tmp_path / "sessions.csv"
    rows = [session(), session(task="cue", acquired="2021-01-04"),
            session(session_id="PRIVATE-VISIT-B", acquired="2021-02-04")]
    write_rows(path, SESSION_COLUMNS, rows)
    result = audit_sessions(path)
    assert result["issues"]["sessions_with_conflicting_dates"] == 1
    assert result["registry_supports_repeat_sessions"] is False


def test_cli_returns_nonzero_with_complete_public_diagnostic_for_bad_input(tmp_path, capsys):
    registry = tmp_path / "private"
    write_rows(registry / "photograph_mapping.csv", PHOTO_COLUMNS, photograph_rows()[:-1])
    output = tmp_path / "public.json"
    assert main(["--registry-dir", str(registry), "--output", str(output)]) == 2
    result = audit_registries(registry)
    assert json.loads(output.read_text()) == result
    assert result["status"] == "incomplete"
    assert "PRIVATE" not in output.read_text() + capsys.readouterr().out
