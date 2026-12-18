"""Guard the boundary between testing a pull request and publishing a wheel."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "tags-and-github-release.yml"


def _workflow():
    # Keep GitHub's "on" key and expression strings as written.
    return yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_pull_requests_check_the_wheel_without_publish_permissions():
    workflow = _workflow()
    assert {"opened", "synchronize", "reopened"} <= set(workflow["on"]["pull_request"]["types"])
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    for name in ("check_version_tag", "verify_wheel"):
        assert jobs[name].get("permissions", workflow["permissions"]) == {"contents": "read"}
    release = jobs["release"]
    assert release["if"] == "${{ github.event_name == 'workflow_dispatch' || github.event.pull_request.merged == true }}"
    assert "verify_wheel" in release["needs"]


def test_release_consumes_the_tested_artifact_and_respects_dry_run():
    workflow = _workflow()
    assert workflow["on"]["workflow_dispatch"]["inputs"]["dry_run"]["default"] == "true"
    jobs = workflow["jobs"]
    checks = jobs["verify_wheel"]["steps"]
    release = jobs["release"]["steps"]
    (upload,) = [step for step in checks if step.get("uses", "").startswith("actions/upload-artifact@")]
    (download,) = [step for step in release if step.get("uses", "").startswith("actions/download-artifact@")]
    (tag,) = [step for step in release if "git push" in step.get("run", "")]
    (publish,) = [step for step in release if step.get("id") == "create_release"]

    assert upload["with"]["name"] == download["with"]["name"]
    assert release.index(download) < release.index(tag) < release.index(publish)
    assert tag["if"] == publish["if"] == "${{ env.DRY_RUN != 'true' }}"
    assert not any("git push" in step.get("run", "") for step in checks)
    (smoke,) = [step for step in checks if "neureptrace demo" in step.get("run", "")]
    assert checks.index(smoke) < checks.index(upload)
    assert "python -m pytest" in smoke["run"]
    assert "entry.load()" in smoke["run"]


@pytest.mark.parametrize("path", sorted((WORKFLOW.parents[1] / "release-notes").glob("*.md")), ids=lambda path: path.stem)
def test_release_uses_versioned_notes_before_requesting_generated_history(tmp_path, path):
    version = path.stem
    relative = path.relative_to(WORKFLOW.parents[2])
    source = path.read_bytes()
    (tmp_path / relative.parent).mkdir(parents=True)
    (tmp_path / relative).write_bytes(source)
    steps = _workflow()["jobs"]["release"]["steps"]
    (step,) = [row for row in steps if "releases/generate-notes" in row.get("run", "")]
    code = step["run"].split("python - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={**os.environ, "VERSION": version}, check=True)
    notes = (tmp_path / "RELEASE_NOTES.md").read_text(encoding="utf-8")
    assert notes == source.decode("utf-8").replace("\r\n", "\n")
    assert f"...{version}" in notes
