"""Content-checked completion records for manifest benchmark stages."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from tempfile import NamedTemporaryFile

import neureptrace
from neureptrace.observations import stable_hash


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _runtime_hash() -> str:
    # Source hashes also cover editable installs and uncommitted changes.
    root = Path(__file__).parent
    sources = {path.relative_to(root).as_posix(): _sha256(path) for path in root.rglob("*.py")}
    versions = {}
    for package in (
        "joblib", "mne", "numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl",
        "xgboost", "torch", "pytorch-lightning", "braindecode", "huggingface-hub", "safetensors",
    ):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return stable_hash((neureptrace.__version__, sys.version, versions, sources), length=64)


def epoch_files(path: Path) -> list[Path]:
    """Include MNE's Neuromag and BIDS split FIF siblings in the input hash."""
    if not path.is_file():
        return [path]
    split = re.search(r"_split-\d+_", path.name)
    if split:
        pattern = re.escape(path.name[:split.start()]) + r"_split-\d+_" + re.escape(path.name[split.end():])
    else:
        pattern = re.escape(path.stem) + r"-\d+" + re.escape(path.suffix)
    return [path, *sorted(p for p in path.parent.iterdir() if p != path and re.fullmatch(pattern, p.name))]


def _write_record(path: Path, record: dict) -> None:
    # Publish last, on the same filesystem. A crash before replace is a miss.
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(json.dumps(record, sort_keys=True).encode("utf-8"))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class BenchmarkResume:
    """One invocation. Only reuse a stage if its whole output set still matches."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.runtime = _runtime_hash()
        self._inputs: dict[tuple, str] = {}

    def _input_hash(self, path: Path) -> str:
        # Share large, unchanged epoch hashes across decoders in *this* run.
        # Never use timestamps to authorize a hit from an earlier invocation.
        stat = path.stat()
        key = (path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if key not in self._inputs:
            self._inputs[key] = _sha256(path)
        return self._inputs[key]

    @contextmanager
    def stage(
        self, name: str, *, options: object, inputs: Sequence[Path], outputs: Sequence[Path]
    ) -> Iterator[bool]:
        """Yield whether to run. Exceptions leave no completion record."""
        marker = outputs[0].with_name(outputs[0].name + ".resume.json")
        input_paths = [path.resolve() for path in inputs]
        output_paths = [path.resolve() for path in outputs]
        readable = all(path.is_file() for path in input_paths)
        inputs_with_hashes = [(p, self._input_hash(p)) for p in input_paths] if readable else None
        request = stable_hash((name, self.runtime, options, inputs_with_hashes, output_paths), length=64)
        if self.enabled and readable and marker.is_file():
            try:
                record = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                record = None
            if (
                isinstance(record, dict)
                and record.get("request") == request
                and all(p.is_file() and p.stat().st_size for p in output_paths)
                and record.get("outputs") == [_sha256(p) for p in output_paths]
            ):
                yield False
                return

        # Invalidate even for a forced refresh. A decoder may write several
        # CSVs before raising, or fail before modifying the old files at all.
        marker.unlink(missing_ok=True)
        yield True
        if not readable:
            return
        if not all(p.is_file() and p.stat().st_size for p in output_paths):
            raise RuntimeError(f"Incomplete outputs for benchmark stage {name!r}.")
        _write_record(marker, {"request": request, "outputs": [_sha256(p) for p in output_paths]})
