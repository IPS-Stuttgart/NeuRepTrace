"""Environment and configuration diagnostics for NeuRepTrace installations."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import platform
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class DoctorCheck:
    """One diagnostic result emitted by the doctor command."""

    name: str
    status: str
    details: str
    required: bool = True


CORE_DEPENDENCIES: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("mne", "mne"),
    ("matplotlib", "matplotlib"),
    ("PyYAML", "yaml"),
    ("joblib", "joblib"),
)

OPTIONAL_DEPENDENCIES: tuple[tuple[str, str], ...] = (
    ("xgboost", "xgboost"),
    ("torch", "torch"),
    ("pytorch-lightning", "pytorch_lightning"),
    ("braindecode", "braindecode"),
)

MODULE_DISTRIBUTION_ALIASES: dict[str, str] = {
    module_name: distribution_name
    for distribution_name, module_name in CORE_DEPENDENCIES + OPTIONAL_DEPENDENCIES
}


def _distribution_version(distribution_name: str) -> str | None:
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _candidate_distribution_names_for_module(module_name: str) -> tuple[str, ...]:
    """Return plausible installed-distribution names for an import module."""

    root_module = module_name.partition(".")[0]
    candidates: list[str] = []
    for candidate in (
        MODULE_DISTRIBUTION_ALIASES.get(module_name),
        MODULE_DISTRIBUTION_ALIASES.get(root_module),
        module_name,
        root_module if root_module != module_name else None,
    ):
        if candidate:
            candidates.append(candidate)

    try:
        package_distributions = importlib.metadata.packages_distributions()
    except Exception:  # pragma: no cover - defensive against metadata backend failures
        package_distributions = {}
    for package_name in (module_name, root_module):
        candidates.extend(package_distributions.get(package_name, ()))

    return tuple(dict.fromkeys(candidates))


def _distribution_version_for_module(module_name: str) -> tuple[str | None, str | None]:
    """Return ``(distribution_name, version)`` for an import module when known."""

    for distribution_name in _candidate_distribution_names_for_module(module_name):
        version = _distribution_version(distribution_name)
        if version is not None:
            return distribution_name, version
    return None, None


def _import_module_for_diagnostics(module_name: str) -> tuple[bool, str | None]:
    """Import a module and return a compact diagnostic error when it fails."""

    try:
        importlib.import_module(module_name)
    except Exception as exc:  # pragma: no cover - exercised with monkeypatched imports
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def _check_python_version() -> DoctorCheck:
    version = sys.version_info
    version_text = f"{version.major}.{version.minor}.{version.micro}"
    if (3, 11) <= (version.major, version.minor) < (3, 15):
        return DoctorCheck("python", "ok", f"Python {version_text} on {platform.platform()}")
    return DoctorCheck("python", "error", f"Python {version_text} is unsupported; NeuRepTrace requires >=3.11,<3.15.")


def _check_neureptrace_package() -> DoctorCheck:
    try:
        import neureptrace
    except Exception as exc:  # pragma: no cover - defensive diagnostic path
        return DoctorCheck("neureptrace", "error", f"Could not import neureptrace: {exc}")

    version = getattr(neureptrace, "__version__", None) or _distribution_version("neureptrace") or "unknown"
    return DoctorCheck("neureptrace", "ok", f"importable, version {version}")


def _check_dependency(distribution_name: str, module_name: str, *, required: bool) -> DoctorCheck:
    version = _distribution_version(distribution_name)
    module_available, import_error = _import_module_for_diagnostics(module_name)
    name = f"dependency:{distribution_name}"
    if version is not None and module_available:
        return DoctorCheck(name, "ok", f"{distribution_name} {version}", required=required)
    if module_available:
        return DoctorCheck(name, "ok", f"{module_name} is importable; distribution metadata unavailable", required=required)

    status = "error" if required else "warning"
    kind = "required" if required else "optional"
    details = f"{kind} module '{module_name}' is not importable"
    if import_error:
        details += f": {import_error}"
    return DoctorCheck(name, status, details, required=required)


def _check_required_module(module_name: str) -> DoctorCheck:
    module_available, import_error = _import_module_for_diagnostics(module_name)
    if module_available:
        distribution_name, version = _distribution_version_for_module(module_name)
        details = (
            f"{module_name} is importable ({distribution_name} {version})"
            if distribution_name and version
            else f"{module_name} is importable"
        )
        return DoctorCheck(f"module:{module_name}", "ok", details)
    details = f"Required module '{module_name}' is not importable"
    if import_error:
        details += f": {import_error}"
    return DoctorCheck(f"module:{module_name}", "error", details)


def _check_dataset_config(path: Path, *, check_files: bool) -> DoctorCheck:
    try:
        from neureptrace.dataset_config import load_config, validate_dataset_config

        config = load_config(path)
        warnings = validate_dataset_config(config, base_dir=path.parent, check_files=check_files)
    except Exception as exc:
        return DoctorCheck(f"dataset-config:{path}", "error", str(exc))

    if warnings:
        return DoctorCheck(f"dataset-config:{path}", "warning", "valid; warnings: " + " | ".join(str(warning) for warning in warnings))
    return DoctorCheck(f"dataset-config:{path}", "ok", "valid")


def _split_entry_point_target(target: str) -> tuple[str, str]:
    module_name, separator, object_name = target.partition(":")
    if not module_name or not separator or not object_name:
        raise ValueError("entry-point target must have the form 'module:function'")
    return module_name, object_name


def _check_callable_target(check_name: str, target: str) -> DoctorCheck:
    try:
        module_name, object_name = _split_entry_point_target(target)
        module = importlib.import_module(module_name)
        resolved: Any = module
        for attribute in object_name.split("."):
            resolved = getattr(resolved, attribute)
    except Exception as exc:
        return DoctorCheck(check_name, "error", f"{target!r} could not be resolved: {exc}")

    if callable(resolved):
        return DoctorCheck(check_name, "ok", f"{target} is callable")
    return DoctorCheck(check_name, "error", f"{target!r} resolved to non-callable {type(resolved).__name__}")


def _neureptrace_console_entry_points() -> list[importlib.metadata.EntryPoint]:
    try:
        entry_points = importlib.metadata.entry_points(group="console_scripts")
    except TypeError:  # pragma: no cover - compatibility with older importlib.metadata APIs
        entry_points = importlib.metadata.entry_points().get("console_scripts", ())

    return sorted((entry_point for entry_point in entry_points if entry_point.name.startswith("neureptrace")), key=lambda entry_point: entry_point.name)


def _check_console_entry_points() -> list[DoctorCheck]:
    checks: list[DoctorCheck] = []
    entry_points = _neureptrace_console_entry_points()
    if not entry_points:
        return [DoctorCheck("entry-points:console", "warning", "No installed neureptrace console entry points were found", required=False)]

    for entry_point in entry_points:
        checks.append(_check_callable_target(f"entry-point:{entry_point.name}", entry_point.value))
    return checks


def _check_grouped_cli_commands() -> list[DoctorCheck]:
    try:
        from neureptrace.cli import COMMAND_MODULES
    except Exception as exc:
        return [DoctorCheck("entry-points:grouped-cli", "error", f"Could not import grouped CLI registry: {exc}")]

    checks: list[DoctorCheck] = []
    for command, module_name in sorted(COMMAND_MODULES.items()):
        checks.append(_check_callable_target(f"grouped-command:{command}", f"{module_name}:main"))
    return checks


def run_checks(
    *,
    include_optional: bool = True,
    required_modules: Iterable[str] = (),
    dataset_configs: Iterable[str | Path] = (),
    check_dataset_files: bool = False,
    check_entry_points: bool = False,
) -> list[DoctorCheck]:
    """Run environment and configuration diagnostics."""

    checks: list[DoctorCheck] = [
        _check_python_version(),
        _check_neureptrace_package(),
    ]

    checks.extend(_check_dependency(distribution_name, module_name, required=True) for distribution_name, module_name in CORE_DEPENDENCIES)

    if include_optional:
        checks.extend(_check_dependency(distribution_name, module_name, required=False) for distribution_name, module_name in OPTIONAL_DEPENDENCIES)

    seen_modules: set[str] = set()
    for module_name in required_modules:
        normalized = str(module_name).strip()
        if not normalized or normalized in seen_modules:
            continue
        seen_modules.add(normalized)
        checks.append(_check_required_module(normalized))

    for config_path in dataset_configs:
        checks.append(_check_dataset_config(Path(config_path), check_files=check_dataset_files))

    if check_entry_points:
        checks.extend(_check_console_entry_points())
        checks.extend(_check_grouped_cli_commands())

    return checks


def checks_to_jsonable(checks: Sequence[DoctorCheck]) -> list[dict[str, Any]]:
    """Return a stable JSON-compatible representation of checks."""

    return [asdict(check) for check in checks]


def summarize_checks(checks: Sequence[DoctorCheck]) -> Mapping[str, int]:
    """Count checks by status."""

    summary = {"ok": 0, "warning": 0, "error": 0}
    for check in checks:
        summary[check.status] = summary.get(check.status, 0) + 1
    return summary


def _format_check(check: DoctorCheck) -> str:
    prefix = {"ok": "OK", "warning": "WARN", "error": "FAIL"}.get(check.status, check.status.upper())
    required = "required" if check.required else "optional"
    return f"[{prefix}] {check.name} ({required}): {check.details}"


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for ``neureptrace doctor``."""

    parser = argparse.ArgumentParser(description="Check a NeuRepTrace installation and optional dataset configs.")
    parser.add_argument(
        "--dataset-config",
        action="append",
        default=[],
        metavar="PATH",
        help="Validate a NeuRepTrace YAML/JSON dataset config. Can be passed multiple times.",
    )
    parser.add_argument(
        "--check-dataset-files",
        action="store_true",
        help="Require files referenced by --dataset-config to exist.",
    )
    parser.add_argument(
        "--check-entry-points",
        action="store_true",
        help="Validate installed neureptrace console scripts and grouped CLI command targets.",
    )
    parser.add_argument(
        "--require-module",
        action="append",
        default=[],
        metavar="MODULE",
        help="Require an additional importable Python module. Can be passed multiple times.",
    )
    parser.add_argument(
        "--skip-optional",
        action="store_true",
        help="Skip optional ML dependency checks such as xgboost and torch.",
    )
    parser.add_argument(
        "--fail-on-warnings",
        action="store_true",
        help="Return a non-zero exit status when warnings are present.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of text.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run NeuRepTrace environment diagnostics."""

    parser = build_parser()
    args = parser.parse_args(argv)

    checks = run_checks(
        include_optional=not args.skip_optional,
        required_modules=args.require_module,
        dataset_configs=args.dataset_config,
        check_dataset_files=args.check_dataset_files,
        check_entry_points=args.check_entry_points,
    )
    summary = summarize_checks(checks)

    if args.json:
        print(
            json.dumps(
                {
                    "summary": dict(summary),
                    "checks": checks_to_jsonable(checks),
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        for check in checks:
            print(_format_check(check))
        print(f"Summary: {summary.get('ok', 0)} ok, {summary.get('warning', 0)} warning, {summary.get('error', 0)} error")

    if summary.get("error", 0):
        return 1
    if args.fail_on_warnings and summary.get("warning", 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())