"""Run time-resolved decoding from a dataset/workflow config."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from neureptrace.dataset_config import (
    _dataset_output_name,
    _scalar_dataset_name,
    apply_overrides,
    effective_config,
    expand_path,
    load_config,
    load_epoch_dataset_from_config,
    provenance_payload,
)
from neureptrace import mne_time_decode
from neureptrace.mne_time_decode_ensemble import (
    ENSEMBLE_DECODER,
    normalize_time_decode_decoder_name,
    run_time_resolved_decode as run_ensemble_time_resolved_decode,
)
from neureptrace.mne_time_decode import (
    DEFAULT_BASELINE_WINDOW,
    _normalize_integer,
    _normalize_nonnegative_float,
    _normalize_positive_float,
    _normalize_positive_int,
    _normalize_pseudo_label_confidence_threshold,
    _normalize_unit_interval_float,
)


DANN_DECODER_NAMES = {
    "dann",
    "domain_adversarial",
    "domain_adversarial_nn",
    "domain_adversarial_neural_network",
}


def _section(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name, {}) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Config section '{name}' must be a mapping.")
    return dict(value)


def _window_ms(
    preprocessing: Mapping[str, Any],
    *,
    key_ms: str,
    key_seconds: str,
    default: float,
) -> float:
    if key_ms in preprocessing:
        return _normalize_positive_float(preprocessing[key_ms], name=f"preprocessing.{key_ms}")
    if key_seconds in preprocessing:
        return _normalize_positive_float(preprocessing[key_seconds], name=f"preprocessing.{key_seconds}") * 1000.0
    return _normalize_positive_float(default, name=f"preprocessing.{key_ms}")


def _finite_float(value: Any, *, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite.")
    parsed = float(value)
    if not np.isfinite(parsed):
        raise ValueError(f"{name} must be finite.")
    return parsed


def _normalize_open_unit_interval(value: Any, *, name: str) -> float:
    parsed = _normalize_unit_interval_float(value, name=name)
    if parsed <= 0.0:
        raise ValueError(f"{name} must be finite in (0, 1).")
    return parsed


def _list_value(value: Any, *, name: str) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if text == "":
            return []
        if text.startswith("["):
            try:
                loaded = json.loads(text)
            except json.JSONDecodeError:
                loaded = None
            if loaded is None:
                if not text.endswith("]"):
                    raise ValueError(f"{name} must be a list, comma-separated string, or whitespace-separated string.")
                text = text[1:-1].strip()
                return [part.strip() for chunk in text.split(",") for part in chunk.split() if part.strip()]
            if not isinstance(loaded, list):
                raise ValueError(f"{name} must be a list, comma-separated string, or whitespace-separated string.")
            return loaded
        return [part.strip() for chunk in text.split(",") for part in chunk.split() if part.strip()]
    if isinstance(value, Sequence) and not isinstance(value, bytes):
        return list(value)
    return [value]


def _float_tuple(value: Any, *, name: str, length: int | None = None, allow_none: bool = False) -> tuple[float, ...] | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} cannot be null.")
    if isinstance(value, str) and value.strip().lower() in {"none", "null", "off", "false"}:
        if allow_none:
            return None
        raise ValueError(f"{name} cannot be disabled.")
    values = tuple(_finite_float(item, name=name) for item in _list_value(value, name=name))
    if length is not None and len(values) != length:
        raise ValueError(f"{name} must contain exactly {length} value(s).")
    return values


def _string_tuple(value: Any, *, name: str) -> tuple[str, ...]:
    values = tuple(str(item).strip() for item in _list_value(value, name=name) if str(item).strip())
    if not values:
        raise ValueError(f"{name} must contain at least one value.")
    return values


def _bool_value(value: Any, *, default: bool = False, name: str = "boolean value") -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value in {0, 1}:
            return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value.")


def _find_project_root(start: Path) -> Path:
    """Find a repository-like project root, falling back to the current directory."""

    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").exists() or (candidate / ".git").exists():
            return candidate
    return Path.cwd()


def _dataset_name(config: Mapping[str, Any]) -> str:
    """Return the configured dataset name, or an empty label when omitted."""

    return _scalar_dataset_name(_section(config, "dataset").get("name"))


def _dataset_output_token(config: Mapping[str, Any]) -> str:
    """Return a filesystem-safe token for output templates using ``{dataset}``."""

    return _dataset_output_name(config) or "dataset"


def _base_for_policy(config: Mapping[str, Any], *, config_dir: Path) -> Path:
    paths = _section(config, "paths")
    policy = str(
        paths.get("base", paths.get("relative_to", "cwd"))
    ).strip().lower().replace("-", "_")
    if policy in {"cwd", "current_working_directory"}:
        return Path.cwd()
    if policy == "config_dir":
        return config_dir
    if policy == "project_root":
        return _find_project_root(config_dir)
    raise ValueError("paths.base must be one of: cwd, config_dir, project_root.")


def _output_base_dir(config: Mapping[str, Any], *, config_dir: Path) -> Path:
    outputs = _section(config, "outputs")
    policy_base = _base_for_policy(config, config_dir=config_dir)
    name = _dataset_output_name(config)
    base = policy_base if name else config_dir
    base_dir = outputs.get("base_dir") or outputs.get("dir")
    if base_dir in {None, ""}:
        return base
    return expand_path(str(base_dir).format(dataset=name or "dataset"), base_dir=base)


def _resolve_output(
    config: Mapping[str, Any],
    *,
    config_dir: Path,
    key: str,
    default: str | None = None,
) -> Path | None:
    outputs = _section(config, "outputs")
    value = outputs.get(key, default)
    if value is None or value == "":
        return None
    dataset_name = _dataset_output_token(config)
    formatted = str(value).format(dataset=dataset_name)
    path = Path(formatted)
    if path.is_absolute():
        return path
    return _output_base_dir(config, config_dir=config_dir) / path


def _decode_kwargs(config: Mapping[str, Any], *, config_dir: Path) -> dict[str, Any]:
    preprocessing = _section(config, "preprocessing")
    decoding = _section(config, "decoding") or _section(config, "workflow")
    if "label_column" not in decoding:
        raise ValueError("decode-from-config requires decoding.label_column.")

    baseline_window = _float_tuple(
        preprocessing.get("baseline_window", DEFAULT_BASELINE_WINDOW),
        name="preprocessing.baseline_window",
        length=2,
        allow_none=True,
    )
    temporal_train_window = _float_tuple(
        decoding.get("temporal_train_window", preprocessing.get("temporal_train_window")),
        name="decoding.temporal_train_window",
        length=2,
        allow_none=True,
    )
    decode_window = _float_tuple(
        decoding.get("decode_window", preprocessing.get("decode_window")),
        name="decoding.decode_window",
        length=2,
        allow_none=True,
    )
    temporal_train_mode = decoding.get(
        "temporal_train_mode",
        preprocessing.get("temporal_train_mode"),
    )

    kwargs = {
        "label_column": decoding["label_column"],
        "group_column": decoding.get("group_column"),
        "dataset_name": _dataset_name(config),
        "out_path": _resolve_output(
            config,
            config_dir=config_dir,
            key="summary_csv",
            default="results/{dataset}_summary.csv",
        ),
        "picks": preprocessing.get("picks", "data"),
        "tmin": preprocessing.get("tmin"),
        "tmax": preprocessing.get("tmax"),
        "window_ms": _window_ms(
            preprocessing,
            key_ms="window_ms",
            key_seconds="window_size",
            default=20.0,
        ),
        "step_ms": _window_ms(
            preprocessing,
            key_ms="step_ms",
            key_seconds="window_step",
            default=10.0,
        ),
        "n_splits": _normalize_positive_int(decoding.get("n_splits", 5), name="decoding.n_splits"),
        "max_iter": _normalize_positive_int(decoding.get("max_iter", 1000), name="decoding.max_iter"),
        "decoder": decoding.get("decoder", decoding.get("classifier", "logistic")),
        "emission_mode": decoding.get("emission_mode", "calibrated"),
        "feature_preprocessor": decoding.get(
            "feature_preprocessor",
            preprocessing.get("feature_preprocessor", "none"),
        ),
        "pca_components": decoding.get(
            "pca_components",
            preprocessing.get("pca_components"),
        ),
        "normalization": preprocessing.get("normalization", "none"),
        "baseline_window": baseline_window,
        "tune_hyperparameters": _bool_value(decoding.get("tune_hyperparameters"), name="decoding.tune_hyperparameters"),
        "tuning_cv_splits": _normalize_positive_int(
            decoding.get("tuning_cv_splits", 3),
            name="decoding.tuning_cv_splits",
        ),
        "tuning_scoring": decoding.get("tuning_scoring", "accuracy"),
        "tuning_c_grid": decoding.get("tuning_c_grid"),
        "calibration_out_path": _resolve_output(
            config,
            config_dir=config_dir,
            key="calibration_csv",
        ),
        "calibration_bins": _normalize_positive_int(
            decoding.get("calibration_bins", 10),
            name="decoding.calibration_bins",
        ),
        "observation_out_path": _resolve_output(
            config,
            config_dir=config_dir,
            key="observations_csv",
        ),
        "subject": decoding.get("subject"),
        "decode_window": decode_window,
        "temporal_train_window": temporal_train_window,
        "time_decode_backend": decoding.get("time_decode_backend", "sklearn"),
        "class_prior_correction": decoding.get(
            "class_prior_correction",
            decoding.get("prior_correction", "none"),
        ),
        "source_calibration": decoding.get("source_calibration", "none"),
        "source_time_selection": decoding.get("source_time_selection", "none"),
        "source_time_selection_times": decoding.get("source_time_selection_times"),
        "source_time_selection_output_time": _finite_float(
            decoding.get("source_time_selection_output_time", 0.184),
            name="decoding.source_time_selection_output_time",
        ),
        "alignment_method": decoding.get("alignment_method", "none"),
        "alignment_anchor_mode": decoding.get("alignment_anchor_mode", "class_mean"),
        "alignment_anchor_column": decoding.get("alignment_anchor_column"),
        "alignment_repetition_cap": _normalize_positive_int(
            decoding.get("alignment_repetition_cap", 16),
            name="decoding.alignment_repetition_cap",
        ),
        "alignment_components": _normalize_positive_int(
            decoding.get("alignment_components", 64),
            name="decoding.alignment_components",
        ),
        "alignment_times": decoding.get("alignment_times"),
        "alignment_target_projection": decoding.get("alignment_target_projection", "group_projection"),
        "alignment_target_calibration_per_anchor": _normalize_positive_int(
            decoding.get("alignment_target_calibration_per_anchor", 1),
            name="decoding.alignment_target_calibration_per_anchor",
        ),
        "alignment_target_calibration_seed": _normalize_integer(
            decoding.get("alignment_target_calibration_seed", 13),
            name="decoding.alignment_target_calibration_seed",
            minimum=0,
        ),
        "label_shuffle_control": _bool_value(decoding.get("label_shuffle_control"), name="decoding.label_shuffle_control"),
        "label_shuffle_seed": _normalize_integer(
            decoding.get("label_shuffle_seed", 13),
            name="decoding.label_shuffle_seed",
            minimum=0,
        ),
        "pseudo_label_self_training": _bool_value(
            decoding.get("pseudo_label_self_training"),
            name="decoding.pseudo_label_self_training",
        ),
        "pseudo_label_confidence_threshold": _normalize_pseudo_label_confidence_threshold(
            decoding.get("pseudo_label_confidence_threshold", 0.90),
        ),
        "pseudo_label_max_iterations": _normalize_positive_int(
            decoding.get("pseudo_label_max_iterations", 5),
            name="decoding.pseudo_label_max_iterations",
        ),
        "pseudo_label_min_new": _normalize_positive_int(
            decoding.get("pseudo_label_min_new", 1),
            name="decoding.pseudo_label_min_new",
        ),
    }
    decoder_name = normalize_time_decode_decoder_name(str(kwargs["decoder"]))
    if decoder_name in DANN_DECODER_NAMES:
        kwargs.update(
            {
                "dann_hidden_units": _normalize_positive_int(
                    decoding.get("dann_hidden_units", 64),
                    name="decoding.dann_hidden_units",
                ),
                "dann_embedding_dim": _normalize_positive_int(
                    decoding.get("dann_embedding_dim", 32),
                    name="decoding.dann_embedding_dim",
                ),
                "dann_max_epochs": _normalize_positive_int(
                    decoding.get("dann_max_epochs", 80),
                    name="decoding.dann_max_epochs",
                ),
                "dann_batch_size": _normalize_positive_int(
                    decoding.get("dann_batch_size", 128),
                    name="decoding.dann_batch_size",
                ),
                "dann_learning_rate": _normalize_positive_float(
                    decoding.get("dann_learning_rate", 1e-3),
                    name="decoding.dann_learning_rate",
                ),
                "dann_weight_decay": _normalize_nonnegative_float(
                    decoding.get("dann_weight_decay", 1e-4),
                    name="decoding.dann_weight_decay",
                ),
                "dann_domain_loss_weight": _normalize_nonnegative_float(
                    decoding.get("dann_domain_loss_weight", 0.1),
                    name="decoding.dann_domain_loss_weight",
                ),
                "dann_validation_fraction": _normalize_open_unit_interval(
                    decoding.get("dann_validation_fraction", 0.1),
                    name="decoding.dann_validation_fraction",
                ),
                "dann_patience": _normalize_positive_int(
                    decoding.get("dann_patience", 10),
                    name="decoding.dann_patience",
                ),
                "dann_dropout": _normalize_unit_interval_float(
                    decoding.get("dann_dropout", 0.1),
                    name="decoding.dann_dropout",
                ),
                "dann_random_state": _normalize_integer(
                    decoding.get("dann_random_state", 13),
                    name="decoding.dann_random_state",
                    minimum=0,
                ),
                "dann_device": str(decoding.get("dann_device", "auto")),
            }
        )
    if temporal_train_mode is not None:
        kwargs["temporal_train_mode"] = temporal_train_mode
    if "outer_test_groups" in decoding or "outer_test_group" in decoding:
        outer_test_groups = decoding.get("outer_test_groups", decoding.get("outer_test_group"))
        if outer_test_groups is not None and outer_test_groups != "":
            kwargs["outer_test_groups"] = _string_tuple(
                outer_test_groups,
                name="decoding.outer_test_groups",
            )
    if normalize_time_decode_decoder_name(str(kwargs["decoder"])) == ENSEMBLE_DECODER:
        parsed_ensemble_source_decoders: tuple[str, ...] | None = None
        if "ensemble_source_decoders" in decoding or "ensemble_source_decoder" in decoding:
            ensemble_source_decoders = decoding.get("ensemble_source_decoders", decoding.get("ensemble_source_decoder"))
            if ensemble_source_decoders is not None and ensemble_source_decoders != "":
                parsed_ensemble_source_decoders = _string_tuple(
                    ensemble_source_decoders,
                    name="decoding.ensemble_source_decoders",
                )
                kwargs["ensemble_source_decoders"] = parsed_ensemble_source_decoders
        if "ensemble_weights" in decoding or "ensemble_weight" in decoding:
            ensemble_weights = decoding.get("ensemble_weights", decoding.get("ensemble_weight"))
            if ensemble_weights is not None and ensemble_weights != "":
                kwargs["ensemble_weights"] = _float_tuple(
                    ensemble_weights,
                    name="decoding.ensemble_weights",
                    length=len(parsed_ensemble_source_decoders) if parsed_ensemble_source_decoders is not None else None,
                )
        if "ensemble_baseline_window" in decoding:
            kwargs["ensemble_baseline_window"] = _float_tuple(
                decoding["ensemble_baseline_window"],
                name="decoding.ensemble_baseline_window",
                length=2,
                allow_none=True,
            )
        if "ensemble_baseline_group_columns" in decoding:
            kwargs["ensemble_baseline_group_columns"] = _string_tuple(
                decoding["ensemble_baseline_group_columns"],
                name="decoding.ensemble_baseline_group_columns",
            )
        if "ensemble_min_probability" in decoding:
            kwargs["ensemble_min_probability"] = _normalize_unit_interval_float(
                decoding["ensemble_min_probability"],
                name="decoding.ensemble_min_probability",
                include_one=True,
            )
        if "ensemble_source_temperatures" in decoding or "ensemble_source_temperature" in decoding:
            ensemble_source_temperatures = decoding.get(
                "ensemble_source_temperatures",
                decoding.get("ensemble_source_temperature"),
            )
            if ensemble_source_temperatures is not None and ensemble_source_temperatures != "":
                kwargs["ensemble_source_temperatures"] = _float_tuple(
                    ensemble_source_temperatures,
                    name="decoding.ensemble_source_temperatures",
                )
        if "ensemble_score_mode" in decoding:
            kwargs["ensemble_score_mode"] = str(decoding["ensemble_score_mode"])
        if "ensemble_source_baseline_debiasing" in decoding:
            kwargs["ensemble_source_baseline_debiasing"] = _bool_value(
                decoding["ensemble_source_baseline_debiasing"],
                name="decoding.ensemble_source_baseline_debiasing",
            )
    return kwargs


def _output_paths_from_kwargs(kwargs: Mapping[str, Any]) -> list[Path]:
    paths: list[Path] = []
    for key in ("out_path", "calibration_out_path", "observation_out_path"):
        value = kwargs.get(key)
        if value is not None:
            paths.append(Path(value))
    return paths


def _write_provenance_sidecars(
    config: Mapping[str, Any],
    *,
    config_path: Path,
    config_dir: Path,
    output_paths: Sequence[Path],
) -> None:
    outputs = _section(config, "outputs")
    if not _bool_value(outputs.get("provenance"), default=True, name="outputs.provenance"):
        return
    payload = provenance_payload(
        config,
        config_path=config_path,
        base_dir=config_dir,
        include_file_hashes=_bool_value(outputs.get("hash_input_files"), default=True, name="outputs.hash_input_files"),
    )
    for output_path in output_paths:
        sidecar = Path(str(output_path) + ".provenance.json")
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )


def _run_time_decode_in_memory(dataset, *, channel_type: str, kwargs: dict[str, Any]):
    """Run the existing MNE decoder without writing a temporary FIF file."""

    epochs = dataset.to_mne_epochs(channel_type=channel_type)
    metadata = dataset.metadata.reset_index(drop=True).copy()
    original_loader = mne_time_decode._load_epochs_and_metadata
    decoder_name = normalize_time_decode_decoder_name(str(kwargs.get("decoder", "")))
    runner = run_ensemble_time_resolved_decode if decoder_name == ENSEMBLE_DECODER else mne_time_decode.run_time_resolved_decode

    def _configured_loader(_epochs_path, _metadata_csv, **_kwargs):
        return epochs, metadata

    mne_time_decode._load_epochs_and_metadata = _configured_loader
    try:
        return runner(
            epochs_path=Path("<configured-in-memory-epochs>"),
            metadata_csv=None,
            **kwargs,
        )
    finally:
        mne_time_decode._load_epochs_and_metadata = original_loader


def run_decode_from_config(
    config_path: str | Path,
    *,
    overrides: Sequence[str] | None = None,
    write_provenance: bool | None = None,
):
    """Load a dataset config and run the configured time-resolved decoder."""

    config_path = Path(config_path)
    config = apply_overrides(load_config(config_path), overrides)
    if write_provenance is not None:
        config.setdefault("outputs", {})["provenance"] = bool(write_provenance)
    dataset = load_epoch_dataset_from_config(
        config,
        base_dir=config_path.parent,
        check_files=True,
    )
    channel_type = str(_section(config, "dataset").get("channel_type", "mag"))
    kwargs = _decode_kwargs(config, config_dir=config_path.parent)
    results = _run_time_decode_in_memory(dataset, channel_type=channel_type, kwargs=kwargs)
    _write_provenance_sidecars(
        config,
        config_path=config_path,
        config_dir=config_path.parent,
        output_paths=_output_paths_from_kwargs(kwargs),
    )
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run NeuRepTrace time-resolved decoding from a JSON/YAML config."
    )
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override a dotted config key, e.g. --set decoding.classifier=lda.",
    )
    parser.add_argument(
        "--print-effective-config",
        action="store_true",
        help="Print the effective config and exit without decoding.",
    )
    parser.add_argument(
        "--no-provenance",
        action="store_true",
        help="Do not write .provenance.json sidecars next to output CSVs.",
    )
    args = parser.parse_args(argv)

    config = apply_overrides(load_config(args.config), args.overrides)
    if args.print_effective_config:
        print(
            json.dumps(
                effective_config(config, base_dir=args.config.parent),
                indent=2,
                sort_keys=True,
                default=str,
            )
        )
        return 0

    results = run_decode_from_config(
        args.config,
        overrides=args.overrides,
        write_provenance=not args.no_provenance,
    )
    print(f"Wrote {len(results)} decoding rows from {args.config}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
