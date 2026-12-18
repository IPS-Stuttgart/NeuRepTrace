"""Read identifiers without turning 001 into 1 or a literal NA into a missing value."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

_IDENTIFIERS = frozenset({
    "subject", "participant", "session", "run", "group", "outer_test_groups", "fold",
    "sample_index", "sequence_id", "stream_id", "trial", "trial_id", "split_id",
    "calibration_fold", "decoder", "backend", "emission_mode", "mode", "source_file",
    "source_path", "preprocessing_hash", "model_hash", "true_class", "predicted_class",
})


def read_identifier_csv(
    path: str | Path, *, identifier_columns: Sequence[str] = (), sep: str = ",", metadata: bool = False
) -> pd.DataFrame:
    """Keep identifier and class names as written. Empty cells remain missing.

    A header pass discovers the class-name columns before numeric type inference.
    Numeric observations, including class indices, retain their inferred types.
    """
    columns = pd.read_csv(path, nrows=0, sep=sep).columns
    names = _IDENTIFIERS.union([identifier_columns] if isinstance(identifier_columns, str) else identifier_columns)
    # Observation keys can include numeric timestamps and class indices.
    # In raw metadata, users can instead declare those names as identifiers.
    if not metadata:
        names = names.difference({"time", "train_time", "test_time", "window_start", "window_stop", "true_label", "predicted_label", "seed"})
    identifiers = {
        column: str for column in columns
        if column in names or column.endswith("_id") or (column.startswith("class_") and column[6:].lstrip("+-").isdigit())
    }
    # Keep ordinary missing-value markers in measurements. In identifiers
    # only a truly empty field is missing.
    numeric_na = ["", "NA", "N/A", "NaN", "nan", "-NaN", "-nan", "<NA>", "n/a", "None", "NULL", "null", "#N/A", "#NA", "#N/A N/A", "-1.#IND", "-1.#QNAN", "1.#IND", "1.#QNAN"]
    na_values = {name: [""] if name in identifiers else numeric_na for name in columns}
    return pd.read_csv(path, sep=sep, dtype=identifiers, keep_default_na=False, na_values=na_values)


def read_metadata_csv(path: str | Path, *, identifier_columns: Sequence[str] = ()) -> pd.DataFrame:
    """Retain numeric metadata filters where an integer conversion round-trips exactly."""
    frame = read_identifier_csv(path, identifier_columns=identifier_columns, metadata=True)
    for name in frame.columns:
        if name not in _IDENTIFIERS and not name.endswith("_id") and name not in identifier_columns:
            continue
        values = frame[name]
        if values.empty or values.isna().any():
            continue
        numeric = pd.to_numeric(values, errors="coerce")
        if pd.api.types.is_integer_dtype(numeric) and numeric.astype(str).eq(values).all():
            frame[name] = numeric
    return frame
