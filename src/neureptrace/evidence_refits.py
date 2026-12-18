"""Monte Carlo refits from exchangeable whole-trial label assignments."""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from neureptrace import neural_decode
from neureptrace.dataset_config import apply_overrides, load_config, load_epoch_dataset_from_config
from neureptrace.decode_from_config import _section
from neureptrace.evidence_scores import ANALYSIS_SETTINGS
from neureptrace.io.dataset import EpochDataset
from neureptrace.loso_time_decode import _filter_mask, _infer_group_column
from neureptrace.mne_time_decode import _normalize_integer
from neureptrace.observations import ProbabilityObservationTable, stable_hash

Refits = tuple[ProbabilityObservationTable, Iterator[ProbabilityObservationTable], dict]


def _blocks(metadata, label, group, columns, trial_filter, trial_id):
    if isinstance(columns, str) or not isinstance(columns, Sequence) or any(not isinstance(c, str) or not c.strip() for c in columns):
        raise ValueError("block_columns must be a sequence of metadata column names.")
    keys = [group, *columns]
    if len(keys) != len(set(keys)):
        raise ValueError("Use distinct block_columns. The subject column is always included.")
    if not label or label in keys or label == trial_id:
        raise ValueError("Supply a label_column distinct from subject, block and trial ID columns.")
    if isinstance(trial_filter, Mapping) and label in trial_filter:
        raise ValueError("trial_filter must be independent of label_column.")
    mask = _filter_mask(metadata, trial_filter, name="trial_filter")
    selected = metadata.loc[mask]
    if selected.empty:
        raise ValueError("No trials selected for refitting.")
    for column in [label, *keys, *([trial_id] if trial_id is not None else [])]:
        if column not in selected or selected[column].isna().any() or selected[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Require complete metadata for column {column!r}.")
    if trial_id is not None and selected.duplicated([group, trial_id]).any():
        raise ValueError("Each trial identifier must occur only once per subject.")
    if selected[group].astype(str).str.strip().nunique() != selected[group].nunique():
        raise ValueError("Subject identifiers must be distinct when converted to strings.")
    # Group indices are relative to the selected rows. Map back to original
    # epoch indices for both the shuffle and the held-out identity checks.
    indices = np.flatnonzero(mask)
    grouped = selected.groupby(keys, sort=False, observed=True)
    blocks = [indices[rows] for rows in grouped.indices.values()]
    movable = [rows for rows in blocks if metadata[label].iloc[rows].nunique() > 1]
    if not movable:
        raise ValueError("No exchangeability block has at least two distinct labels.")
    return indices, blocks, movable


def _evaluation_grid(table, metadata, indices, label, group, model_seed):
    """Check assigned labels and trial identities independently of predictions."""
    if not isinstance(table, ProbabilityObservationTable) or table.frame.empty:
        raise ValueError("fit_predict must return a nonempty ProbabilityObservationTable.")
    frame = table.frame
    classes = [f"class_{i}" for i in range(len(table.probability_columns))]
    key = ["sample_index", "decoder", "backend", "emission_mode", "train_time", "test_time"]
    required = {"subject", "fold", "seed", "split_id", "true_label", *key, *classes}
    if missing := required - set(frame):
        raise ValueError(f"Missing held-out trial fields {sorted(missing)}.")
    rows = pd.to_numeric(frame.sample_index, errors="coerce")
    if not rows.isin(indices).all():
        raise ValueError("sample_index must identify an original selected epoch.")
    assigned = metadata.iloc[rows.to_numpy(dtype=int)]
    if not np.array_equal(assigned[group].astype(str).to_numpy(), frame.subject.astype(str).to_numpy()):
        raise ValueError("Held-out subjects disagree with epoch metadata.")
    if not pd.to_numeric(frame.seed, errors="coerce").eq(model_seed).all():
        raise ValueError("Each observation must carry the fixed model_seed.")
    codes = pd.to_numeric(frame.true_label, errors="coerce")
    if not codes.isin(range(len(classes))).all():
        raise ValueError("true_label must index the supplied class names.")
    names = frame[classes].astype(str)
    order = names.iloc[0].to_numpy()
    if names.nunique().ne(1).any() or len(set(order)) != len(order) or set(order) != set(metadata[label].iloc[indices].astype(str)):
        raise ValueError("Use consistent class names matching the selected labels.")
    truth = order[codes.to_numpy(dtype=int)]
    if not np.array_equal(assigned[label].astype(str).to_numpy(), truth) or ("true_class" in frame and not np.array_equal(frame.true_class.astype(str), truth)):
        raise ValueError("Held-out labels disagree with the current trial assignment.")
    key.extend(c for c in ("mode", "label_shuffle_control") if c in frame)
    if frame.duplicated(key).any():
        raise ValueError("Duplicate held-out trial within the same decoder, emission and time cell.")
    extra = [c for c in ("subject", "session", "fold", "split_id", "time", "window_start", "window_stop") if c in frame]
    extra.extend(c for c in ANALYSIS_SETTINGS if c in frame)
    return frame[key + extra + classes].sort_values(key).reset_index(drop=True)


def permutation_refits(
    dataset: EpochDataset,
    fit_predict: Callable[[EpochDataset, int], ProbabilityObservationTable],
    *,
    label_column: str,
    group_column: str,
    n_permutations: int,
    model_seed: int = 13,
    permutation_seed: int = 0,
    block_columns: Sequence[str] = (),
    trial_filter: Mapping | None = None,
    trial_id_column: str | None = None,
) -> Refits:
    """Run the observed pipeline and stream independently randomized refits.

    One epoch must represent one exchangeable trial. The callback receives the
    whole dataset with reassigned labels and a fixed estimator seed. It must
    apply the same filter, rerun all supervised steps and return held-out rows
    indexed by original epoch position. The mutable manifest records each
    assignment as the returned iterator is consumed.
    """
    n_permutations = _normalize_integer(n_permutations, name="n_permutations", minimum=1)
    permutation_seed = _normalize_integer(permutation_seed, name="permutation_seed", minimum=0)
    model_seed = _normalize_integer(model_seed, name="model_seed", minimum=0)
    metadata = dataset.metadata.copy()
    indices, blocks, movable = _blocks(metadata, label_column, group_column, block_columns, trial_filter, trial_id_column)
    original = np.arange(len(metadata))
    rng = np.random.default_rng(permutation_seed)
    data, times = dataset.data.view(), dataset.times.view()
    data.flags.writeable = times.flags.writeable = False

    def refit(order):
        assigned = metadata.copy()
        assigned[label_column] = metadata[label_column].iloc[order].array
        table = fit_predict(replace(dataset, metadata=assigned, data=data, times=times), model_seed)
        grid = _evaluation_grid(table, assigned, indices, label_column, group_column, model_seed)
        digest = stable_hash(assigned[label_column].iloc[indices].tolist(), length=64)
        return table, grid, digest

    observed, reference, observed_hash = refit(original)
    # Hash selected epochs in recording order without copying the recording.
    signal = hashlib.sha256()
    for row in indices:
        signal.update(np.ascontiguousarray(data[row]))
    manifest = {
        "method": "blocked_trial_label_permutation_refit",
        "sampling": "independent_with_replacement_including_identity",
        "n_permutations": n_permutations,
        "model_seed": model_seed,
        "permutation_seed": permutation_seed,
        "label_column": label_column,
        "group_column": group_column,
        "trial_id_column": trial_id_column,
        "block_columns": [group_column, *block_columns],
        "n_selected_trials": len(indices),
        "n_blocks": len(blocks),
        "n_movable_blocks": len(movable),
        "signal_hash": signal.hexdigest(),
        "axis_hash": stable_hash([dataset.channel_names, times.tolist()], length=64),
        "partition_hash": stable_hash([rows.tolist() for rows in blocks], length=64),
        "trial_filter_hash": stable_hash(trial_filter, length=64),
        "observed_label_hash": observed_hash,
        "permutation_label_hashes": [],
    }

    def draws():
        for draw in range(n_permutations):
            order = original.copy()
            for rows in movable:
                order[rows] = rng.permutation(rows)
            null, grid, digest = refit(order)
            if not reference.equals(grid):
                raise ValueError(f"Permutation {draw + 1} changed the held-out trials, folds, decoders, classes, analysis settings or time grid.")
            manifest["permutation_label_hashes"].append(digest)
            yield null

    return observed, draws(), manifest


def neural_refits(
    config_path: str | Path,
    *,
    n_permutations: int,
    permutation_seed: int = 0,
    block_columns: Sequence[str] = (),
    overrides: Sequence[str] = (),
) -> Refits:
    """Refit the configured decoder pipeline under a blocked label null."""
    path = Path(config_path)
    config = apply_overrides(load_config(path), overrides)
    decoding = _section(config, "decoding")
    options = neural_decode._neural_options(config, argparse.Namespace(config=path))
    protocol = options.get("protocol", "loso")
    run = options.get("run_column")
    calibration = options.get("calibration", "none")
    if protocol != "loso" and not run:
        raise ValueError("Within-subject and paired refits require neural.run_column to keep evaluation trials fixed.")
    if protocol == "p3-target" and calibration == "temperature":
        raise ValueError("p3-target temperature calibration cannot guarantee a complete calibration run under permutation.")
    if run and run not in block_columns:
        block_columns = (*block_columns, run)
    # Block IDs may come from the command line, outside the dataset config.
    # Collapsing them during CSV inference would change the permutation null.
    dataset = load_epoch_dataset_from_config(
        config, base_dir=path.parent, check_files=True, identifier_columns=block_columns,
    )
    model_seed = options.pop("seed", 13)
    labels = dict(
        label_column=decoding.get("label_column"),
        group_column=_infer_group_column(dataset.metadata, decoding.get("group_column")),
        trial_filter=decoding.get("trial_filter"),
    )

    def fit_predict(epochs, seed):
        _, observations = neural_decode.evaluate_neural_decoders(epochs, **labels, **options, seed=seed)
        return observations

    observed, draws, manifest = permutation_refits(
        dataset,
        fit_predict,
        **labels,
        n_permutations=n_permutations,
        model_seed=model_seed,
        permutation_seed=permutation_seed,
        block_columns=block_columns,
        trial_id_column=options.get("trial_id_column"),
    )
    manifest.update(protocol=protocol, calibration=calibration, run_column=run, config_hash=stable_hash(config, length=64))
    return observed, draws, manifest
