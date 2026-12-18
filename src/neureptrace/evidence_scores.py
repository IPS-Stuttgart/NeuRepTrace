"""Score matched held-out forecasts in bits per trial and derive paired temporal effects."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from neureptrace.observation_schema import probability_columns, validate_probability_observations
from neureptrace.observations import stable_hash
from neureptrace.results import SUMMARY_GROUP_COLUMNS

CONDITION = ["decoder", "backend", "emission_mode", "mode", "split_id", "seed", "label_shuffle_control"]
# Fit-specific hashes, calibration parameters and tuned values can change on a
# refit. Declared analysis choices must stay fixed for a given condition.
ANALYSIS_SETTINGS = tuple(
    name
    for name in (*SUMMARY_GROUP_COLUMNS, "label_column", "task", "normalization", "protocol", "shots", "calibration")
    if name not in CONDITION
)
TRIAL = ["subject", "session", "sample_index"]
KEY = [*TRIAL, "time"]
SUPPORT = ["window_start", "window_stop"]
TOL = 1e-6


@dataclass
class EvidenceScores:
    """One participant per matrix row, in the order of subjects, one column per endpoint."""

    subjects: list[str]
    endpoints: pd.DataFrame
    effects: np.ndarray
    timecourse: pd.DataFrame
    audit: dict


def _text(frame, column):
    return frame[column].astype("string").fillna("").str.strip().astype(str) if column in frame else pd.Series("", index=frame.index)


def _validated(frame):
    frame = frame.reset_index(drop=True).copy()
    if frame.empty:
        raise ValueError("No held-out forecasts.")
    probs = probability_columns(frame)
    if len(probs) < 2 or probs != [f"prob_class_{i}" for i in range(len(probs))]:
        raise ValueError("Require consecutive prob_class_0, prob_class_1, ... columns.")
    if _text(frame, "stream_id").ne("").any():
        raise ValueError("Evidence requires discrete, labeled trials. Continuous streams need a different sampling design.")
    for name in [*TRIAL, *CONDITION, "fold", "model_hash", "preprocessing_hash"]:
        frame[name] = _text(frame, name)
        if name not in ("session", "mode", "label_shuffle_control") and frame[name].eq("").any():
            raise ValueError(f"Require a nonempty {name} for every forecast.")
    validate_probability_observations(frame, profile="canonical", probability_tolerance=TOL).raise_for_errors()
    frame[probs] = frame[probs].astype(float)
    p = frame[probs].to_numpy()
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be finite and in [0, 1].")
    classes = []
    for i in range(len(probs)):
        names = _text(frame, f"class_{i}").unique()
        if len(names) != 1 or not names[0] or names[0] in classes:
            raise ValueError("Require a complete, unique and stable class_0, class_1, ... mapping.")
        classes.append(str(names[0]))
    truth = pd.to_numeric(_text(frame, "true_label"), errors="coerce")
    if not truth.isin(range(len(classes))).all():
        raise ValueError("Every true_label must be a valid class index.")
    frame["true_label"] = truth.astype(int)
    if "true_class" in frame and not (_text(frame, "true_class") == np.array(classes)[frame.true_label]).all():
        raise ValueError("true_class disagrees with the class mapping.")
    frame["time"] = frame.time.astype(float)
    frame["train_time"] = frame.train_time.astype(float)
    if any(_text(frame, col).ne("").any() for col in SUPPORT):
        for name in SUPPORT:
            frame[name] = pd.to_numeric(_text(frame, name), errors="coerce").astype(float)
        if not np.isfinite(frame[SUPPORT]).all().all() or (frame.window_start > frame.window_stop).any():
            raise ValueError("Require complete, ordered window_start and window_stop.")
        if ((frame.time < frame.window_start - TOL) | (frame.time > frame.window_stop + TOL)).any():
            raise ValueError("Forecast time falls outside its test window.")
    else:
        frame[SUPPORT] = np.nan
    # Fold-local hashes can legitimately vary. Explicit analysis settings
    # such as input features must still describe one pipeline per condition.
    extra = [c for c in ANALYSIS_SETTINGS if c in frame]
    if extra and (frame.groupby(CONDITION)[extra].nunique(dropna=False) > 1).any().any():
        raise ValueError("Mixed analysis settings within a decoder condition. Supply one configuration per condition.")
    if frame.duplicated([*CONDITION, *KEY]).any():
        raise ValueError("Duplicate forecasts for a trial and time. Folds and training times cannot be counted as extra trials.")
    if (frame.groupby(TRIAL)[["fold", "true_label"]].nunique() > 1).any().any():
        raise ValueError("Each trial must keep the same fold and true_label across times and conditions.")
    if (frame.groupby("time")[SUPPORT].nunique() > 1).any().any():
        raise ValueError("Inconsistent test window support at a given time.")
    if (frame.groupby([*CONDITION, "time"]).train_time.nunique() > 1).any():
        raise ValueError("Do not pool different training times at the same test time within a condition.")
    if (frame.groupby([*CONDITION, "subject", "fold", "time"])[["model_hash", "preprocessing_hash"]].nunique() > 1).any().any():
        raise ValueError("Mixed model/preprocessing hashes within a held-out fold and time.")
    return frame, probs, classes


def _analysis_settings(frame):
    """Record the already checked, constant settings for one decoder condition."""
    settings = {}
    for name in ANALYSIS_SETTINGS:
        if name in frame:
            value = frame[name].iloc[0]
            settings[name] = None if pd.isna(value) or value == "" else str(value)
    return settings


def _matched(left, right):
    if not left[KEY + ["true_label", "fold"]].equals(right[KEY + ["true_label", "fold"]]):
        raise ValueError("Forecasts must match on subject, session, sample_index, time, true_label and fold.")
    if not left[SUPPORT].equals(right[SUPPORT]):
        raise ValueError("Forecasts must have matched test window support.")


def _probabilities(values, floor):
    safe = np.maximum(values, floor)
    return safe / safe.sum(axis=1, keepdims=True), int(np.sum(values < floor))


def _groups(classes, class_groups):
    if class_groups is None:
        return None
    if not isinstance(class_groups, Mapping) or set(class_groups) != set(classes):
        raise ValueError("class_groups must map every class name, and only those names, to a group.")
    names = [class_groups[c] for c in classes]
    if any(not isinstance(name, str) or not name.strip() for name in names) or not 1 < len(set(names)) < len(classes):
        raise ValueError("Specify at least two named groups with at least one non-singleton group.")
    return np.array(names)


def _score_trials(frame, p, q, groups):
    y = frame.true_label.to_numpy()
    index = (np.arange(len(y)), y)
    loss, reference = -np.log2(p[index]), -np.log2(q[index])
    # In the difference of multiclass Brier losses the one-hot norm cancels.
    brier = ((q - p) * (q + p)).sum(axis=1) + 2 * (p[index] - q[index])
    scores = frame[["subject", "time"]].assign(loss_bits=loss, reference_loss_bits=reference, brier_gain=brier, total=reference - loss)
    if groups is not None:
        mask = groups[None, :] == groups[y, None]
        scores["between"] = np.log2((p * mask).sum(axis=1)) - np.log2((q * mask).sum(axis=1))
        scores["within"] = scores["total"] - scores["between"]
    return scores.groupby(["subject", "time"], as_index=False).mean()


def _plan(grid, windows, contrasts, include_times):
    """Select entire test bins. Never count overlapping predictions as independent events."""
    points = []
    bins = {}
    times = grid.time.to_numpy()
    if include_times or not windows:
        for i, t in enumerate(times):
            points.append((dict(kind="time", name=f"{t!s}", time=t), [i], []))
    for name, start, stop in windows:
        if not isinstance(name, str) or not name.strip() or name in bins or not np.isfinite([start, stop]).all() or start > stop:
            raise ValueError("Use unique, nonempty window names and finite, ordered bounds.")
        if grid.window_start.isna().any():
            raise ValueError("Window analyses require recorded test window_start and window_stop.")
        selected = np.flatnonzero((grid.window_start >= start - 1e-12) & (grid.window_stop <= stop + 1e-12)).tolist()
        if not selected:
            raise ValueError(f"No test bins fully contained in window {name!r}.")
        bins[name] = selected
        points.append((dict(kind="window", name=name, time=np.nan), selected, []))
    for left, right in contrasts:
        if left not in bins or right not in bins or bins[left] == bins[right]:
            raise ValueError("Contrast two named windows with distinct test bins.")
        points.append((dict(kind="contrast", name=f"{left} - {right}", time=np.nan), bins[left], bins[right]))
    return points


def score_evidence(
    observations: pd.DataFrame,
    *,
    prior: Sequence[float] | None = None,
    reference: pd.DataFrame | None = None,
    reference_decoder: str | None = None,
    class_groups: Mapping[str, str] | None = None,
    windows: Sequence[tuple[str, float, float]] = (),
    contrasts: Sequence[tuple[str, str]] = (),
    include_times: bool = False,
    floor: float = 1e-12,
) -> EvidenceScores:
    """Compute gain relative to uniform, a fixed prior, or matched out-of-fold forecasts."""
    if sum(item is not None for item in (prior, reference, reference_decoder)) > 1:
        raise ValueError("Choose exactly one type of reference.")
    frame, probs, classes = _validated(observations)
    groups = _groups(classes, class_groups)
    k = len(probs)
    if not 0 < floor < 1 / k:
        raise ValueError("Choose a probability floor between zero and 1/n_classes, exclusively.")
    if reference_decoder is not None:
        reference = frame[frame.decoder == reference_decoder]
        frame = frame[frame.decoder != reference_decoder]
        if frame.empty or reference.empty:
            raise ValueError("Require both the reference_decoder and another decoder.")
    elif reference is not None:
        reference, _, names = _validated(reference)
        if names != classes:
            raise ValueError("Reference class order must match the decoder.")
    if reference is not None:
        if len(reference[CONDITION].drop_duplicates()) != 1:
            raise ValueError("Supply a single matched reference condition.")
        reference = reference.sort_values(KEY, ignore_index=True)
        comparison = dict(
            kind="matched",
            condition=reference[CONDITION].iloc[0].to_dict(),
            train_times=reference.groupby("time").train_time.first().tolist(),
            settings=_analysis_settings(reference),
        )
        q, clipped = _probabilities(reference[probs].to_numpy(), floor)
    else:
        fixed = np.full(k, 1 / k) if prior is None else np.asarray(prior, dtype=float)
        if fixed.shape != (k,) or np.any(fixed < 0) or not np.isclose(fixed.sum(), 1, rtol=0, atol=TOL):
            raise ValueError("Provide one nonnegative prior probability per class summing to one.")
        comparison = dict(kind="uniform" if prior is None else "fixed", probabilities=fixed.tolist())
        q, clipped = _probabilities(fixed[None, :], floor)
    grid = frame[["time", *SUPPORT]].drop_duplicates().sort_values("time", ignore_index=True)
    plan = _plan(grid, windows, contrasts, include_times)
    subjects = sorted(frame.subject.unique().tolist())
    trials = frame.drop_duplicates(TRIAL)
    audit = dict(
        classes=classes,
        class_groups=class_groups,
        class_counts=trials.true_label.value_counts().reindex(range(k), fill_value=0).tolist(),
        trials_per_subject=trials.groupby("subject").size().to_dict(),
        evaluation_hash=stable_hash(trials.sort_values(TRIAL)[[*TRIAL, "fold"]].values.tolist(), length=64),
        floor=floor,
        reference=comparison,
        reference_clipped=clipped,
        bins=grid.astype(object).where(grid.notna(), None).to_dict("records"),
        windows=list(windows),
        contrasts=list(contrasts),
        include_times=bool(include_times or not windows),
        conditions=[],
    )
    rows, effects, traces = [], [], []
    first = None
    for key, part in frame.groupby(CONDITION, sort=True):
        part = part.sort_values(KEY, ignore_index=True)
        if first is None:
            if len(part) != len(trials) * len(grid):
                raise ValueError("Require a complete matched trial-by-time grid for all conditions.")
            first = part
            if reference is not None:
                _matched(part, reference)
            else:
                q = np.broadcast_to(q, (len(part), k))
                audit["reference_clipped"] *= len(part)
        else:
            _matched(part, first)
        condition = dict(zip(CONDITION, key, strict=True))
        p, clipped = _probabilities(part[probs].to_numpy(), floor)
        train_times = part.groupby("time").train_time.first().tolist()
        audit["conditions"].append(
            dict(**condition, n_forecasts=len(part), clipped=clipped, train_times=train_times, settings=_analysis_settings(part))
        )
        trace = _score_trials(part, p, q, groups)
        trace = trace.merge(grid, on="time", how="left", validate="many_to_one").assign(**condition)
        traces.append(trace)
        for component in ("total",) if groups is None else ("total", "between", "within"):
            matrix = trace.pivot(index="subject", columns="time", values=component).loc[subjects, grid.time].to_numpy()
            for endpoint, positive, negative in plan:
                effect = matrix[:, positive].mean(axis=1)
                if negative:
                    effect -= matrix[:, negative].mean(axis=1)
                rows.append(dict(**condition, component=component, **endpoint, n_bins=len(positive), n_subtracted=len(negative)))
                effects.append(effect)
    endpoints = pd.DataFrame(rows)
    if endpoints.duplicated([*CONDITION, "component", "kind", "name"]).any():
        raise ValueError("Duplicate endpoint names within the requested family.")
    endpoints.insert(0, "endpoint", np.arange(1, len(rows) + 1))
    return EvidenceScores(subjects, endpoints, np.column_stack(effects), pd.concat(traces, ignore_index=True), audit)
