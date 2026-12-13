"""Utilities for calibration across recordings with potentially overlapping sample clocks."""

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from neureptrace.bushmeg_paired_protocols import _training_rms
from neureptrace.bushmeg_task_controls import project_eval


def possible_clock_overlap(candidate, main_e):
    """Unknown clock correspondence: exclude any inclusive intersection under coincident origins."""
    candidate, main_e = np.asarray(candidate), np.asarray(main_e)
    if candidate.ndim != 2 or main_e.ndim != 2 or candidate.shape[1] != 2 or main_e.shape[1] != 2:
        raise ValueError("Both inputs must contain inclusive sample intervals.")
    return ((candidate[:, 0, None] <= main_e[:, 1]) & (candidate[:, 1, None] >= main_e[:, 0])).any(axis=1)


def score_anchors(cal_target, cal_rows, main, evaluation, source):
    """Fit the target transform on the calibration recording and score the main recording."""
    if cal_target.participant != main.participant or not np.array_equal(cal_target.channels, main.channels):
        raise ValueError("Both recordings must share the participant and channel ordering")
    template, classes, model = source
    whitener = cal_target.fit_whitener(cal_rows)
    anchors = cal_target.transform(whitener, cal_rows)
    scale = _training_rms(anchors)
    projected = project_eval(
        np.asarray(anchors / scale, dtype=np.float64), cal_target.labels[cal_rows], np.asarray(main.transform(whitener, evaluation) / scale, dtype=np.float64), classes, template
    )
    return float(balanced_accuracy_score(main.labels[evaluation], model.predict(projected)))
