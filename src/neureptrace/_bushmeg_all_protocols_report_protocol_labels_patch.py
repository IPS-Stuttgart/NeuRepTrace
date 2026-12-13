"""Preserve fractional protocol labels and tolerate legacy BUSH-MEG report schemas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import bushmeg_all_protocols_report as _report


def _summary_with_method_family(summary: pd.DataFrame, method_metadata: pd.DataFrame | None = None) -> pd.DataFrame:
    if summary.empty:
        return summary.copy()
    normalized = summary.copy()
    normalized["method_family"] = normalized.get("method_family", pd.Series(pd.NA, index=normalized.index)).replace("", pd.NA)
    if method_metadata is not None and {"method", "method_family"}.issubset(method_metadata.columns) and "method" in normalized.columns:
        family_by_method = method_metadata.dropna(subset=["method"]).assign(_key=lambda df: df["method"].astype(str)).drop_duplicates("_key").set_index("_key")["method_family"]
        normalized["method_family"] = normalized["method_family"].where(normalized["method_family"].notna(), normalized["method"].astype(str).map(family_by_method))
    normalized["method_family"] = normalized["method_family"].fillna("unknown")
    return normalized


def _build_protocol3_kshot_leaderboard(summary: pd.DataFrame) -> pd.DataFrame:
    columns = ["method_base", "method", "method_family", "k_per_class", "mean_balanced_accuracy", "sem_balanced_accuracy", "mean_delta_vs_source_loso_logistic", "mean_delta_vs_best_protocol1", "n_subjects", "n_eval_trials", "n_calibration_trials"]
    p3 = _report._protocol3_rows(summary)
    if p3.empty:
        return pd.DataFrame(columns=columns)
    p3 = p3.copy()
    source_loso = _report._protocol1_baseline_by_subject(summary, method="source_loso_logistic")
    best_p1 = _report._protocol1_baseline_by_subject(summary, method=None)
    p3["method"] = p3["method"].astype(str)
    p3["outer_test_subject"] = p3["outer_test_subject"].astype(str)
    p3["k_per_class"] = pd.to_numeric(p3["k_per_class"], errors="coerce")
    p3["balanced_accuracy"] = pd.to_numeric(p3.get("balanced_accuracy", np.nan), errors="coerce")
    p3["delta_vs_source_loso_logistic"] = p3["balanced_accuracy"] - p3["outer_test_subject"].map(source_loso)
    p3["delta_vs_best_protocol1"] = p3["balanced_accuracy"] - p3["outer_test_subject"].map(best_p1)
    for column in ("n_target_evaluation_trials", "n_target_calibration_trials"):
        if column not in p3.columns:
            p3[column] = np.nan
        p3[column] = pd.to_numeric(p3[column], errors="coerce")
    rows: list[dict[str, Any]] = []
    for keys, group in p3.groupby(["method_base", "method", "method_family", "k_per_class"], dropna=False):
        method_base, method, method_family, k_per_class = keys
        rows.append({
            "method_base": method_base,
            "method": method,
            "method_family": method_family,
            "k_per_class": k_per_class,
            "mean_balanced_accuracy": _report._numeric_mean(group["balanced_accuracy"]),
            "sem_balanced_accuracy": _report._numeric_sem(group["balanced_accuracy"]),
            "mean_delta_vs_source_loso_logistic": _report._numeric_mean(group["delta_vs_source_loso_logistic"]),
            "mean_delta_vs_best_protocol1": _report._numeric_mean(group["delta_vs_best_protocol1"]),
            "n_subjects": int(group["outer_test_subject"].astype(str).nunique()),
            "n_eval_trials": int(group["n_target_evaluation_trials"].fillna(0).sum()),
            "n_calibration_trials": int(group["n_target_calibration_trials"].fillna(0).sum()),
        })
    result = pd.DataFrame(rows)
    for column in columns:
        if column not in result.columns:
            result[column] = np.nan
    return result[columns].sort_values(["k_per_class", "mean_balanced_accuracy"], ascending=[True, False], na_position="last").reset_index(drop=True)


def _plot_balanced_accuracy_by_protocol(protocol_summary: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = _report.plt.subplots(figsize=(7, 4.5))
    if protocol_summary.empty:
        ax.text(0.5, 0.5, "No protocol result rows", ha="center", va="center")
        ax.set_axis_off()
    else:
        data = protocol_summary.assign(_protocol_sort=pd.to_numeric(protocol_summary["protocol_category"], errors="coerce")).sort_values("_protocol_sort", na_position="last").drop(columns="_protocol_sort")
        ax.bar(np.arange(len(data)), data["mean_balanced_accuracy"].astype(float), yerr=pd.to_numeric(data["sem_balanced_accuracy"], errors="coerce").fillna(0.0).to_numpy(), color="C0", alpha=0.82)
        ax.set_xticks(np.arange(len(data)), labels=[f"P{_report._format_protocol_label(protocol)}" for protocol in data["protocol_category"]])
        ax.set_ylabel("Mean balanced accuracy")
        ax.set_xlabel("Protocol category")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    _report.plt.close(fig)


def install() -> None:
    if getattr(_report, "_fractional_protocol_report_patch_installed", False):
        return
    original_build_leaderboard = _report.build_leaderboard
    original_build_subject_summary = _report.build_subject_summary

    def build_leaderboard(summary: pd.DataFrame, method_metadata: pd.DataFrame) -> pd.DataFrame:
        return original_build_leaderboard(_summary_with_method_family(summary, method_metadata), method_metadata)

    def build_subject_summary(summary: pd.DataFrame) -> pd.DataFrame:
        return original_build_subject_summary(_summary_with_method_family(summary))

    def build_protocol3_kshot_leaderboard(summary: pd.DataFrame) -> pd.DataFrame:
        return _build_protocol3_kshot_leaderboard(_summary_with_method_family(summary))

    _report.build_leaderboard = build_leaderboard
    _report.build_subject_summary = build_subject_summary
    _report.build_protocol3_kshot_leaderboard = build_protocol3_kshot_leaderboard
    _report._plot_balanced_accuracy_by_protocol = _plot_balanced_accuracy_by_protocol
    _report._fractional_protocol_report_patch_installed = True
