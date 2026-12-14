"""Aggregate the expanded BUSH-MEG controls without exporting private records."""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from neureptrace.bushmeg_paired_protocols import PARTICIPANTS

SEEDS = (13, 29, 47)
C_GRID = (1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
C_GRIDS = {"P1": C_GRID[:6], "P4": C_GRID}
EPOCHS = (20, 40, 80)
LINEAR = ("logistic-dct-wide", "logistic-dct-white-wide", "logistic-raw-wide")
NEURAL = ("atcnet-20", "atcnet-40", "atcnet-80", "atcnet-selected")
REFERENCES = {"dct-reference": (0,), "atcnet-reference": (13,)}
PLAN = {
    ("P1", "frozen"): {**REFERENCES, **dict.fromkeys(LINEAR, (0,))},
    ("P4", "frozen"): {**REFERENCES, **dict.fromkeys(LINEAR, (0,)), **dict.fromkeys(NEURAL, SEEDS)},
    ("P4", "alternate"): {**dict.fromkeys(LINEAR, (0,)), **dict.fromkeys(NEURAL, SEEDS)},
}
COHORTS = {"all_23": PARTICIPANTS, "nonpilot_20": tuple(p for p in PARTICIPANTS if p not in (1, 2, 3))}
VIEWS = (("P1", "frozen", ("frozen",)), ("P4", "frozen", ("frozen",)), ("P4", "alternate", ("alternate",)), ("P4", "both", ("frozen", "alternate")))
COMPARISONS = ("dct", "atcnet", "white")
PAIR_FIELDS = ("delta_pp", "ci_low_pp", "ci_high_pp", "wins", "ties", "losses", "delta_log_loss", "log_loss_ci_low", "log_loss_ci_high")
SUMMARY_COLUMNS = (
    "cohort", "protocol", "fold", "model", "seeds", "n_participants", "n_folds", "n_seeds", "n_score_records", "balanced_accuracy", "log_loss",
    "train_loss", "n_train_loss_records", *(f"{name}_{field}" for name in COMPARISONS for field in PAIR_FIELDS),
)
SEED_COLUMNS = ("cohort", "protocol", "fold", "model", "seed", "n_participants", "n_folds", "n_score_records", "balanced_accuracy", "log_loss")
PENALTY_COLUMNS = (
    "cohort", "protocol", "fold", "model", "selected_C", "selection_boundary", "n_selected", "n_with_selected_C", "n_planned_selections", "n_participants", "n_folds",
)
EPOCH_COLUMNS = (
    "cohort", "protocol", "fold", "model", "selected_epoch", "n_selected", "n_with_selected_epoch", "n_planned_selections", "n_participants", "n_folds", "n_seeds",
)


def _nonnegative(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def _boundary(value, arm):
    return "low" if value == C_GRIDS[arm][0] else "high" if value == C_GRIDS[arm][-1] else "interior"


def _blocks(rows, final):
    """Validate the entire input before producing any aggregate output."""
    blocks = {(arm, fold, model, seed): {} for (arm, fold), models in PLAN.items() for model, seeds in models.items() for seed in seeds}
    for row in rows:
        if not isinstance(row, Mapping) or not {"arm", "fold", "model", "seed", "target", "hits", "log_loss"}.issubset(row):
            raise ValueError("Incomplete score record")
        if not all(isinstance(row[k], str) for k in ("arm", "fold", "model")) or not all(_integer(row[k]) for k in ("seed", "target", "hits")):
            raise ValueError("Invalid experiment identifiers or hit count")
        key = row["arm"], row["fold"], row["model"], row["seed"]
        if key not in blocks or row["target"] not in PARTICIPANTS:
            raise ValueError("Unexpected experiment cell")
        if row["target"] in blocks[key]:
            raise ValueError("Duplicate experiment cell")
        if not 0 <= row["hits"] <= 144 or not _nonnegative(row["log_loss"]):
            raise ValueError("Invalid hit count or log loss")
        for field in ("selection_loss", "train_loss"):
            if row.get(field) is not None and not _nonnegative(row[field]):
                raise ValueError(f"Invalid {field}")
        if row.get("n_iter") is not None and (not _integer(row["n_iter"]) or row["n_iter"] < 1):
            raise ValueError("Invalid iteration count")
        selected = row.get("selected_C")
        if selected is not None and (row["model"] not in LINEAR or not _nonnegative(selected) or selected not in C_GRIDS[row["arm"]]):
            raise ValueError("Unexpected selected regularization")
        if row.get("selection_boundary") is not None and (selected is None or row["selection_boundary"] != _boundary(selected, row["arm"])):
            raise ValueError("Inconsistent regularization boundary")
        grid = row.get("c_grid")
        if grid is not None and (row["model"] not in LINEAR or not isinstance(grid, (list, tuple)) or not all(_nonnegative(c) for c in grid)
                                 or tuple(grid) != C_GRIDS[row["arm"]]):
            raise ValueError("Unexpected regularization grid")
        epoch = row.get("selected_epoch")
        if epoch is not None and (row["model"] != "atcnet-selected" or not _integer(epoch) or epoch not in EPOCHS):
            raise ValueError("Unexpected selected epoch")
        blocks[key][row["target"]] = row
    complete = {key: block for key, block in blocks.items() if len(block) == len(PARTICIPANTS)}
    if final and len(complete) != len(blocks):
        raise ValueError("Incomplete final experiment grid")
    return blocks, complete


def _aggregate(blocks, arm, folds, model, seeds, targets):
    """Average seeds within each person, then segments, before comparing people."""
    records = [[[blocks[arm, fold, model, seed][p] for p in targets] for seed in seeds] for fold in folds]
    hits = np.array([[[r["hits"] for r in people] for people in group] for group in records], dtype=np.int64)
    loss = np.array([[[r["log_loss"] for r in people] for people in group] for group in records])
    return {
        "hits_sum": hits.sum(axis=(0, 1)),
        "count": len(folds) * len(seeds),
        "loss": loss.mean(axis=1).mean(axis=0),
        "records": [r for group in records for people in group for r in people],
    }


def _paired(scores, reference, draws, name):
    # Cross-multiply integer hit totals so seed/fold averaging preserves exact ties.
    difference = scores["hits_sum"] * reference["count"] - reference["hits_sum"] * scores["count"]
    delta = difference * (100 / (144 * scores["count"] * reference["count"]))
    loss = scores["loss"] - reference["loss"]
    low, high = np.percentile(delta[draws].mean(axis=1), (2.5, 97.5))
    loss_low, loss_high = np.percentile(loss[draws].mean(axis=1), (2.5, 97.5))
    values = (float(delta.mean()), float(low), float(high), int((difference > 0).sum()), int((difference == 0).sum()), int((difference < 0).sum()),
              float(loss.mean()), float(loss_low), float(loss_high))
    return {f"{name}_{field}": value for field, value in zip(PAIR_FIELDS, values, strict=True)}


def _metrics(scores):
    return {"balanced_accuracy": float(scores["hits_sum"].mean() / (144 * scores["count"])), "log_loss": float(scores["loss"].mean())}


def _selection_counts(records, context, model, n_folds, n_seeds, n_participants):
    penalties, epochs = [], []
    if model in LINEAR:
        selected = [r["selected_C"] for r in records if r.get("selected_C") is not None]
        penalties = [dict(context, selected_C=c, selection_boundary=_boundary(c, context["protocol"]), n_selected=selected.count(c), n_with_selected_C=len(selected),
                          n_planned_selections=len(records), n_participants=n_participants, n_folds=n_folds) for c in C_GRIDS[context["protocol"]]]
    if model == "atcnet-selected":
        selected = [r["selected_epoch"] for r in records if r.get("selected_epoch") is not None]
        epochs = [dict(context, selected_epoch=epoch, n_selected=selected.count(epoch), n_with_selected_epoch=len(selected),
                       n_planned_selections=len(records), n_participants=n_participants, n_folds=n_folds, n_seeds=n_seeds) for epoch in EPOCHS]
    return penalties, epochs


def _interval(row, name):
    if row[f"{name}_delta_pp"] == "":
        return "pending"
    return f"{row[f'{name}_delta_pp']:+.2f} [{row[f'{name}_ci_low_pp']:+.2f}, {row[f'{name}_ci_high_pp']:+.2f}]"


def _wins(row, name):
    return "pending" if row[f"{name}_wins"] == "" else " / ".join(str(row[f"{name}_{k}"]) for k in ("wins", "ties", "losses"))


def _write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def report(rows, out, final=False):
    """Write cohort summaries after requiring complete participant/seed/fold cells.

    Optional selection metadata are counted only when present. Their denominators
    are explicit, so missing metadata cannot masquerade as zero selections.
    """
    blocks, complete = _blocks(rows, final)
    n_records = sum(len(block) for block in blocks.values())
    planned_records = len(blocks) * len(PARTICIPANTS)
    summary, penalties, epochs, by_seed = [], [], [], []
    lines = [
        f"# Expanded BUSH-MEG controls ({'final' if final else 'interim'})", "",
        f"Validated {n_records} of {planned_records} scalar score records. "
        f"Completed {len(complete)} of {len(blocks)} protocol, segment, model and seed blocks across all 23 participants.", "",
        "A model enters the tables only after every required participant, seed and segment is complete. "
        "This rule also applies to the nonpilot cohort and the per-seed CSV. Missing reference comparisons remain pending.", "",
        "P1 trains on the other 22 participants. P4 trains on 576 target trials outside each evaluation segment. "
        "Each segment contains 144 evaluation trials, with nine trials for each of 16 exported stimulus codes. Chance accuracy is 6.25%.", "",
        "Neural means average seeds 13, 29 and 47 within each participant. The combined P4 view then averages the two segments within that participant. "
        "Participants contribute equally. Frozen ATCNet reference rows use seed 13 only, and the original DCT reference is deterministic.", "",
        "## Checkpoint progress", "", "| Protocol | Segment | Model | Saved records / planned |", "| --- | --- | --- | ---: |",
    ]
    for (arm, fold), models in PLAN.items():
        for model, seeds in models.items():
            saved = sum(len(blocks[arm, fold, model, seed]) for seed in seeds)
            lines.append(f"| {arm} | {fold} | {model} | {saved} / {len(PARTICIPANTS) * len(seeds)} |")
    for cohort, targets in COHORTS.items():
        draws = np.random.default_rng(20261214).integers(len(targets), size=(10_000, len(targets)))
        lines += ["", "## All 23 participants" if cohort == "all_23" else "## 20 participants outside the pilot"]
        for arm, view, folds in VIEWS:
            models = {model: seeds for model, seeds in PLAN[arm, folds[0]].items()
                      if all(model in PLAN[arm, fold] and PLAN[arm, fold][model] == seeds for fold in folds)
                      and all((arm, fold, model, seed) in complete for fold in folds for seed in seeds)}
            scores = {model: _aggregate(complete, arm, folds, model, seeds, targets) for model, seeds in models.items()}
            references = {"dct": "dct-reference", "atcnet": "atcnet-reference"} if arm == "P1" else {"white": "logistic-dct-white-wide"}
            lines += ["", f"### {arm}, {view}", ""]
            if not models:
                lines.append("No complete model blocks yet.")
                continue
            if arm == "P1":
                lines += ["| Model | Balanced accuracy | Δ vs original DCT pp [95% interval] | Δ vs ATCNet pp [95% interval] | Wins / ties / losses vs ATCNet | Log loss |",
                          "| --- | ---: | ---: | ---: | ---: | ---: |"]
            else:
                lines += ["| Model | Balanced accuracy | Δ vs wide whitened DCT pp [95% interval] | Wins / ties / losses vs wide whitened DCT | Log loss |",
                          "| --- | ---: | ---: | ---: | ---: |"]
            for model, seeds in models.items():
                context = dict(cohort=cohort, protocol=arm, fold=view, model=model)
                data = scores[model]
                training_losses = [r["train_loss"] for r in data["records"] if r.get("train_loss") is not None]
                row = dict(context, seeds=";".join(map(str, seeds)), n_participants=len(targets), n_folds=len(folds), n_seeds=len(seeds),
                           n_score_records=len(data["records"]), **_metrics(data),
                           train_loss=float(np.mean(training_losses)) if len(training_losses) == len(data["records"]) else "",
                           n_train_loss_records=len(training_losses), **{f"{name}_{field}": "" for name in COMPARISONS for field in PAIR_FIELDS})
                for name, reference in references.items():
                    if reference in scores:
                        row.update(_paired(data, scores[reference], draws, name))
                summary.append(row)
                if arm == "P1":
                    lines.append(f"| {model} | {row['balanced_accuracy']:.2%} | {_interval(row, 'dct')} | {_interval(row, 'atcnet')} | {_wins(row, 'atcnet')} | {row['log_loss']:.3f} |")
                else:
                    lines.append(f"| {model} | {row['balanced_accuracy']:.2%} | {_interval(row, 'white')} | {_wins(row, 'white')} | {row['log_loss']:.3f} |")
                penalty_rows, epoch_rows = _selection_counts(data["records"], context, model, len(folds), len(seeds), len(targets))
                penalties.extend(penalty_rows)
                epochs.extend(epoch_rows)
                for seed in seeds:
                    single = _aggregate(complete, arm, folds, model, (seed,), targets)
                    by_seed.append(dict(context, seed=seed, n_participants=len(targets), n_folds=len(folds), n_score_records=len(single["records"]), **_metrics(single)))
    lines += [
        "", "## Interpretation and selection rules", "",
        "Linear models select C using inner validation log loss. The fixed P1 grid is 0.00001, 0.0001, 0.001, 0.01, 0.1 and 1. "
        "The P4 grid additionally includes 10 and 100. These extensions were chosen from the previous training-validation boundary audit. "
        "The regularization CSV reports counts and explicit metadata denominators, including selections at either grid boundary. "
        "The selected-epoch ATCNet policy uses inner validation to choose among 20, 40 and 80 epochs. "
        "The epochs CSV counts these choices across participants, seeds and the indicated segments. Test labels do not select C or training duration.", "",
        "P4 differences use the matching wide-grid whitened DCT baseline for the same segment or participant-averaged pair of segments. "
        "P1 differences use the frozen original DCT and seed-13 ATCNet references. Accuracy wins and ties compare participant means after seed and segment averaging. "
        "The per-seed CSV provides group means, without participant-level scores.", "",
        "The 95% intervals use 10,000 paired participant bootstrap draws. The summary CSV also contains paired log-loss differences and their intervals. "
        "Lower log loss is better; uniform probabilities give log loss 2.773. Seeds and segments are not treated as independent participants.", "",
        "These follow-ups are exploratory and follow earlier model and grid selection. Repeating held-out acquisition segments tests segment sensitivity; "
        "it is not independent confirmation on newly acquired participants or data. P1 training sets overlap. "
        "Pilot participants remain among the P1 sources for nonpilot targets. Previous shuffled-label evidence used one permutation. "
        "Decoding exported stimulus codes does not establish cross-person photograph identity.",
    ]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, data, columns in (("summary.csv", summary, SUMMARY_COLUMNS), ("regularization.csv", penalties, PENALTY_COLUMNS),
                                ("epochs.csv", epochs, EPOCH_COLUMNS), ("by_seed.csv", by_seed, SEED_COLUMNS)):
        _write_csv(out / name, data, columns)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"saved_records": n_records, "planned_records": planned_records, "complete_blocks": len(complete), "planned_blocks": len(blocks)}
