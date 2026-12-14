"""Aggregate the ATCNet controls without exporting participant records."""

import csv
import math
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from neureptrace.bushmeg_paired_protocols import PARTICIPANTS

REFERENCES = ("dct-reference", "atcnet-reference")
LINEAR = ("logistic-raw", "logistic-dct", "logistic-dct-white")
C_GRID = (0.001, 0.01, 0.1, 1.0)
PLAN = {
    "P1": (*REFERENCES, *LINEAR, "atcnet-shuffle", "atcnet-prestim"),
    "P4": (*REFERENCES, *LINEAR, "atcnet-20", "atcnet-40", "atcnet-80"),
}
COHORTS = {"all_23": PARTICIPANTS, "nonpilot_20": tuple(pid for pid in PARTICIPANTS if pid not in (1, 2, 3))}
REGULARIZATION_COLUMNS = ("cohort", "protocol", "model", "selected_C", "n_selected", "n_with_selected_C", "n_participants")


def _finite_nonnegative(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _complete_blocks(rows, final):
    """Reject invalid cells before any output and omit partial participant blocks."""
    blocks = {(arm, model): {} for arm, models in PLAN.items() for model in models}
    for row in rows:
        key = row["arm"], row["model"]
        target, hits, loss = row["target"], row["hits"], row["log_loss"]
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (target, hits)):
            raise ValueError("Target and hit count must be integers")
        if key not in blocks or target not in PARTICIPANTS:
            raise ValueError("Unexpected experiment cell")
        if target in blocks[key]:
            raise ValueError("Duplicate experiment cell")
        if not 0 <= hits <= 144 or not _finite_nonnegative(loss):
            raise ValueError("Invalid hit count or log loss")
        for field in ("selection_loss", "train_loss"):
            if field in row and row[field] is not None and not _finite_nonnegative(row[field]):
                raise ValueError(f"Invalid {field}")
        if row.get("selected_C") is not None:
            selected = row["selected_C"]
            if row["model"] not in LINEAR or not _finite_nonnegative(selected) or selected not in C_GRID:
                raise ValueError("Unexpected selected regularization")
        if row.get("n_iter") is not None and (isinstance(row["n_iter"], bool) or not isinstance(row["n_iter"], Integral) or row["n_iter"] < 1):
            raise ValueError("Invalid iteration count")
        blocks[key][target] = row
    complete = {key: block for key, block in blocks.items() if len(block) == len(PARTICIPANTS)}
    if any((arm, model) not in complete for arm in PLAN for model in REFERENCES):
        raise ValueError("Incomplete reference blocks")
    if final and len(complete) != len(blocks):
        raise ValueError("Incomplete final experiment grid")
    return complete


def _comparison(scores, reference, draws, name):
    # Counts preserve exact ties. Every participant has nine test trials per code.
    difference = scores[:, 0] - reference[:, 0]
    delta = difference * (100 / 144)
    low, high = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
    return {
        f"delta_vs_{name}_pp": float(delta.mean()),
        f"{name}_ci_low_pp": float(low),
        f"{name}_ci_high_pp": float(high),
        f"{name}_wins": int(np.count_nonzero(difference > 0)),
        f"{name}_ties": int(np.count_nonzero(difference == 0)),
        f"{name}_losses": int(np.count_nonzero(difference < 0)),
        f"delta_vs_{name}_log_loss": float((scores[:, 1] - reference[:, 1]).mean()),
    }


def _write_csv(path, rows, columns=None):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _interval(row, reference):
    return f"{row[f'delta_vs_{reference}_pp']:+.2f} [{row[f'{reference}_ci_low_pp']:+.2f}, {row[f'{reference}_ci_high_pp']:+.2f}]"


def report(rows, out, final):
    """Write cohort summaries, selected penalty counts and an explanatory report."""
    blocks = _complete_blocks(rows, final)
    summary, penalties = [], []
    lines = [
        f"## BUSH-MEG ATCNet controls ({'final' if final else 'interim'})",
        "",
        f"Completed {len(blocks)} of 15 protocol and model combinations across all 23 participants. "
        "Incomplete combinations are omitted from both cohorts.",
        "",
        "P1 trains on the other 22 participants. P4 trains on 576 target trials outside the held-out segment. "
        "Every method scores the same 144 trials per target, with nine trials for each of 16 exported stimulus codes. Chance accuracy is 6.25%.",
        "",
        "The frozen ATCNet reference uses seed 13 and 20 epochs. It differs from the earlier three-seed mean. "
        "The frozen DCT logistic reference is deterministic. Neural controls also use seed 13, and linear controls select regularization using training data only.",
    ]
    for cohort, targets in COHORTS.items():
        draws = np.random.default_rng(20261214).integers(len(targets), size=(10_000, len(targets)))
        lines += [
            "",
            "### All 23 participants" if cohort == "all_23" else "### 20 participants outside the pilot",
            "",
            "| Protocol | Model | Balanced accuracy | Δ vs DCT pp [95% interval] | Δ vs ATCNet pp [95% interval] | Wins / ties / losses vs ATCNet | Log loss |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for arm, models in PLAN.items():
            references = {
                name: np.array([(blocks[arm, model][pid]["hits"], blocks[arm, model][pid]["log_loss"]) for pid in targets])
                for name, model in zip(("dct", "atcnet"), REFERENCES, strict=True)
            }
            for model in models:
                if (arm, model) not in blocks:
                    continue
                records = [blocks[arm, model][pid] for pid in targets]
                scores = np.array([(r["hits"], r["log_loss"]) for r in records])
                training_losses = [r["train_loss"] for r in records if r.get("train_loss") is not None]
                row = dict(
                    cohort=cohort,
                    protocol=arm,
                    model=model,
                    n_participants=len(targets),
                    balanced_accuracy=float(scores[:, 0].mean() / 144),
                    log_loss=float(scores[:, 1].mean()),
                    train_loss=float(np.mean(training_losses)) if len(training_losses) == len(targets) else "",
                    n_train_loss=len(training_losses),
                )
                for name, reference in references.items():
                    row.update(_comparison(scores, reference, draws, name))
                summary.append(row)
                lines.append(
                    f"| {arm} | {model} | {row['balanced_accuracy']:.2%} | {_interval(row, 'dct')} | {_interval(row, 'atcnet')} "
                    f"| {row['atcnet_wins']} / {row['atcnet_ties']} / {row['atcnet_losses']} | {row['log_loss']:.3f} |"
                )
                if model in LINEAR:
                    selected = [r["selected_C"] for r in records if r.get("selected_C") is not None]
                    penalties.extend(
                        dict(cohort=cohort, protocol=arm, model=model, selected_C=c, n_selected=selected.count(c), n_with_selected_C=len(selected), n_participants=len(targets))
                        for c in C_GRID
                    )
        checkpoints = [r for r in summary if r["cohort"] == cohort and r["model"] in ("atcnet-20", "atcnet-40", "atcnet-80") and r["train_loss"] != ""]
        if checkpoints:
            lines += ["", "Training loss at the fixed within-participant checkpoints", "", "| Model | Mean training loss |", "| --- | ---: |"]
            lines.extend(f"| {r['model']} | {r['train_loss']:.4f} |" for r in checkpoints)
    lines += [
        "",
        "Differences are paired by participant and use percentage points for accuracy. Each participant contributes equally. "
        "The 95% intervals use 10,000 paired participant bootstrap draws and are descriptive because P1 training sets overlap. "
        "The CSV also reports paired log-loss differences and wins, ties and losses against each reference. Lower log loss is better, and uniform probabilities give 2.773.",
        "",
        "The raw logistic control receives the neural response samples with the same training-only channel scaling. "
        "The DCT logistic control applies that channel scaling to the DCT coefficients. "
        "The whitened DCT control retains baseline covariance whitening. Each selects C from 0.001, 0.01, 0.1 and 1 using inner training splits. "
        "The regularization CSV reports counts without identifying participants.",
        "",
        "The shuffle control independently permutes source labels within each complete 16-trial mini-block. "
        "This single permutation is a diagnostic control and does not provide a formal permutation p-value. "
        "The prestimulus control uses the mirrored negative-time window with the same sample count and no additional temporal filtering.",
        "",
        "These follow-ups are exploratory. Fixed 20, 40 and 80 epoch checkpoints describe training-budget sensitivity. "
        "No checkpoint is selected using test performance. The pilot informed model selection. "
        "The 20 additional targets still include pilot participants among their P1 sources. "
        "Each target contributes one evaluation segment. Decoding exported stimulus codes does not establish cross-person photograph identity.",
    ]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "summary.csv", summary)
    _write_csv(out / "regularization.csv", penalties, REGULARIZATION_COLUMNS)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
