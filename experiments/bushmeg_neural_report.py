"""Cohort-only summaries for the paired BUSH-MEG neural experiment."""

import csv
import math
from numbers import Integral, Real

import numpy as np

from neureptrace.bushmeg_paired_protocols import PARTICIPANTS

BASELINE = "dct-logistic"
PLAN = {BASELINE: (0,), **dict.fromkeys(("atcnet", "ctnet", "eegnex"), (13, 29, 47))}
ARMS = ("P1", "P4")
COHORTS = {"all_23": PARTICIPANTS, "nonpilot_20": tuple(pid for pid in PARTICIPANTS if pid not in (1, 2, 3))}


def _blocks(rows, final):
    """Validate every record and select only complete 23-person seed blocks."""
    blocks = {(arm, model, seed): {} for arm in ARMS for model, seeds in PLAN.items() for seed in seeds}
    for row in rows:
        key = row["arm"], row["model"], row["seed"]
        target, hits, loss = row["target"], row["hits"], row["log_loss"]
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (target, hits, row["seed"])):
            raise ValueError("Expected integer target, seed and hit count")
        if key not in blocks or target not in PARTICIPANTS:
            raise ValueError("Unexpected experiment cell")
        if target in blocks[key]:
            raise ValueError("Duplicate experiment cell")
        if not 0 <= hits <= 144 or isinstance(loss, bool) or not isinstance(loss, Real) or not math.isfinite(loss) or loss < 0:
            raise ValueError("Invalid hit count or log loss")
        blocks[key][target] = (hits, loss)
    complete = {key: block for key, block in blocks.items() if len(block) == len(PARTICIPANTS)}
    if any((arm, BASELINE, 0) not in complete for arm in ARMS) or (final and len(complete) != len(blocks)):
        raise ValueError("Incomplete baseline or final experiment grid")
    return complete


def _summarize(cohort, arm, model, seeds, scores, reference, draws):
    # Integer differences keep exact ties intact when pooling multiple seeds.
    difference = scores[:, :, 0].sum(axis=0) - len(seeds) * reference[:, 0]
    delta = difference * (100 / (144 * len(seeds)))
    lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
    losses = scores[:, :, 1].mean(axis=0)
    return dict(
        cohort=cohort,
        protocol=arm,
        model=model,
        seeds=",".join(map(str, seeds)),
        n_participants=len(reference),
        balanced_accuracy=float(scores[:, :, 0].mean(axis=0).mean() / 144),
        delta_pp=float(delta.mean()),
        ci_low_pp=float(lo),
        ci_high_pp=float(hi),
        wins=int(np.sum(difference > 0)),
        ties=int(np.sum(difference == 0)),
        losses=int(np.sum(difference < 0)),
        log_loss=float(losses.mean()),
        delta_log_loss=float((losses - reference[:, 1]).mean()),
    )


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(rows, out, final):
    """Write only aggregate statistics. No trial or participant keys leave the runner."""
    blocks = _blocks(rows, final)
    summary, by_seed = [], []
    lines = [
        f"## BUSH-MEG neural comparison ({'final' if final else 'interim'})",
        "",
        f"Completed {len(blocks)} of 20 protocol, model and seed combinations across all 23 participants. "
        "Each average uses only the complete seeds shown. Seed 0 denotes the deterministic DCT logistic baseline.",
        "",
        "P1 trains on the other 22 participants. P4 trains on the 576 remaining trials from the target participant. "
        "Both score the same held-out segment of 144 trials per participant. Chance accuracy is 6.25% across 16 codes.",
    ]
    for cohort, targets in COHORTS.items():
        draws = np.random.default_rng(20261213).integers(len(targets), size=(10_000, len(targets)))
        lines += [
            "",
            "### All 23 participants" if cohort == "all_23" else "### 20 participants outside the pilot",
            "",
            "| Protocol | Model | Seeds | Balanced accuracy | Δ pp [95% interval] | Wins / ties / losses | Log loss | Δ log loss |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for arm in ARMS:
            reference = np.array([blocks[arm, BASELINE, 0][pid] for pid in targets])
            for model, planned in PLAN.items():
                seeds = [seed for seed in planned if (arm, model, seed) in blocks]
                if not seeds:
                    continue
                scores = np.array([[blocks[arm, model, seed][pid] for pid in targets] for seed in seeds])
                for seed, score in zip(seeds, scores, strict=True):
                    record = _summarize(cohort, arm, model, [seed], score[None], reference, draws)
                    record.pop("seeds")
                    by_seed.append(dict(seed=seed, **record))
                row = _summarize(cohort, arm, model, seeds, scores, reference, draws)
                summary.append(row)
                lines.append(
                    f"| {arm} | {model} | {row['seeds']} | {row['balanced_accuracy']:.2%} "
                    f"| {row['delta_pp']:+.2f} [{row['ci_low_pp']:+.2f}, {row['ci_high_pp']:+.2f}] "
                    f"| {row['wins']} / {row['ties']} / {row['losses']} | {row['log_loss']:.3f} | {row['delta_log_loss']:+.3f} |"
                )
    lines += [
        "",
        "Differences compare each model with DCT logistic on paired participants. Accuracy differences use percentage points. "
        "Lower log loss is better. Uniform probabilities give log loss 2.773.",
        "",
        "Scores are averaged over seeds within each participant before averaging participants equally. "
        "The intervals use 10,000 paired participant bootstrap draws. They are descriptive because source training sets overlap. "
        "The pilot informed model selection. Excluding pilot targets still leaves them among P1 sources. "
        "Each target contributes one held-out sample-counter segment. Results apply to repeated stimulus codes.",
    ]
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "summary.csv", summary)
    _write_csv(out / "by_seed.csv", by_seed)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
