"""Convert held-out decoder probabilities into a joint, auditable evidence report."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from neureptrace import __version__
from neureptrace.evidence_scores import CONDITION, score_evidence
from neureptrace.evidence_statistics import ALTERNATIVES, infer_evidence


@dataclass
class EvidenceResult:
    endpoints: pd.DataFrame
    subject_effects: pd.DataFrame
    timecourse: pd.DataFrame
    manifest: dict

    def write(self, output_dir: Path, *, plot: bool = False) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        for name in ("endpoints", "subject_effects", "timecourse"):
            getattr(self, name).to_csv(output_dir / f"{name}.csv", index=False)
        (output_dir / "manifest.json").write_text(json.dumps(self.manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        report = _report(self)
        if plot:
            report += _plot_traces(self.timecourse, output_dir)
        (output_dir / "report.md").write_text(report, encoding="utf-8")


def _plot_traces(timecourse, output_dir):
    """Show within-subject trajectories and equal-participant means, without peak selection."""
    from matplotlib.figure import Figure

    components = [("total", "Total", "#133b5c")]
    if "between" in timecourse:
        components.extend([("between", "Between groups", "#087d75"), ("within", "Within groups", "#bd511c")])
    links = []
    for i, (key, subset) in enumerate(timecourse.groupby(CONDITION, sort=True), start=1):
        decoder, backend, emission, mode, split, seed, control = key
        label = " · ".join(filter(None, (decoder, backend, mode, emission, split, f"seed {seed}", f"shuffled {control}" if control else "")))
        fig = Figure(figsize=(9, 1.3 + 2 * len(components)), layout="constrained")
        axes = fig.subplots(len(components), 1, sharex=True, sharey=True, squeeze=False).ravel()
        fig.suptitle(label, fontsize=12, fontweight="bold", parse_math=False)
        for ax, (metric, title, color) in zip(axes, components, strict=True):
            curves = subset.pivot(index="time", columns="subject", values=metric)
            time = curves.index.to_numpy() * 1000
            ax.axhline(0, lw=1, color="#667681", ls="--")
            ax.plot(time, curves.to_numpy(), color="#8c9cac", alpha=0.45, marker="." if len(time) <= 30 else None, lw=0.95)
            ax.plot(time, curves.mean(axis=1), color=color, lw=2.5, marker="o" if len(time) <= 30 else None, ms=5)
            ax.set_title(title, loc="left", color=color, fontsize=11, fontweight="bold")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylabel("Gain (bits)")
            if len(time) <= 5:
                ax.set_xticks(time)
        axes[-1].set_xlabel("Test time (ms)")
        name = f"timecourse-{i}.png"
        fig.savefig(output_dir / name, dpi=150)
        links.append(f"![Descriptive gain for condition {i}]({name})")
    return (
        "\n\n## Descriptive time courses\n\nGray traces show participants. Color shows their mean. Points mark test times, which may represent overlapping bins.\n\n"
        + "\n\n".join(links)
        + "\n"
    )


def _shared_training(audit):
    conditions = list(audit["conditions"])
    if "condition" in audit["reference"]:
        conditions.append(audit["reference"]["condition"])
    return any(row["split_id"].split(":")[0].lower() in {"loso", "p1", "p2", "p2-full", "p3"} for row in conditions)


def analyze_evidence(
    observations: pd.DataFrame,
    *,
    method: str = "descriptive",
    alternative: str = "greater",
    n_permutations: int = 9999,
    n_bootstrap: int = 0,
    alpha: float = 0.05,
    seed: int = 0,
    refits: Iterable[pd.DataFrame] | None = None,
    **score_options,
) -> EvidenceResult:
    """Analyze one family. See score_evidence for comparators, classes and time windows."""
    if refits is not None and score_options.get("reference") is not None:
        raise ValueError("Refit learned comparators on every draw. Use reference_decoder instead of an external reference.")
    scores = score_evidence(observations, **score_options)
    if (method == "sign_flip" or n_bootstrap) and _shared_training(scores.audit):
        raise ValueError("Shared training data invalidate automatic independent-subject resampling. Use descriptive summaries or --refit-config without bootstrap.")

    def null_effects():
        for draw in refits:
            null = score_evidence(draw, **score_options)
            if null.subjects != scores.subjects or not null.endpoints.equals(scores.endpoints) or null.audit["bins"] != scores.audit["bins"]:
                raise ValueError("Refits must preserve the participant and endpoint design.")
            for original, refit in zip(scores.audit["conditions"], null.audit["conditions"], strict=True):
                if original["settings"] != refit["settings"]:
                    raise ValueError(f"Refits must preserve analysis settings for decoder {original['decoder']!r}.")
            if null.audit["reference"].get("settings") != scores.audit["reference"].get("settings"):
                raise ValueError("Refits must preserve comparator analysis settings.")
            if any(null.audit[key] != scores.audit[key] for key in ("classes", "reference", "evaluation_hash")):
                raise ValueError("Refits must preserve classes, comparator, held-out trial identities and folds.")
            if [c["train_times"] for c in null.audit["conditions"]] != [c["train_times"] for c in scores.audit["conditions"]]:
                raise ValueError("Refits must preserve training times.")
            yield null.effects

    stats, inference = infer_evidence(
        scores.effects,
        method=method,
        alternative=alternative,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        alpha=alpha,
        seed=seed,
        null_effects=null_effects() if refits is not None else None,
    )
    endpoints = pd.concat([scores.endpoints, stats], axis=1)
    if len(scores.subjects) > 1:
        deletions = (scores.effects.sum(axis=0) - scores.effects) / (len(scores.subjects) - 1)
        endpoints["omit_one_min"] = deletions.min(axis=0)
        endpoints["omit_one_max"] = deletions.max(axis=0)
    subject_effects = pd.DataFrame(scores.effects, index=scores.subjects, columns=endpoints.endpoint)
    subject_effects = subject_effects.rename_axis("subject").reset_index().melt(id_vars="subject", var_name="endpoint", value_name="effect_bits")
    manifest = dict(neureptrace_version=__version__, score="log2_gain_bits_per_forecast", design=scores.audit, inference=inference)
    return EvidenceResult(endpoints, subject_effects, scores.timecourse, manifest)


def _report(result):
    design = result.manifest["design"]
    inference = result.manifest["inference"]
    reference = design["reference"]
    comparator = reference.get("condition", {}).get("decoder", reference["kind"])
    lines = [
        "# Held-out predictive evidence",
        "",
        f"Participants **{inference['n_subjects']}** · Trials **{sum(design['trials_per_subject'].values())}** · Test bins **{len(design['bins'])}**",
        "",
        f"The analysis compares the forecasts with a **{comparator}** reference. Each participant has equal weight.",
        "",
        "Positive values mean better true-label log scores than the reference. Units are bits per forecast. "
        "Contrasts subtract the second window's gain from the first. A positive change can occur even if both gains are negative.",
        "",
        f"Class counts in probability-column order are {dict(zip(design['classes'], design['class_counts'], strict=True))}. "
        f"Before normalization, {sum(c['clipped'] for c in design['conditions'])} decoder and {design['reference_clipped']} reference probabilities "
        f"were below the floor of {design['floor']:g}.",
        "",
    ]
    if reference["kind"] == "uniform":
        lines.append("**Uniform reference.** Class imbalance and task priors can yield gains without any useful neural information.")
    elif reference["kind"] == "fixed":
        lines.append(f"The fixed prior is {reference['probabilities']}. It must be independent of the evaluation labels.")
    else:
        lines.append("Verify the matched reference was built without access to the held-out labels and had the intended access to task information.")
    if design["class_groups"]:
        lines.extend(["", f"The between-group gain plus the conditional within-group gain equals total gain. The grouping is {design['class_groups']}."])
    lines.extend(["", "## Statistical scope", ""])
    if inference["method"] == "descriptive":
        lines.append("Descriptive estimates only. No hypothesis tests were requested.")
    else:
        draws = inference["n_permutations"]
        scheme = "exact" if inference["exact"] else "Monte Carlo"
        lines.append(
            f"The {inference['alternative']} {scheme} test uses {draws} draws and a single maximum across {inference['n_endpoints']} endpoints. "
            f"The omnibus p-value is {inference['p_omnibus']:.5g}. The smallest attainable p-value is at least {inference['p_floor']:.5g}."
        )
        if inference["p_floor"] > inference["alpha"]:
            lines.append("The design cannot resolve a p-value at the chosen alpha.")
        if inference["method"] == "refit":
            blocks = result.manifest.get("refit", {}).get("block_columns")
            lines.append(
                f"Whole-trial label refits assume exchangeability inside {blocks or 'the specified blocks'}. "
                "The complete null removes label association within blocks. Effects are tested relative to their pooled randomization centers. "
                "A small p-value can accompany a negative absolute gain. This test cannot establish equality or superiority of two informative models or windows."
            )
        else:
            lines.append("The zero-centered sign-flip test assumes independent participants and joint sign symmetry of their null effects.")
        lines.append(
            "The joint maximum controls family-wise error under the complete null. Strong control under partial nulls requires additional assumptions such as subset pivotality."
        )
    if inference["n_bootstrap"]:
        lines.append(
            f"The {(1 - inference['alpha']) * 100:g}% bootstrap intervals use {inference['n_bootstrap']} participant resamples. "
            "They assume independent participants. Pointwise intervals do not adjust for selection. See the simultaneous bounds in endpoints.csv."
        )
    if _shared_training(design):
        lines.append("Source training sets overlap across participants. Treat the subjects as dependent for inference.")
    lines.extend(
        [
            "",
            "## Planned effects",
            "",
            "The CSV files contain every endpoint, participant effect and descriptive time course. Positive counts refer to participants.",
            "",
            "| ID | Condition | Component | Endpoint | Mean bits | Positive | Adjusted p |",
            "| --- | --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for row in result.endpoints.head(50).itertuples(index=False):
        p = "—" if pd.isna(row.p_fwer) else f"{row.p_fwer:.5g}"
        label = " / ".join(
            filter(None, (row.decoder, row.mode, row.emission_mode, row.split_id, f"seed {row.seed}", f"shuffled {row.label_shuffle_control}" if row.label_shuffle_control else ""))
        )
        lines.append(f"| {row.endpoint} | {label} | {row.component} | {row.kind} {row.name} | {row.mean_effect:.6g} | {row.n_positive} | {p} |")
    if len(result.endpoints) > 50:
        lines.append("\nShown in design order, first 50 only. See endpoints.csv for the full family.")
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "Audit the original training, calibration and split provenance. Forecast files alone cannot prove held-out status. "
            "Prespecify the family, comparison, blocks and direction. Selection across analyses is outside this correction.",
            "",
            "These estimates describe label predictability conditional on the pipeline. Task structure, ocular or muscle activity, timing and preprocessing can explain it. "
            "They do not identify a neural mechanism, exact onset, latent state or replay. Adjacent windows may share samples. Never multiply their probabilities as independent evidence.",
            "",
        ]
    )
    return "\n".join(lines)


def _read_csv(path):
    # Preserve participant IDs such as '001' and class names such as 'NA'.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _fingerprint(path):
    with path.open("rb") as stream:
        return dict(file=path.name, sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare held-out decoder probabilities with a reference across participants and time.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--observations", type=Path, help="Canonical held-out trial probabilities in CSV format.")
    source.add_argument("--refit-config", type=Path, help="Refit the neural-decode pipeline under blocked trial-label permutations.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="Plot participant time courses and means for each condition.")
    comparator = parser.add_mutually_exclusive_group()
    comparator.add_argument("--prior", nargs="+", type=float, help="Fixed probabilities in class order. Default is uniform.")
    comparator.add_argument("--reference-csv", type=Path, help="One trial-matched canonical comparator, e.g. task-only forecasts.")
    comparator.add_argument("--reference-decoder", help="One comparator condition from the same observations or refits.")
    parser.add_argument("--floor", type=float, default=1e-12)
    parser.add_argument("--class-groups", type=json.loads, help="JSON map from class names to coarse categories.")
    parser.add_argument("--window", nargs=3, action="append", default=[], metavar=("NAME", "START", "STOP"), help="Average fully contained test bins, in seconds. Repeatable.")
    parser.add_argument("--contrast", nargs=2, action="append", default=[], metavar=("LEFT", "RIGHT"), help="Paired LEFT minus RIGHT window gain. Repeatable.")
    parser.add_argument("--include-times", action="store_true", help="Include individual bins in the tested family even with --window.")
    parser.add_argument("--method", choices=("descriptive", "sign_flip"), help="For existing observations only. Sign flips require independent, symmetric participant effects.")
    parser.add_argument("--alternative", choices=ALTERNATIVES, default="greater")
    parser.add_argument("--permutations", type=int, help="Required for refits. Defaults to 9999 for sign flips.")
    parser.add_argument("--bootstrap", type=int, default=0, help="Optional participant resamples. Requires independent participants.")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0, help="Resampling seed, independent of the model seed.")
    parser.add_argument("--block-column", action="append", default=[], help="Additional exchangeability block in the refit dataset. Repeatable.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help='Refit config override, e.g. neural.models=["logistic"].')
    args = parser.parse_args(argv)
    try:
        windows = [(name, float(start), float(stop)) for name, start, stop in args.window]
        manifest = {}
        refits = None
        if args.refit_config:
            if args.method or args.reference_csv or args.permutations is None:
                parser.error("--refit-config requires --permutations and cannot use --method or a fixed --reference-csv.")
            from neureptrace.evidence_refits import neural_refits

            method = "refit"
            observed, draws, manifest["refit"] = neural_refits(
                args.refit_config, n_permutations=args.permutations, permutation_seed=args.seed, block_columns=args.block_column, overrides=args.overrides
            )
            frame = observed.frame
            refits = (draw.frame for draw in draws)
            manifest.update(config=_fingerprint(args.refit_config), overrides=args.overrides)
        else:
            method = args.method or "descriptive"
            if args.block_column or args.overrides or (args.permutations is not None and method == "descriptive"):
                parser.error("--block-column and --set require --refit-config. --permutations requires a test.")
            frame = _read_csv(args.observations)
            manifest["observations"] = _fingerprint(args.observations)
            if args.reference_csv:
                manifest["reference"] = _fingerprint(args.reference_csv)
        result = analyze_evidence(
            frame,
            method=method,
            alternative=args.alternative,
            n_permutations=args.permutations if args.permutations is not None else 9999,
            n_bootstrap=args.bootstrap,
            alpha=args.alpha,
            seed=args.seed,
            refits=refits,
            prior=args.prior,
            reference=_read_csv(args.reference_csv) if args.reference_csv else None,
            reference_decoder=args.reference_decoder,
            class_groups=args.class_groups,
            windows=windows,
            contrasts=args.contrast,
            include_times=args.include_times,
            floor=args.floor,
        )
        if args.refit_config:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            path = args.output_dir / "observations.csv"
            frame.to_csv(path, index=False)
            manifest["observations"] = _fingerprint(path)
        result.manifest.update(manifest)
        result.write(args.output_dir, plot=args.plot)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(result.endpoints)} endpoints to {args.output_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
