"""Run a synthetic movement-decoding experiment on the CPU.

This simulation encodes the hand from 100 ms and the finger from 200 ms.
Use --hand-only to remove the finger signal while keeping the same noise.
The default is a quick pipeline check with a minimum p-value of 0.1.
Choose a larger permutation budget in advance for finer resolution.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neureptrace.evidence import analyze_evidence
from neureptrace.evidence_refits import permutation_refits
from neureptrace.io.dataset import EpochDataset
from neureptrace.neural_decode import evaluate_neural_decoders

HANDS = {"L-index": "left", "L-thumb": "left", "R-index": "right", "R-thumb": "right"}
WINDOWS = [("early", 0.100, 0.200), ("late", 0.200, 0.300)]
CONTRASTS = [("late", "early")]


def simulate(seed, *, hand_only=False):
    rng = np.random.default_rng(seed)
    # Four participants, each with eight independently generated trials per class.
    labels = np.concatenate([rng.permutation(list(HANDS) * 8) for _ in range(4)])
    metadata = pd.DataFrame({"subject": np.repeat(["A", "B", "C", "D"], 32), "movement": labels})
    metadata["hand"] = metadata.movement.map(HANDS)
    times = np.arange(4, 12) / 40  # 40 Hz, four samples in each 100 ms bin
    data = rng.normal(size=(len(labels), 2, len(times)))
    hand = np.where(metadata.movement.str.startswith("L"), -1, 1)
    data[:, 0, :] += hand[:, None]
    if not hand_only:
        finger = np.where(metadata.movement.str.endswith("index"), -1, 1)
        data[:, 1, times >= 0.200] += finger[:, None]
    return EpochDataset(data, times, ["sensor1", "sensor2"], metadata, name="synthetic-movements")


def fit_predict(epochs, seed):
    # Fit new scalers and logistic models in each training fold and time bin.
    _, predictions = evaluate_neural_decoders(
        epochs,
        label_column="movement",
        group_column="subject",
        protocol="loso",
        models=["logistic"],
        window_ms=100,
        seed=seed,
    )
    return predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--permutations", type=int, default=9, help="Number of label reassignments to refit (default: 9).")
    parser.add_argument("--condition-on-hand", action="store_true", help="Preserve hand identity and only randomize finger assignment within hand.")
    parser.add_argument("--hand-only", action="store_true", help="Simulate the negative control without a finger signal.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/representation_evidence"), help="Directory for observations and reports (default: %(default)s).")
    args = parser.parse_args(argv)
    if args.permutations < 1:
        parser.error("--permutations must be positive")

    # The assignment null determines which part of the task structure stays intact.
    observed, draws, manifest = permutation_refits(
        simulate(seed=42, hand_only=args.hand_only),
        fit_predict,
        label_column="movement",
        group_column="subject",
        n_permutations=args.permutations,
        block_columns=["hand"] if args.condition_on_hand else [],
        model_seed=13,
        permutation_seed=17,
    )
    result = analyze_evidence(
        observed.frame,
        method="refit",
        refits=(draw.frame for draw in draws),
        n_permutations=args.permutations,
        seed=17,
        alternative="greater",
        class_groups=HANDS,
        windows=WINDOWS,
        contrasts=CONTRASTS,
    )
    result.manifest.update(refit=manifest, simulation_seed=42, hand_only=args.hand_only)
    result.write(args.output_dir, plot=True)
    observed.to_csv(args.output_dir / "observations.csv")

    print("Simulated hand signal only." if args.hand_only else "Simulated hand signal with late finger information.")
    print("Mean gain over a uniform forecast in bits. Between = hand. Within = finger given hand.")
    print(result.endpoints[["component", "name", "mean_effect", "p_fwer"]].to_string(index=False, float_format="{:.4f}".format))
    stats = result.manifest["inference"]
    print(f"Omnibus p = {stats['p_omnibus']:.5g}. Minimum possible p = {stats['p_floor']:.5g}.")
    print("Labels were shuffled within participant and hand." if args.condition_on_hand else "Labels were shuffled within participant.")
    print("The refits test exchangeability within these blocks. They cannot establish a precise onset or a change between two informative windows.")
    print(f"Report written to {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
