"""Write small, explicitly artificial FieldTrip files for benchmark execution tests.

This is not BUSH-MEG data and cannot validate real-participant accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import savemat


def create_fixture(output_dir, *, n_channels=8, seed=20261214):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.glob("Part*Data.mat")):
        raise ValueError("Use a new fixture directory to avoid overwriting data")
    rng = np.random.default_rng(seed)
    times = np.arange(-300, 900) / 600.0
    labels = np.tile(np.arange(1, 5), 15)
    starts = np.tile(np.arange(12) * 1000 + 5000, 5)
    sampleinfo = np.column_stack((starts, starts + 2999))
    topographies = rng.normal(size=(4, n_channels))
    for participant in (1, 2, 3):
        trials = np.empty(len(labels), dtype=object)
        time_cells = np.empty(len(labels), dtype=object)
        for i, label in enumerate(labels):
            signal = rng.normal(size=(n_channels, len(times)))
            response = np.exp(-0.5 * ((times - 0.18) / 0.05)**2)
            oscillation = np.sin(2 * np.pi * (5 + 6 * label) * times)
            signal += topographies[label - 1, :, None] * (response + 0.15 * oscillation)
            trials[i] = signal
            time_cells[i] = times
        savemat(output_dir / f"Part{participant}Data.mat", {"data": {
            "trial": trials, "time": time_cells, "label": np.asarray([f"MEG{i + 1}" for i in range(n_channels)], dtype=object),
            "trialinfo": labels[:, None], "sampleinfo": sampleinfo,
        }}, do_compression=True)
    (output_dir / "SYNTHETIC_DATA.json").write_text(json.dumps({"data_kind": "synthetic", "seed": seed, "participants": [1, 2, 3], "n_channels": n_channels,
                                                            "purpose": "Execution-only artificial fixtures; not real BUSH-MEG or an accuracy result"}, indent=2) + "\n")
    common = dict(version=1, data_kind="synthetic", participants=[1, 2, 3], targets=[1, 2], budgets=[2], calibration_seeds=[0], model_seeds=[13],
                  segments="original", training=dict(epochs=1, batch_size=8, learning_rate=0.001, device="cpu", deterministic=True, threads=1))
    evoked = dict(common, track="evoked", protocols=["target_k", "target_full"],
                  models=["raw_logistic", "dct_logistic", "dct_lda", "eegnet", "eegnex", "eegtcnet", "ctnet", "atcnet"])
    spectral = dict(common, track="spectral", protocols=["target_full"], models=["raw_logistic", "bandpower_logistic", "bandpower_lda", "shallownet", "fbcnet"])
    for name, config in (("evoked", evoked), ("spectral", spectral)):
        (output_dir / f"synthetic_{name}.json").write_text(json.dumps(config, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-channels", type=int, default=8)
    args = parser.parse_args()
    if args.n_channels < 1:
        parser.error("--n-channels must be positive")
    create_fixture(args.output_dir, n_channels=args.n_channels)
    print("Created synthetic execution fixtures, not participant accuracy evidence.")


if __name__ == "__main__":
    main()
