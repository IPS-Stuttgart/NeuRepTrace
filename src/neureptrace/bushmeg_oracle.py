"""BUSH-MEG diagnostics with deliberate access to evaluation labels.

Only full_access reproduces the manuscript oracle O. The held-out P4
comparison runs separately in bushmeg_protocol_controls.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Literal

OracleMode = Literal["full_access", "alignment_debug", "matched_overlap"]


def oracle_metadata(mode: OracleMode) -> dict[str, str | bool]:
    """Record both the access policy and the experiment that used it."""
    return {"protocol": "O", "oracle_mode": mode, "generalization_estimate": False}


def main(argv: Sequence[str] | None = None) -> int:
    from neureptrace import bushmeg_full_access_oracle as full
    from neureptrace import bushmeg_protocol4_oracle as alignment
    from neureptrace import bushmeg_task_controls as controls

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)

    access = modes.add_parser("full_access", help="Replay the primary scores and fit O on all 720 target trials.", description=full.__doc__)
    full.add_run_arguments(access)

    debug = modes.add_parser("alignment_debug", help="Compare source-LOSO alignments using scored target labels.", description=alignment.__doc__)
    alignment.add_run_arguments(debug)

    overlap = modes.add_parser(
        "matched_overlap", help="Measure the effect of reusing trials at a fixed anchor budget.",
        description="Fit anchors on E1 or E2 and score each on both subsets. Preprocessing stays fixed on separate calibration data.",
    )
    controls.add_run_arguments(overlap)

    args = parser.parse_args(argv)
    if args.mode == "full_access":
        return full.run_from_args(args)
    if args.mode == "alignment_debug":
        return alignment.run_from_args(args)
    controls.run(args.cache_dir, args.output_dir, args.targets, stage="matched_overlap")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
