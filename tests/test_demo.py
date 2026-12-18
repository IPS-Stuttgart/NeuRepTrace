"""Compatibility checks for the installed demo and its source-checkout entry point."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from neureptrace import cli, demo

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "representation_evidence.py"


def test_source_example_reexports_the_packaged_simulation():
    example = runpy.run_path(str(EXAMPLE))
    for name in ("HANDS", "WINDOWS", "CONTRASTS", "simulate", "fit_predict", "main"):
        assert example[name] is getattr(demo, name)


def test_hand_only_control_keeps_trials_and_early_data():
    control = demo.simulate(42, hand_only=True)
    signal = demo.simulate(42)
    assert signal.metadata.equals(control.metadata)
    assert signal.data.shape == (128, 2, 8)
    np.testing.assert_array_equal(signal.data[:, 0], control.data[:, 0])
    np.testing.assert_array_equal(signal.data[:, 1, :4], control.data[:, 1, :4])
    np.testing.assert_allclose(np.abs(signal.data[:, 1, 4:] - control.data[:, 1, 4:]), 1.0)


def test_grouped_demo_help(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["help", "demo"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for flag in ("--permutations", "--condition-on-hand", "--hand-only", "--output-dir"):
        assert flag in help_text


def test_demo_rejects_nonpositive_refit_budget(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["demo", "--permutations", "0"])
    assert exc.value.code == 2
    assert "--permutations must be positive" in capsys.readouterr().err
