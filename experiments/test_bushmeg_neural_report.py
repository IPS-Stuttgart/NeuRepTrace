"""Regression tests for the private-to-aggregate scoring boundary."""

import csv

import pytest

from bushmeg_neural_report import ARMS, BASELINE, PARTICIPANTS, PLAN, report


def _rows():
    for arm in ARMS:
        for model, seeds in PLAN.items():
            for seed in seeds:
                for target in PARTICIPANTS:
                    difference = 0 if not seed else (12 if target <= 3 else {13: -3, 29: 0, 47: 3}[seed])
                    yield dict(arm=arm, model=model, seed=seed, target=target, hits=72 + difference, log_loss=2.0 + difference / 100)


def _read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def test_paired_averages_exclude_pilot_and_count_people_once(tmp_path):
    report(list(_rows())[::-1], tmp_path, final=True)
    summary = _read(tmp_path / "summary.csv")
    seeds = _read(tmp_path / "by_seed.csv")
    assert len(summary) == 16 and len(seeds) == 40
    assert all("target" not in row and "hits" not in row for row in summary + seeds)
    assert set(p.name for p in tmp_path.iterdir()) == {"summary.csv", "by_seed.csv", "report.md"}
    all_targets, nonpilot = [r for r in summary if r["model"] == "atcnet" and r["protocol"] == "P1"]
    assert (all_targets["wins"], all_targets["ties"], all_targets["losses"]) == ("3", "20", "0")
    assert float(all_targets["delta_pp"]) == pytest.approx(100 * 36 / (144 * 23))
    assert float(all_targets["delta_log_loss"]) == pytest.approx(0.36 / 23)
    assert nonpilot["ties"] == "20" and nonpilot["cohort"] == "nonpilot_20"
    assert float(nonpilot["balanced_accuracy"]) == 0.5
    assert float(nonpilot["ci_low_pp"]) == float(nonpilot["ci_high_pp"]) == 0


def test_interim_omits_incomplete_seeds_even_if_nonpilot_complete(tmp_path):
    rows = [r for r in _rows() if r["model"] == BASELINE or r["seed"] == 13 or r["target"] > 3]
    report(rows, tmp_path, final=False)
    assert {r["seeds"] for r in _read(tmp_path / "summary.csv")} == {"0", "13"}
    assert {r["seed"] for r in _read(tmp_path / "by_seed.csv")} == {"0", "13"}
    with pytest.raises(ValueError, match="Incomplete"):
        report(rows, tmp_path, final=True)


@pytest.mark.parametrize("change", [{}, {"target": 5}, {"seed": 12}, {"model": "other"}, {"arm": "P2"}, {"hits": 145}, {"log_loss": float("nan")}])
def test_bad_cells_rejected_before_export(tmp_path, change):
    rows = list(_rows())
    with pytest.raises(ValueError):
        report([rows[0] | change, *rows], tmp_path, final=False)
    assert not list(tmp_path.iterdir())
