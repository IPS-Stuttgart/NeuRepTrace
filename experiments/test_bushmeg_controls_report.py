"""Verify paired statistics and the boundary around private score records."""

import csv

import pytest

from bushmeg_controls_report import C_GRID, LINEAR, PARTICIPANTS, PLAN, REFERENCES, report


def _rows():
    for arm, models in PLAN.items():
        for model in models:
            for target in PARTICIPANTS:
                difference = 0 if model == "dct-reference" else (6 if model == "atcnet-reference" else (12 if target <= 3 else 6))
                row = dict(arm=arm, model=model, target=target, hits=72 + difference, log_loss=2.0 - difference / 100)
                if model in LINEAR:
                    row.update(selected_C=C_GRID[target % 4], selection_loss=2.1, n_iter=10)
                if model in ("atcnet-20", "atcnet-40", "atcnet-80"):
                    row["train_loss"] = 1 / int(model.rsplit("-", 1)[1])
                yield row


def _read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def test_complete_paired_report_and_penalty_counts(tmp_path):
    rows = list(_rows())
    assert len(rows) == 345
    report(rows[::-1], tmp_path, final=True)
    summary = _read(tmp_path / "summary.csv")
    penalties = _read(tmp_path / "regularization.csv")
    assert len(summary) == 30 and len(penalties) == 48
    assert set(p.name for p in tmp_path.iterdir()) == {"summary.csv", "regularization.csv", "report.md"}
    assert all("target" not in r and "hits" not in r for r in summary + penalties)
    overall, nonpilot = [r for r in summary if r["model"] == "logistic-raw" and r["protocol"] == "P1"]
    assert (overall["atcnet_wins"], overall["atcnet_ties"], overall["atcnet_losses"]) == ("3", "20", "0")
    assert float(overall["delta_vs_atcnet_pp"]) == pytest.approx(100 * 18 / (144 * 23))
    assert float(overall["delta_vs_dct_pp"]) == pytest.approx(100 * (6 * 23 + 18) / (144 * 23))
    assert float(overall["delta_vs_atcnet_log_loss"]) == pytest.approx(-0.18 / 23)
    assert nonpilot["atcnet_ties"] == "20"
    assert float(nonpilot["atcnet_ci_low_pp"]) == float(nonpilot["atcnet_ci_high_pp"]) == 0
    assert float(nonpilot["delta_vs_atcnet_pp"]) == 0
    for row in summary:
        for name in ("dct", "atcnet"):
            assert sum(int(row[f"{name}_{kind}"]) for kind in ("wins", "ties", "losses")) == int(row["n_participants"])
    for cohort in ("all_23", "nonpilot_20"):
        chosen = [r for r in penalties if r["cohort"] == cohort and r["protocol"] == "P1" and r["model"] == "logistic-raw"]
        assert sum(int(r["n_selected"]) for r in chosen) == int(chosen[0]["n_participants"])
        assert all(r["n_with_selected_C"] == r["n_participants"] for r in chosen)
    checkpoints = [r for r in summary if r["protocol"] == "P4" and r["model"] in ("atcnet-20", "atcnet-40", "atcnet-80")]
    assert all(float(r["train_loss"]) == pytest.approx(1 / int(r["model"].rsplit("-", 1)[1])) for r in checkpoints)


def test_interim_reports_only_complete_blocks(tmp_path):
    rows = [r for r in _rows() if r["model"] in REFERENCES or r["model"] == "atcnet-20" or r["target"] > 3]
    report(rows, tmp_path, final=False)
    summary = _read(tmp_path / "summary.csv")
    assert len(summary) == 10
    assert {r["model"] for r in summary} == {*REFERENCES, "atcnet-20"}
    assert not _read(tmp_path / "regularization.csv")
    with pytest.raises(ValueError, match="Incomplete final"):
        report(rows, tmp_path, final=True)


def test_missing_reference_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="Incomplete reference"):
        report([r for r in _rows() if r["model"] != "atcnet-reference"], tmp_path, final=False)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("change", [{}, {"target": 5}, {"model": "atcnet-shuffle", "arm": "P4"}, {"hits": 145}, {"log_loss": float("nan")}, {"train_loss": -1}, {"selected_C": 0.5}])
def test_invalid_or_duplicate_record_rejected_before_export(tmp_path, change):
    rows = list(_rows())
    with pytest.raises(ValueError):
        report([rows[0] | change, *rows], tmp_path, final=False)
    assert not list(tmp_path.iterdir())
