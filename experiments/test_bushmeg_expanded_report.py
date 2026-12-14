"""Check participant-level pairing, complete-cell gates and aggregate exports."""

import csv

import pytest

from bushmeg_expanded_report import C_GRIDS, EPOCHS, LINEAR, NEURAL, PARTICIPANTS, PLAN, SEEDS, report


def _rows():
    for (arm, fold), models in PLAN.items():
        for model, seeds in models.items():
            for seed in seeds:
                for index, target in enumerate(PARTICIPANTS):
                    hits = 50 + index % 7 + (10 if fold == "alternate" else 0)
                    if model in NEURAL:
                        hits += SEEDS.index(seed) + 5
                    row = dict(arm=arm, fold=fold, model=model, seed=seed, target=target, hits=hits, log_loss=3 - hits / 100)
                    if model in LINEAR:
                        grid = C_GRIDS[arm]
                        selected = grid[index % len(grid)]
                        boundary = "low" if selected == grid[0] else "high" if selected == grid[-1] else "interior"
                        row.update(selected_C=selected, selection_loss=2.2, n_iter=11, selection_boundary=boundary, c_grid=list(grid))
                    if model in NEURAL:
                        row["train_loss"] = 1 - hits / 200
                    if model == "atcnet-selected":
                        row["selected_epoch"] = EPOCHS[(index + SEEDS.index(seed)) % len(EPOCHS)]
                    yield row


def _read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def _select(rows, **fields):
    return [r for r in rows if all(r[k] == v for k, v in fields.items())]


def test_complete_report_exports_only_group_summaries(tmp_path):
    rows = list(_rows())
    assert len(rows) == 851
    rows[0]["private_metadata"] = "DO_NOT_EXPORT_THIS_RECORD"
    progress = report(rows[::-1], tmp_path, final=True)
    assert progress == dict(saved_records=851, planned_records=851, complete_blocks=37, planned_blocks=37)
    assert {p.name for p in tmp_path.iterdir()} == {"summary.csv", "regularization.csv", "epochs.csv", "by_seed.csv", "report.md"}
    summary = _read(tmp_path / "summary.csv")
    penalties = _read(tmp_path / "regularization.csv")
    epochs = _read(tmp_path / "epochs.csv")
    per_seed = _read(tmp_path / "by_seed.csv")
    assert (len(summary), len(penalties), len(epochs), len(per_seed)) == (56, 180, 18, 104)
    for row in summary + penalties + epochs + per_seed:
        assert not {"target", "hits", "private_metadata"}.intersection(row)
    assert not any("DO_NOT_EXPORT_THIS_RECORD" in p.read_text() for p in tmp_path.iterdir())
    assert not _select(summary, fold="both", model="dct-reference")
    for row in summary:
        names = ("dct", "atcnet") if row["protocol"] == "P1" else ("white",)
        for name in names:
            assert sum(int(row[f"{name}_{kind}"]) for kind in ("wins", "ties", "losses")) == int(row["n_participants"])
        for name in {"dct", "atcnet", "white"}.difference(names):
            assert row[f"{name}_delta_pp"] == row[f"{name}_wins"] == ""
    for cohort, size in (("all_23", 23), ("nonpilot_20", 20)):
        for view, folds in (("frozen", 1), ("alternate", 1), ("both", 2)):
            selection = _select(penalties, cohort=cohort, protocol="P4", fold=view, model="logistic-raw-wide")
            assert sum(int(r["n_selected"]) for r in selection) == size * folds
            assert all(int(r["n_with_selected_C"]) == int(r["n_planned_selections"]) == size * folds for r in selection)
            chosen = _select(epochs, cohort=cohort, fold=view)
            assert sum(int(r["n_selected"]) for r in chosen) == size * folds * 3
            assert all(int(r["n_with_selected_epoch"]) == int(r["n_planned_selections"]) == size * folds * 3 for r in chosen)
    assert {float(r["selected_C"]) for r in penalties if r["protocol"] == "P1"} == set(C_GRIDS["P1"])
    assert {float(r["selected_C"]) for r in penalties if r["protocol"] == "P4"} == set(C_GRIDS["P4"])


def test_pairing_averages_seeds_and_segments_before_comparing_people(tmp_path):
    rows = list(_rows())
    for row in rows:
        if row["arm"] == "P4" and row["model"] == "logistic-dct-white-wide":
            row.update(hits=60 if row["fold"] == "frozen" else 90, log_loss=3 if row["fold"] == "frozen" else 1)
        if row["model"] == "atcnet-80":
            index = SEEDS.index(row["seed"])
            hits, loss = ((0, 90, 90), (6, 1.5, 1.5)) if row["fold"] == "frozen" else ((144, 72, 54), (2.5, 0.25, 0.25))
            row.update(hits=hits[index], log_loss=loss[index])
        if row["arm"] == "P1" and row["model"] == "atcnet-reference":
            row.update(hits=60, log_loss=2)
        if row["arm"] == "P1" and row["model"] == "logistic-dct-wide":
            difference = 6 if row["target"] in (1, 2, 3) else 0
            row.update(hits=60 + difference, log_loss=2 - difference / 100)
    report(rows, tmp_path, final=True)
    summary = _read(tmp_path / "summary.csv")
    for row in _select(summary, model="atcnet-80"):
        assert row["white_ties"] == row["n_participants"]
        assert row["white_wins"] == row["white_losses"] == "0"
        assert float(row["white_delta_pp"]) == float(row["white_ci_low_pp"]) == float(row["white_ci_high_pp"]) == 0
        assert float(row["white_delta_log_loss"]) == float(row["white_log_loss_ci_low"]) == float(row["white_log_loss_ci_high"]) == 0
    both = _select(summary, cohort="all_23", fold="both", model="atcnet-80")[0]
    assert float(both["balanced_accuracy"]) == pytest.approx(75 / 144)
    assert float(both["log_loss"]) == 2
    assert (both["n_participants"], both["n_seeds"], both["n_folds"], both["n_score_records"]) == ("23", "3", "2", "138")
    seeds = _select(_read(tmp_path / "by_seed.csv"), cohort="all_23", fold="both", model="atcnet-80")
    assert [float(r["balanced_accuracy"]) for r in seeds] == pytest.approx([72 / 144, 81 / 144, 72 / 144])
    overall, nonpilot = _select(summary, protocol="P1", model="logistic-dct-wide")
    assert (overall["atcnet_wins"], overall["atcnet_ties"], overall["atcnet_losses"]) == ("3", "20", "0")
    assert float(overall["atcnet_delta_pp"]) == pytest.approx(100 * 18 / (144 * 23))
    assert float(overall["atcnet_delta_log_loss"]) == pytest.approx(-0.18 / 23)
    assert nonpilot["atcnet_ties"] == "20" and float(nonpilot["atcnet_delta_pp"]) == 0


def test_incomplete_seed_or_segment_omits_whole_model_from_both_cohorts(tmp_path):
    rows = [r for r in _rows() if not (r["fold"] == "alternate" and r["model"] == "atcnet-80" and r["seed"] == 47 and r["target"] == PARTICIPANTS[0])]
    progress = report(rows, tmp_path)
    assert progress["saved_records"] == 850 and progress["complete_blocks"] == 36
    for name in ("summary.csv", "by_seed.csv"):
        output = _read(tmp_path / name)
        assert _select(output, fold="frozen", model="atcnet-80")
        assert not _select(output, fold="alternate", model="atcnet-80")
        assert not _select(output, fold="both", model="atcnet-80")
    with pytest.raises(ValueError, match="Incomplete final"):
        report([r for r in _rows() if r["seed"] != 47], tmp_path / "invalid", final=True)
    assert not (tmp_path / "invalid").exists()


def test_missing_interim_reference_leaves_comparisons_blank(tmp_path):
    rows = [r for r in _rows() if not (r["arm"] == "P1" and r["model"] == "dct-reference")
            and not (r["fold"] == "alternate" and r["model"] == "logistic-dct-white-wide")]
    report(rows, tmp_path)
    summary = _read(tmp_path / "summary.csv")
    p1 = _select(summary, protocol="P1", model="logistic-raw-wide")
    assert p1 and all(r["dct_delta_pp"] == r["dct_wins"] == "" and r["atcnet_delta_pp"] != "" for r in p1)
    for view in ("alternate", "both"):
        missing = _select(summary, fold=view, model="atcnet-80")
        assert missing and all(r["white_delta_pp"] == r["white_wins"] == "" for r in missing)
    assert "pending" in (tmp_path / "report.md").read_text()


def test_empty_interim_writes_headers_and_zero_progress(tmp_path):
    progress = report([], tmp_path)
    assert progress["saved_records"] == progress["complete_blocks"] == 0
    assert "Validated 0 of 851" in (tmp_path / "report.md").read_text()
    assert all(not _read(tmp_path / name) for name in ("summary.csv", "by_seed.csv", "regularization.csv", "epochs.csv"))


@pytest.mark.parametrize("change", [
    {"fold": "alternate"}, {"target": 999}, {"seed": True}, {"hits": 144.0}, {"hits": 145},
    {"log_loss": float("nan")}, {"log_loss": float("inf")}, {"train_loss": -1}, {"n_iter": 0},
])
def test_invalid_record_rejected_before_export(tmp_path, change):
    rows = list(_rows())
    rows[0].update(change)
    with pytest.raises(ValueError):
        report(rows, tmp_path)
    assert not list(tmp_path.iterdir())


def test_duplicate_cell_rejected_before_export(tmp_path):
    rows = list(_rows())
    with pytest.raises(ValueError, match="Duplicate"):
        report([rows[0], *rows], tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("change", [
    {"selected_C": 10.0, "selection_boundary": "interior"},
    {"c_grid": list(C_GRIDS["P4"])},
    {"selected_C": 1.0, "selection_boundary": "interior"},
])
def test_p1_regularization_uses_its_own_grid_and_boundaries(tmp_path, change):
    rows = list(_rows())
    record = next(r for r in rows if r["arm"] == "P1" and r["model"] in LINEAR)
    record.update(change)
    with pytest.raises(ValueError, match="regularization"):
        report(rows, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("epoch", [True, 30, 80.0])
def test_selected_epoch_must_be_a_planned_integer(tmp_path, epoch):
    rows = list(_rows())
    next(r for r in rows if r["model"] == "atcnet-selected")["selected_epoch"] = epoch
    with pytest.raises(ValueError, match="selected epoch"):
        report(rows, tmp_path)
    assert not list(tmp_path.iterdir())


def test_missing_optional_metadata_has_explicit_denominators(tmp_path):
    rows = list(_rows())
    for row in rows:
        if row["model"] in LINEAR:
            row.pop("selected_C")
            row.pop("selection_boundary")
        if row["model"] == "atcnet-selected":
            row.pop("selected_epoch")
    report(rows, tmp_path, final=True)
    penalties = _read(tmp_path / "regularization.csv")
    epochs = _read(tmp_path / "epochs.csv")
    assert all(r["n_with_selected_C"] == r["n_selected"] == "0" and int(r["n_planned_selections"]) > 0 for r in penalties)
    assert all(r["n_with_selected_epoch"] == r["n_selected"] == "0" and int(r["n_planned_selections"]) > 0 for r in epochs)
