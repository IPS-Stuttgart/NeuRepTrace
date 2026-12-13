import argparse
import sys

import mne
import numpy as np
import pandas as pd
import pytest

from neureptrace import cli, mne_time_decode, mne_time_decode_cli, mne_time_decode_ensemble, mne_time_decode_foldlocal, mne_time_decode_foldlocal_cli


@pytest.mark.parametrize(
    "module",
    [mne_time_decode_cli, mne_time_decode_foldlocal_cli],
)
def test_mne_time_decode_direct_help_does_not_conflict(module, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["neureptrace-mne-time-decode", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        module.main()

    assert exc_info.value.code == 0
    assert "--fieldtrip-root-path" in capsys.readouterr().out


@pytest.mark.parametrize(
    "command",
    ["mne-time-decode", "mne-time-decode-base"],
)
def test_grouped_mne_time_decode_help_does_not_conflict(command, capsys):
    with pytest.raises(SystemExit) as exc_info:
        cli.main([command, "--help"])

    assert exc_info.value.code == 0
    assert "--fieldtrip-root-path" in capsys.readouterr().out


@pytest.mark.parametrize("entry", ["mne-time-decode", "mne-time-decode-ensemble", "focused"])
def test_foldlocal_cli_decodes_held_out_sessions(entry, tmp_path, monkeypatch):
    """Exercise the actual parser, fold-local training and probability export."""
    metadata = pd.DataFrame({"session": np.repeat([1, 2], 8), "condition": ["face", "scene"] * 8})
    data = np.random.default_rng(13).normal(size=(16, 2, 8))
    data[8:] += 10
    epochs = tmp_path / "trial-epo.fif"
    mne.EpochsArray(data, mne.create_info(["C3", "C4"], 100, "eeg"), metadata=metadata, verbose=False).save(epochs, verbose=False)
    summary = tmp_path / "summary.csv"
    forecasts = tmp_path / "observations.csv"
    args = [
        "--epochs",
        str(epochs),
        "--label-column",
        "condition",
        "--group-column",
        "session",
        "--n-splits",
        "2",
        "--window-ms",
        "80",
        "--subject",
        "sub-01",
        "--out",
        str(summary),
        "--observations-out",
        str(forecasts),
    ]
    # Observe which trials actually fit the scaler, even when normalization
    # is disabled. A base-decoder fallback would bypass this call entirely.
    fit = mne_time_decode_foldlocal._fit_fold_epoch_normalization
    train_sets = []
    base_decoder = mne_time_decode.run_time_resolved_decode
    parser_init = argparse.ArgumentParser.__init__

    def record_fit(*args, train_idx, **kwargs):
        assert mne_time_decode.run_time_resolved_decode is base_decoder
        assert argparse.ArgumentParser.__init__ is parser_init
        train_sets.append(set(train_idx))
        return fit(*args, train_idx=train_idx, **kwargs)

    monkeypatch.setattr(mne_time_decode_foldlocal, "_fit_fold_epoch_normalization", record_fit)
    if entry != "focused":
        assert cli.main([entry, *args]) == 0
    else:
        monkeypatch.setattr(sys, "argv", ["neureptrace-mne-time-decode", *args, "--normalization", "subject_z", "--time-decode-backend", "auto"])
        mne_time_decode_foldlocal_cli.main()

    rows = pd.read_csv(forecasts)
    assert len(pd.read_csv(summary)) == len(train_sets) == 2
    assert sorted(rows.sample_index) == list(range(16))
    assert rows.backend.eq("sklearn").all()
    assert rows.normalization.eq("subject_z" if entry == "focused" else "none").all()
    np.testing.assert_allclose(rows.prob_class_0 + rows.prob_class_1, 1)
    for fold, test in rows.groupby("fold"):
        assert test.session.nunique() == 1
        assert train_sets[fold] == set(range(16)) - set(test.sample_index)


@pytest.mark.parametrize(
    "options",
    [
        ["--pseudo-label-self-training"],
        ["--pseudo-label-confidence-threshold", "0.85"],
        ["--decoder", "dann"],
        ["--decoder", "domain-adversarial"],
        ["--dann-hidden-units", "12"],
        ["--alignment-target-projection", "pseudo"],
        ["--time-decode-backend", "mne"],
    ],
)
@pytest.mark.parametrize("command", ["mne-time-decode", "mne-time-decode-ensemble"])
def test_foldlocal_cli_rejects_base_only_options_before_loading(command, options, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main([command, "--epochs", "missing-epo.fif", "--label-column", "label", "--out", "out.csv", *options])
    assert error.value.code == 2
    assert options[0] in capsys.readouterr().err


def test_base_cli_keeps_adaptation_options_and_fractional_fieldtrip_base(monkeypatch):
    class Dispatched(Exception):
        pass

    def check_base(**options):
        assert options["time_decode_backend"] == "auto"
        assert options["fieldtrip_label_base"] == 0.5
        assert options["pseudo_label_self_training"] is True
        assert options["pseudo_label_confidence_threshold"] == 0.85
        assert options["dann_hidden_units"] == 12
        raise Dispatched

    monkeypatch.setattr(mne_time_decode, "run_time_resolved_decode", check_base)
    with pytest.raises(Dispatched):
        cli.main(
            [
                "mne-time-decode-base",
                "--epochs",
                "unused.mat",
                "--input-format",
                "fieldtrip-mat",
                "--fieldtrip-label-base",
                "0.5",
                "--label-column",
                "label",
                "--out",
                "out.csv",
                "--pseudo-label-self-training",
                "--pseudo-label-confidence-threshold",
                "0.85",
                "--dann-hidden-units",
                "12",
            ]
        )


def test_foldlocal_ensemble_rejects_requested_self_training(tmp_path):
    with pytest.raises(ValueError, match="mne-time-decode-base"):
        mne_time_decode_ensemble.run_time_resolved_decode(
            epochs_path=tmp_path / "unused-epo.fif",
            label_column="label",
            out_path=tmp_path / "out.csv",
            pseudo_label_self_training=True,
        )
