"""Manifest validation and benchmark preparation must agree on literal CSV identifiers."""

from unittest.mock import MagicMock

import pandas as pd
import pytest

from neureptrace.benchmark import run_benchmark_manifest
from neureptrace.metadata import prepare_binary_metadata
from neureptrace.validate_manifest import validate_manifest


@pytest.mark.parametrize("use_defaults", [False, True])
@pytest.mark.parametrize("from_events", [False, True])
def test_manifest_preserves_label_and_group_aliases(tmp_path, monkeypatch, use_defaults, from_events):
    codes = ["001", "1", "NA"]
    values = codes * 3
    groups = [code for code in codes for _ in codes]
    label, group = ("target", "batch") if use_defaults else ("1", "001")
    source = "NA" if from_events else label
    pd.DataFrame({source: values, group: groups}).to_csv(tmp_path / "input.csv", index=False)
    (tmp_path / "epochs.fif").touch()
    epochs = MagicMock(metadata=None)
    epochs.__len__.return_value = len(values)
    monkeypatch.setattr("neureptrace.validate_manifest.mne.read_epochs", lambda *args, **kwargs: epochs)

    row = {"subject": "NA", "epochs": "epochs.fif", "n_splits": 3}
    if not use_defaults:
        row.update(label_column=label, group_column=group)
    if from_events:
        row.update(events_csv="input.csv", source_column=source, positive_pattern="001", positive_label="001", negative_label="NA")
    else:
        row.update(metadata_csv="input.csv")
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame([row]).to_csv(manifest, index=False)
    defaults = {"default_label_column": "target", "default_group_column": "batch"}
    result, = validate_manifest(manifest, **defaults)
    assert result.subject == "NA"
    assert result.ok, result.messages

    if from_events:
        def fake_decode(**kwargs):
            assert kwargs["label_column"] == label
            assert kwargs["group_column"] == group
            prepared = pd.read_csv(kwargs["metadata_csv"], dtype=str, keep_default_na=False)
            assert prepared[group].tolist() == groups
            assert prepared[source].tolist() == values
            assert prepared[label].tolist() == ["001", "NA", "NA"] * 3
            return pd.DataFrame([dict(decoder="logistic", fold=0, time=0.1, accuracy=0.5, log_loss=0.7, brier=0.5, ece=0.1)])

        monkeypatch.setattr("neureptrace.benchmark.run_time_resolved_decode", fake_decode)
        run_benchmark_manifest(manifest, out_dir=tmp_path / "out", **defaults)


def test_binary_event_source_distinguishes_literal_na_from_empty(tmp_path):
    events = tmp_path / "events.csv"
    events.write_text("stimulus,amplitude\n001,0.2\n1,0.3\nNA,NA\n,0.5\n", encoding="utf-8")
    frame = prepare_binary_metadata(
        events, tmp_path / "labels.csv", source_column="stimulus", positive_pattern="^NA$", label_column="target",
    )
    assert frame["stimulus"].iloc[:3].tolist() == ["001", "1", "NA"]
    assert frame["target"].iloc[:3].tolist() == ["negative", "negative", "positive"]
    assert pd.isna(frame["target"].iloc[3])
    assert frame["amplitude"].iloc[0] == 0.2 and pd.isna(frame["amplitude"].iloc[2])
