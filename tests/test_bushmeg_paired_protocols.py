import json

import numpy as np

from neureptrace import bushmeg_paired_protocols as paired
from neureptrace.bushmeg_protocol_features import SubjectFeatures


def test_five_fits_use_the_frozen_target_split(tmp_path, monkeypatch):
    """Exercise numeric FieldTrip labels all the way through sklearn scoring."""
    rng = np.random.default_rng(16)
    labels = np.tile(np.arange(1, 17), 6)
    starts = np.tile(np.arange(32) * 10, 3)
    people = (1, 2, 3)
    records = {}
    for pid in people:
        records[pid] = SubjectFeatures(
            participant=str(pid),
            task="main",
            dct=rng.normal(size=(len(labels), 4, 6)),
            baseline=rng.normal(size=(len(labels), 6)),
            dc_scale=np.ones(4),
            labels=labels,
            trial_ids=np.arange(len(labels)),
            groups=np.repeat(np.arange(3), 32),
            sampleinfo=np.column_stack((starts, starts + 9)),
            channels=np.array(list("abcdef")),
            times=np.arange(4),
            sha256=str(pid),
        )
    monkeypatch.setattr(paired, "PARTICIPANTS", people)
    monkeypatch.setattr(paired, "load_subject", lambda directory, pid: records[pid])
    paired.run(tmp_path, tmp_path, [1], [1, 2], [0])
    fold = json.loads((tmp_path / "fold-1.json").read_text())
    split = json.loads((tmp_path / "manifests" / "part-1.json").read_text())
    assert fold["evaluation_sha256"] == split["evaluation_sha256"]
    assert fold["n_sources"] == 2
    for cell in fold["cells"]:
        assert cell["n_test"] == 32 and cell["status"] == "ok"
        assert len(cell["balanced_accuracy"]) == 5
        assert all(0 <= score <= 1 for score in cell["balanced_accuracy"].values())
        assert cell["diagnostics"]["rotation_probability_error"] < 1e-6
