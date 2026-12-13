"""BUSH-MEG 23-person paired neural experiment on a trusted local GPU host.

Only group summaries go to the workflow artifact. The temporary input window,
trial labels and split indices stay in the job's private temporary directory.
Each completed fit contributes one hit count and one loss to a local checkpoint.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss
from sklearn.preprocessing import LabelEncoder, StandardScaler

from neureptrace.bushmeg_paired_protocols import PARTICIPANTS, _write_json, freeze_target_split
from neureptrace.bushmeg_protocol_controls import predict_controls
from neureptrace.bushmeg_protocol_features import CENTERS, WIDTH, extract_subject
from neureptrace.bushmeg_source_loso import WindowSpec, _sample_indices_for_window
from neureptrace.decoding import BrainDecoder, build_brain_model
from neureptrace.decoding.brain_decoder import _fit_classifier
from neureptrace.io import fieldtrip_mat as ft

SEEDS = (13, 29, 47)
MODELS = ("atcnet", "ctnet", "eegnex")
EPOCHS = 20
BATCH = 64
STAGES = {
    "within-attention": ("P4", MODELS[:2], SEEDS),
    "within-eegnex": ("P4", MODELS[2:], SEEDS),
    "transfer-atcnet-13": ("P1", ("atcnet",), SEEDS[:1]),
    "transfer-atcnet-29-47": ("P1", ("atcnet",), SEEDS[1:]),
    "transfer-ctnet": ("P1", ("ctnet",), SEEDS),
    **{f"transfer-eegnex-{s}": ("P1", ("eegnex",), (s,)) for s in SEEDS},
}


def data_dir():
    roots = [Path(os.environ["BUSH_MEG_DATA_DIR"])] if os.getenv("BUSH_MEG_DATA_DIR") else []
    for folder in ("/home/github-runner/.cache/datasets", "/mnt/lexar4tb/datasets"):
        roots.extend(p.parent for p in Path(folder).glob("**/Part1Data.mat"))
    for root in roots:
        if all((root / f"Part{pid}Data.mat").is_file() for pid in PARTICIPANTS):
            return root
    raise FileNotFoundError("Complete BUSH-MEG main-task cache required.")


def response_indices(times):
    idx = np.unique(np.concatenate([_sample_indices_for_window(times, WindowSpec(c, WIDTH)) for c in CENTERS]))
    assert np.all(np.diff(idx) == 1)
    return idx


def copy_epochs(path, subject, output):
    # Reuse the validated FieldTrip trial ordering and check the label vector
    # again when reopening the MAT file for raw response samples.
    raw = ft._select_mat_variable(ft._loadmat(path), "data")
    trials = ft._normalize_trials(ft._get_field(raw, "trial"))
    idx = response_indices(subject.times)
    info = ft._trialinfo_to_frame(
        ft._get_field(raw, "trialinfo"), n_trials=len(trials), columns=[ft.MetadataColumnSpec("code", 0)], require_rows_equal_trials=True
    )
    np.testing.assert_array_equal(subject.labels, info["code"].to_numpy())
    for row, trial in enumerate(trials):
        output[row] = trial[:, idx[0] : idx[-1] + 1]
    assert np.isfinite(output).all()


def check_split(subject):
    manifest = freeze_target_split(subject, (8,), (0,))
    pool = np.array(manifest["non_test_indices"])
    test = np.array(manifest["evaluation_indices"])
    assert manifest["split_unit"] == "group" and manifest["sample_overlap_check"]["intervals_checked"] == 720
    assert len(pool) == 576 and len(test) == 144
    np.testing.assert_array_equal(np.sort(np.r_[pool, test]), np.arange(720))
    assert not np.intersect1d(subject.groups[pool], subject.groups[test]).size
    assert len(np.unique(subject.groups[test])) == 1
    for rows, count in ((pool, 36), (test, 9)):
        np.testing.assert_array_equal(np.unique(subject.labels[rows], return_counts=True)[1], np.full(16, count))
    return manifest


def score(truth, classes, proba):
    assert proba.shape == (144, 16) and np.isfinite(proba).all() and np.all(proba >= 0)
    np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-5)
    # Exactly nine test trials in each of the 16 classes, so hits / 144 = BA.
    hits = int(np.count_nonzero(classes[proba.argmax(axis=1)] == truth))
    return {"hits": hits, "log_loss": float(log_loss(truth, proba, labels=classes))}


def cache_dir(tmp):
    return Path((tmp / "cache_path").read_text())


def checkpoint(cache, arm, model, seed, pid):
    return cache / f"{arm}-{model}-{seed}-{pid}.json"


def save_result(cache, arm, model, seed, pid, result):
    _write_json(checkpoint(cache, arm, model, seed, pid), dict(arm=arm, model=model, seed=seed, target=pid, **result))


def prepare(tmp):
    root = data_dir()
    assert len(PARTICIPANTS) == 23
    base = hashlib.sha256(Path(__file__).read_bytes())
    versions = {name: version(name) for name in ("torch", "torchaudio", "braindecode", "skorch", "numpy", "scipy", "scikit-learn", "mne")}
    print("Software", versions)
    base.update(json.dumps(versions, sort_keys=True).encode())
    base.update(os.environ["GITHUB_SHA"].encode())
    subjects, splits = [], []
    signals = np.lib.format.open_memmap(tmp / "windows.npy", mode="w+", dtype=np.float32, shape=(len(PARTICIPANTS), 720, 273, 176))
    for i, pid in enumerate(PARTICIPANTS):
        path = root / f"Part{pid}Data.mat"
        subject = extract_subject(path, pid, "main", digest="transient")
        assert len(subject.channels) == 273 and np.isclose(ft._sampling_frequency(subject.times), 600)
        if subjects:
            np.testing.assert_array_equal(subject.channels, subjects[0].channels)
            np.testing.assert_array_equal(subject.times, subjects[0].times)
            np.testing.assert_array_equal(np.unique(subject.labels), np.unique(subjects[0].labels))
        split = check_split(subject)
        copy_epochs(path, subject, signals[i])
        base.update(split["manifest_sha256"].encode())
        for a in (signals[i], subject.baseline, subject.dct, subject.times):
            base.update(np.ascontiguousarray(a).view(np.uint8))
        subjects.append(subject)
        splits.append(split)
        print("Validated recording", i + 1, "of", len(PARTICIPANTS))
    signals.flush()
    del signals
    np.savez(
        tmp / "splits.npz",
        labels=np.stack([subject.labels for subject in subjects]),
        pool=np.stack([s["non_test_indices"] for s in splits]),
        test=np.stack([s["evaluation_indices"] for s in splits]),
        sfreq=ft._sampling_frequency(subjects[0].times),
    )
    cache = Path.home() / ".cache" / "neureptrace" / "bushmeg-neural-23" / base.hexdigest()
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    (tmp / "cache_path").write_text(str(cache))
    print("Verified 23 matched splits. Reusing", len(list(cache.glob("*.json"))), "completed score records.")
    for i, (pid, subject, split) in enumerate(zip(PARTICIPANTS, subjects, splits, strict=True)):
        if all(checkpoint(cache, arm, "dct-logistic", 0, pid).is_file() for arm in ("P1", "P4")):
            continue
        sources = [other for j, other in enumerate(subjects) if i != j]
        classes, controls, diagnostics = predict_controls(subject, sources, split)
        assert diagnostics["source_training_rows"] == 15840
        assert {row["arm"]: row["target_labeled"] for row in controls if row["arm"] in ("P1", "P4")} == {"P1": 0, "P4": 576}
        for row in controls:
            if row["arm"] in ("P1", "P4"):
                result = score(subject.labels[split["evaluation_indices"]], classes, row["probabilities"])
                save_result(cache, row["arm"], "dct-logistic", 0, pid, result)
        print("DCT controls complete", i + 1, "of", len(subjects))


def fold_indices(arm, index, pool, test):
    entries = np.arange(len(pool) * 720).reshape(-1, 720)
    evaluation = entries[index, test[index]]
    if arm == "P1":
        train = np.delete(entries, index, axis=0).reshape(-1)
        assert np.all(train // 720 != index)
    elif arm == "P4":
        train = entries[index, pool[index]]
    else:
        raise ValueError(arm)
    assert not np.intersect1d(train, evaluation).size
    return train, evaluation


def scaled_fold(data, train, test):
    """Chunk the same train-only channel z-score as MNE Scaler(scalings='mean')."""
    def blocks(rows):
        for start in range(0, len(rows), 128):
            x = data[rows[start : start + 128]].astype(np.float64)
            yield start, x.transpose(0, 2, 1).reshape(-1, x.shape[1])

    scaler = StandardScaler()
    for _, x in blocks(train):
        scaler.partial_fit(x)

    def transform(rows):
        out = np.empty((len(rows), *data.shape[1:]), dtype=np.float32)
        for start, x in blocks(rows):
            z = scaler.transform(x, copy=False).reshape(-1, data.shape[2], data.shape[1])
            out[start : start + len(z)] = z.transpose(0, 2, 1)
        return out

    return transform(train), transform(test)


def predict(name, seed, train, labels, test, sfreq, *, device="cuda", epochs=EPOCHS):
    """Reuse the pilot's Braindecode network factory, optimizer and training routine."""
    import torch

    encoder = LabelEncoder()
    targets = encoder.fit_transform(labels).astype(np.int64)
    estimator = BrainDecoder(name, sfreq=sfreq, epochs=epochs, batch_size=BATCH, seed=seed, device=device)
    with torch.random.fork_rng(devices=None if device == "cuda" else []):
        torch.manual_seed(seed)
        network = build_brain_model(name, n_chans=train.shape[1], n_times=train.shape[2], n_classes=len(encoder.classes_), sfreq=sfreq)
        classifier = _fit_classifier(estimator, network, train, targets)
    return encoder.classes_, classifier.predict_proba(test)


def tasks(stage, index, cache):
    arm, models, seeds = STAGES[stage]
    pid = PARTICIPANTS[index]
    return [(model, seed) for model in models for seed in seeds if not checkpoint(cache, arm, model, seed, pid).exists()]


def worker(tmp, stage, indices):
    import torch

    torch.set_num_threads(2)
    cache = cache_dir(tmp)
    inputs = np.load(tmp / "windows.npy", mmap_mode="r")
    data = inputs.reshape(-1, *inputs.shape[2:])
    with np.load(tmp / "splits.npz") as split:
        labels = split["labels"].reshape(-1)
        sfreq = float(split["sfreq"])
        pool, test = split["pool"], split["test"]
    arm = STAGES[stage][0]
    scheduled = sum(len(tasks(stage, i, cache)) for i in indices)
    done = 0
    for index in indices:
        todo = tasks(stage, index, cache)
        if not todo:
            continue
        fit, evaluate = fold_indices(arm, index, pool, test)
        assert len(fit) == (15840 if arm == "P1" else 576) and len(evaluate) == 144
        train, held_out = scaled_fold(data, fit, evaluate)
        for model, seed in todo:
            start = time.monotonic()
            classes, p = predict(model, seed, train, labels[fit], held_out, sfreq)
            result = score(labels[evaluate], classes, p)
            save_result(cache, arm, model, seed, PARTICIPANTS[index], result)
            gc.collect()
            torch.cuda.empty_cache()
            done += 1
            print(stage, model, seed, "worker progress", done, "/", scheduled, "seconds", round(time.monotonic() - start, 1))
        del train, held_out


def train_stage(tmp, stage):
    import torch

    cache = cache_dir(tmp)
    pending = [i for i in range(len(PARTICIPANTS)) if tasks(stage, i, cache)]
    if not pending:
        print("All fits for this stage are available.")
        return
    gpus = [i for i in range(torch.cuda.device_count()) if torch.cuda.mem_get_info(i)[0] > 14 * 1024**3][:2]
    if not gpus:
        raise RuntimeError("No GPU has sufficient free memory. Rerun the job to resume from local scores.")
    print("GPUs available", len(gpus), "targets remaining", len(pending))
    processes = []
    for rank, gpu in enumerate(gpus):
        indices = pending[rank::len(gpus)]
        if indices:
            command = [sys.executable, __file__, "worker", stage, *map(str, indices)]
            processes.append(subprocess.Popen(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}))
    codes = [process.wait() for process in processes]
    if any(codes) or any(tasks(stage, i, cache) for i in pending):
        raise RuntimeError("Incomplete stage. Finished fits are checkpointed locally.")


def publish(tmp, final):
    from bushmeg_neural_report import report

    cache = cache_dir(tmp)
    rows = [json.loads(p.read_text()) for p in sorted(cache.glob("*.json"))]
    out = tmp / "public"
    out.mkdir(exist_ok=True)
    report(rows, out, final)
    print((out / "report.md").read_text())
    if final:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as dest:
            dest.write((out / "report.md").read_text())


if __name__ == "__main__":
    os.umask(0o077)
    folder = Path(os.environ["PILOT_TMP"])
    phase = sys.argv[1]
    if phase == "worker":
        worker(folder, sys.argv[2], [int(value) for value in sys.argv[3:]])
    elif phase == "prepare":
        prepare(folder)
        publish(folder, False)
    elif phase == "finish":
        publish(folder, True)
    elif phase in STAGES:
        train_stage(folder, phase)
        publish(folder, False)
    else:
        raise ValueError("Unknown stage")
