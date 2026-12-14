"""Matched linear, temporal and optimization controls for the frozen BUSH-MEG run."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder

import bushmeg_neural_23 as frozen
from neureptrace.bushmeg_protocol_features import extract_subject
from neureptrace.decoding import build_brain_model
from neureptrace.io import fieldtrip_mat as ft

OLD_COMMIT = "0920a42dd6e9a127bde75e14c87d55e70e8633ca"
OLD_VERSIONS = {"torch": "2.8.0", "torchaudio": "2.8.0", "braindecode": "2.1.0", "skorch": "1.4.0", "numpy": "2.5.5", "scipy": "1.18.1", "scikit-learn": "1.10.0", "mne": "1.13.2"}
PARTICIPANTS = frozen.PARTICIPANTS
SEED = 13
SHUFFLE_SEED = 20261214
LINEARS = ("raw", "dct", "dct-white")
PHASES = ("linear-dct", "linear-dct-white", "linear-raw", "shuffle", "prestim", "budget")


def mirror_indices(times, response):
    desired = -times[response][::-1]
    result = np.argmin(np.abs(times[:, None] - desired), axis=0)
    np.testing.assert_allclose(times[result], desired, atol=1e-10)
    assert len(np.unique(result)) == len(response) and np.all(np.diff(result) == 1) and np.all(times[result] < 0)
    assert not np.intersect1d(result, response).size
    return result


def permute_blocks(labels, seed=SHUFFLE_SEED):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    assert labels.ndim == 2 and labels.shape[1] % 16 == 0
    classes = np.unique(labels)
    assert len(classes) == 16
    out = labels.copy()
    for person in range(len(labels)):
        for start in range(0, labels.shape[1], 16):
            block = labels[person, start : start + 16]
            np.testing.assert_array_equal(np.sort(block), classes)
            out[person, start : start + 16] = rng.permutation(block)
    return out


def inner_rows(arm, target, pool, test, groups):
    train, evaluation = frozen.fold_indices(arm, target, pool, test)
    if arm == "P1":
        # Rotate two validation sources. Neither is the final evaluation person.
        validation_people = [(target + delta) % len(pool) for delta in (1, 2)]
        validation = train[np.isin(train // 720, validation_people)]
    else:
        # Use the first available non-test segment as inner validation.
        segment = np.min(groups.reshape(-1)[train])
        validation = train[groups.reshape(-1)[train] == segment]
    fit = np.setdiff1d(train, validation)
    assert not np.intersect1d(fit, validation).size
    np.testing.assert_array_equal(np.sort(np.r_[fit, validation]), np.sort(train))
    assert not np.intersect1d(train, evaluation).size
    return train, fit, validation, evaluation


def cache_dir(tmp):
    return Path((tmp / "cache_path").read_text())


def record_path(cache, arm, model, target):
    return cache / f"{arm}-{model}-{target}.json"


def save(cache, arm, model, target, result):
    frozen._write_json(record_path(cache, arm, model, target), dict(arm=arm, model=model, target=target, **result))


def prepare(tmp):
    root = frozen.data_dir()
    digest = hashlib.sha256(Path(frozen.__file__).read_bytes())
    digest.update(json.dumps(OLD_VERSIONS, sort_keys=True).encode())
    digest.update(OLD_COMMIT.encode())
    shape = (23, 720, 273, 176)
    response = np.lib.format.open_memmap(tmp / "response.npy", mode="w+", dtype=np.float32, shape=shape)
    prestim = np.lib.format.open_memmap(tmp / "prestim.npy", mode="w+", dtype=np.float32, shape=shape)
    dcts = np.lib.format.open_memmap(tmp / "dct.npy", mode="w+", dtype=np.float64, shape=(23, 720, 20, 273))
    baseline = np.lib.format.open_memmap(tmp / "baseline.npy", mode="w+", dtype=np.float64, shape=(23, 720, 273))
    first = None
    labels, groups, pools, tests = [], [], [], []
    for i, pid in enumerate(PARTICIPANTS):
        path = root / f"Part{pid}Data.mat"
        subject = extract_subject(path, pid, "main", digest="transient")
        split = frozen.check_split(subject)
        assert len(subject.channels) == 273 and np.isclose(ft._sampling_frequency(subject.times), 600)
        if first is None:
            first = subject
        else:
            np.testing.assert_array_equal(first.channels, subject.channels)
            np.testing.assert_array_equal(first.times, subject.times)
            np.testing.assert_array_equal(first.dc_scale, subject.dc_scale)
        post_idx = frozen.response_indices(subject.times)
        pre_idx = mirror_indices(subject.times, post_idx)
        assert len(post_idx) == 176
        raw = ft._select_mat_variable(ft._loadmat(path), "data")
        trials = ft._normalize_trials(ft._get_field(raw, "trial"))
        info = ft._trialinfo_to_frame(ft._get_field(raw, "trialinfo"), n_trials=len(trials), columns=[ft.MetadataColumnSpec("code", 0)], require_rows_equal_trials=True)
        np.testing.assert_array_equal(subject.labels, info["code"].to_numpy())
        for row, trial in enumerate(trials):
            response[i, row] = trial[:, post_idx[0] : post_idx[-1] + 1]
            prestim[i, row] = trial[:, pre_idx[0] : pre_idx[-1] + 1]
        assert np.isfinite(response[i]).all() and np.isfinite(prestim[i]).all()
        dcts[i], baseline[i] = subject.dct, subject.baseline
        digest.update(split["manifest_sha256"].encode())
        for values in (response[i], subject.baseline, subject.dct, subject.times):
            digest.update(np.ascontiguousarray(values).view(np.uint8))
        labels.append(subject.labels)
        groups.append(subject.groups)
        pools.append(split["non_test_indices"])
        tests.append(split["evaluation_indices"])
        del raw, trials, subject
        print("Validated recording", i + 1, "of 23")
    for x in (response, prestim, dcts, baseline):
        x.flush()
    np.savez(tmp / "splits.npz", labels=np.stack(labels), groups=np.stack(groups), pool=pools, test=tests,
             dc_scale=first.dc_scale, sfreq=ft._sampling_frequency(first.times), permuted=permute_blocks(labels))
    old_cache = Path.home() / ".cache/neureptrace/bushmeg-neural-23" / digest.hexdigest()
    from bushmeg_neural_report import _blocks
    old_records = [json.loads(p.read_text()) for p in old_cache.glob("*.json")]
    _blocks(old_records, True)
    new_digest = hashlib.sha256(digest.digest())
    for name in ("bushmeg_atcnet_controls.py", "bushmeg_linear_controls.py", "bushmeg_controls_report.py"):
        new_digest.update(Path(__file__).with_name(name).read_bytes())
    new_digest.update(os.environ["GITHUB_SHA"].encode())
    cache = Path.home() / ".cache/neureptrace/bushmeg-atcnet-controls" / new_digest.hexdigest()
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    (tmp / "cache_path").write_text(str(cache))
    for row in old_records:
        if row["model"] == "dct-logistic" or (row["model"] == "atcnet" and row["seed"] == 13):
            model = "dct-reference" if row["model"] == "dct-logistic" else "atcnet-reference"
            save(cache, row["arm"], model, row["target"], {k: row[k] for k in ("hits", "log_loss")})
    print("Validated all 460 frozen scores against input fingerprints and 1,035 acquisition blocks.")


def load_data(tmp, name="response"):
    signals = np.load(tmp / f"{name}.npy", mmap_mode="r")
    return signals.reshape(-1, *signals.shape[2:])


def wanted(phase):
    if phase.startswith("linear-"):
        return [(arm, f"logistic-{phase[7:]}") for arm in ("P1", "P4")]
    if phase == "budget":
        return [("P4", f"atcnet-{epoch}") for epoch in (20, 40, 80)]
    return [("P1", f"atcnet-{phase}")]


def remaining(tmp, phase, indices):
    cache = cache_dir(tmp)
    return [i for i in indices if any(not record_path(cache, arm, model, PARTICIPANTS[i]).is_file() for arm, model in wanted(phase))]


def train_atc(train, labels, test, sfreq, checkpoints=(20,), callback=None, device="cuda"):
    from braindecode import EEGClassifier
    from skorch.callbacks import Callback
    import torch

    encoder = LabelEncoder()
    targets = encoder.fit_transform(labels).astype(np.int64)
    results = {}

    class Collect(Callback):
        def on_epoch_end(self, net, **kwargs):
            epoch = net.history[-1, "epoch"]
            if epoch in checkpoints:
                p = net.predict_proba(test)
                loss = float(net.history[-1, "train_loss"])
                results[epoch] = (encoder.classes_, p, loss)
                if callback is not None:
                    callback(epoch, encoder.classes_, p, loss)

    with torch.random.fork_rng(devices=None if device == "cuda" else []):
        torch.manual_seed(SEED)
        model = build_brain_model("atcnet", n_chans=train.shape[1], n_times=train.shape[2], n_classes=len(encoder.classes_), sfreq=sfreq)
        classifier = EEGClassifier(
            model, optimizer=torch.optim.AdamW, optimizer__weight_decay=1e-4, lr=1e-3,
            max_epochs=max(checkpoints), batch_size=64, iterator_train__drop_last=False,
            train_split=None, device=device, verbose=0, callbacks=[Collect()],
        )
        classifier.fit(train, targets)
    return results


def worker(tmp, phase, indices):
    cache = cache_dir(tmp)
    with np.load(tmp / "splits.npz") as file:
        labels, groups = file["labels"], file["groups"]
        pool, test = file["pool"], file["test"]
        sfreq, dc_scale, shuffled = float(file["sfreq"]), file["dc_scale"], file["permuted"]
    inputs = load_data(tmp, "prestim" if phase == "prestim" else "response")
    if phase.startswith("linear-"):
        from bushmeg_linear_controls import linear_control
        dcts = np.load(tmp / "dct.npy", mmap_mode="r").reshape(-1, 20, 273)
        baseline = np.load(tmp / "baseline.npy", mmap_mode="r").reshape(-1, 273)
    for count, i in enumerate(indices):
        pid = PARTICIPANTS[i]
        start = time.monotonic()
        if phase.startswith("linear-"):
            representation = phase[7:]
            for arm, model in wanted(phase):
                if record_path(cache, arm, model, pid).is_file():
                    continue
                train, inner_train, inner_valid, heldout = inner_rows(arm, i, pool, test, groups)
                result = linear_control(inputs, dcts, dc_scale, labels.reshape(-1), groups.reshape(-1),
                                        train, inner_train, inner_valid, heldout, representation, baseline_means=baseline)
                save(cache, arm, model, pid, result)
        else:
            import torch

            torch.set_num_threads(2)
            arm = "P4" if phase == "budget" else "P1"
            fit, evaluate = frozen.fold_indices(arm, i, pool, test)
            train, evaluation = frozen.scaled_fold(inputs, fit, evaluate)
            y = (shuffled if phase == "shuffle" else labels).reshape(-1)

            def collect(epoch, classes, p, training_loss):
                model = f"atcnet-{epoch}" if phase == "budget" else f"atcnet-{phase}"
                result = frozen.score(labels.reshape(-1)[evaluate], classes, p)
                save(cache, arm, model, pid, {**result, "train_loss": training_loss})

            train_atc(train, y[fit], evaluation, sfreq, (20, 40, 80) if phase == "budget" else (20,), collect)
            del train, evaluation
            gc.collect()
            torch.cuda.empty_cache()
        print("Completed", phase, "target", count + 1, "of", len(indices), "seconds", round(time.monotonic() - start, 1))


def run_phase(tmp, phase):
    indices = remaining(tmp, phase, range(23))
    if not indices:
        return
    if phase.startswith("linear-"):
        memory = {line.split(":")[0]: int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line}
        resources = [None, None] if memory["MemAvailable"] > 64 * 1024**2 else [None]
    else:
        import torch
        resources = [i for i in range(torch.cuda.device_count()) if torch.cuda.mem_get_info(i)[0] > 14 * 1024**3][:2]
        if not resources:
            raise RuntimeError("No GPU has sufficient available memory.")
    processes = []
    for rank, gpu in enumerate(resources):
        todo = indices[rank::len(resources)]
        if todo:
            env = dict(os.environ)
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            cmd = [sys.executable, __file__, "worker", phase, *map(str, todo)]
            processes.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in processes]
    if any(codes) or remaining(tmp, phase, indices):
        raise RuntimeError("Incomplete controls. Completed scores remain checkpointed locally.")


def publish(tmp, final=False):
    from bushmeg_controls_report import report
    records = [json.loads(p.read_text()) for p in cache_dir(tmp).glob("*.json")]
    out = tmp / "public"
    report(records, out, final)
    print((out / "report.md").read_text())
    if final:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as stream:
            stream.write((out / "report.md").read_text())


if __name__ == "__main__":
    os.umask(0o077)
    temp = Path(os.environ["PILOT_TMP"])
    stage = sys.argv[1]
    if stage == "worker":
        worker(temp, sys.argv[2], list(map(int, sys.argv[3:])))
    elif stage == "prepare":
        prepare(temp)
        publish(temp)
    elif stage == "finish":
        publish(temp, True)
    elif stage in PHASES:
        try:
            run_phase(temp, stage)
        finally:
            # Keep complete independent comparisons available after a failed fit.
            publish(temp)
    else:
        raise ValueError("Unknown stage")
