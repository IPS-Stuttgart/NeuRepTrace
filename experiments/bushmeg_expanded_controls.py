"""Wider penalties and nested ATCNet budget checks on two fixed segments."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

import bushmeg_atcnet_controls as previous
import bushmeg_neural_23 as frozen

PARTICIPANTS = frozen.PARTICIPANTS
SEEDS = (13, 29, 47)
EPOCHS = (20, 40, 80)
SOURCE_GRID = (1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0)
TARGET_GRID = (*SOURCE_GRID, 10.0, 100.0)
PHASES = ('linear-dct-white', 'linear-dct', 'neural-frozen', 'neural-alternate', 'linear-raw')
SPEC = {
    'schema': 1,
    'participants': list(PARTICIPANTS),
    'seeds': list(SEEDS),
    'epoch_candidates': list(EPOCHS),
    'source_C_grid': list(SOURCE_GRID),
    'target_C_grid': list(TARGET_GRID),
    'alternate_segment': 'first chronological segment outside the frozen test',
    'alternate_training_order_seed': 20261214,
    'selection': 'inner validation log loss; smallest C or epoch breaks ties',
    'linear_initialization': 'fresh for every candidate and outer refit',
    'expected_records': 851,
}


def memory_available():
    fields = {line.split(':')[0]: int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if ':' in line}
    return fields['MemAvailable'] * 1024


def require_resources(directory, minimum_memory_gib=24, minimum_disk_gib=20):
    available, disk = memory_available(), shutil.disk_usage(directory).free
    print(f'Available RAM {available / 1024**3:.1f} GiB; temporary disk {disk / 1024**3:.1f} GiB', flush=True)
    if available < minimum_memory_gib * 1024**3 or disk < minimum_disk_gib * 1024**3:
        raise RuntimeError('Insufficient available resources for input preparation. Retry when the host is less occupied.')


def alternate_splits(groups, pool, test):
    """Choose another complete acquisition segment without consulting scores."""
    groups, pool, test = map(np.asarray, (groups, pool, test))
    if groups.shape != (len(PARTICIPANTS), 720) or pool.shape != (len(PARTICIPANTS), 576) or test.shape != (len(PARTICIPANTS), 144):
        raise ValueError('Unexpected split dimensions')
    other_pool, other_test = [], []
    for i, pid in enumerate(PARTICIPANTS):
        np.testing.assert_array_equal(np.unique(groups[i], return_counts=True)[1], np.full(5, 144))
        np.testing.assert_array_equal(np.sort(np.r_[pool[i], test[i]]), np.arange(720))
        if len(np.unique(groups[i, test[i]])) != 1:
            raise ValueError('Frozen test must be one acquisition segment')
        segment = np.min(groups[i, pool[i]])
        selected = np.flatnonzero(groups[i] == segment)
        remaining = np.flatnonzero(groups[i] != segment)
        assert not np.intersect1d(selected, test[i]).size
        other_test.append(selected)
        other_pool.append(np.random.default_rng(20261214 + pid).permutation(remaining))
    return np.stack(other_pool), np.stack(other_test)


def array_digest(digest, name, values):
    values = np.asarray(values)
    digest.update(json.dumps([name, list(values.shape), values.dtype.str]).encode())
    if not values.flags.c_contiguous:
        values = np.ascontiguousarray(values)
    raw = memoryview(values).cast('B')
    for start in range(0, len(raw), 16 * 1024**2):
        digest.update(raw[start : start + 16 * 1024**2])


def fingerprints(tmp):
    data = hashlib.sha256()
    for name in ('response', 'dct', 'baseline'):
        array_digest(data, name, np.load(tmp / f'{name}.npy', mmap_mode='r'))
    with np.load(tmp / 'expanded_splits.npz') as splits:
        for name in sorted(splits.files):
            array_digest(data, name, splits[name])
    repo = Path(__file__).resolve().parents[1]
    paths = sorted((repo / 'src').rglob('*.py'))
    paths += [Path(__file__).with_name(name) for name in (
        'bushmeg_expanded_controls.py', 'bushmeg_expanded_linear.py', 'bushmeg_expanded_neural.py',
        'bushmeg_neural_23.py', 'bushmeg_atcnet_controls.py', 'bushmeg_linear_controls.py',
    )]
    code = hashlib.sha256()
    for path in paths:
        code.update(str(path.relative_to(repo)).encode())
        code.update(path.read_bytes())
    return data.hexdigest(), code.hexdigest()


def cache_dir(tmp):
    return Path((tmp / 'expanded_cache_path').read_text())


def record_path(cache, arm, fold, model, seed, target):
    return cache / 'records' / f'{arm}-{fold}-{model}-{seed}-{target}.json'


def save(cache, arm, fold, model, seed, target, result):
    row = dict(arm=arm, fold=fold, model=model, seed=seed, target=target, **result)
    frozen._write_json(record_path(cache, arm, fold, model, seed, target), row)


def prepare(tmp):
    require_resources(tmp)
    actual_versions = {name: version(name) for name in previous.OLD_VERSIONS}
    if actual_versions != previous.OLD_VERSIONS:
        raise RuntimeError('The expanded experiment requires the frozen package versions')
    previous.prepare(tmp)
    references = [json.loads(p.read_text()) for p in previous.cache_dir(tmp).glob('*.json')]
    references = [r for r in references if r['model'] in ('dct-reference', 'atcnet-reference')]
    if len(references) != 92:
        raise RuntimeError('Expected all 92 fingerprinted frozen reference scores')
    with np.load(tmp / 'splits.npz') as file:
        values = {name: file[name] for name in ('labels', 'groups', 'pool', 'test', 'sfreq', 'dc_scale')}
    alt_pool, alt_test = alternate_splits(values['groups'], values['pool'], values['test'])
    for i in range(len(PARTICIPANTS)):
        for rows in (values['test'][i], alt_test[i]):
            np.testing.assert_array_equal(np.unique(values['labels'][i, rows], return_counts=True)[1], np.full(16, 9))
    np.savez(tmp / 'expanded_splits.npz', **values, alternate_pool=alt_pool, alternate_test=alt_test)
    (tmp / 'prestim.npy').unlink()
    data_sha, code_sha = fingerprints(tmp)
    manifest = dict(spec=SPEC, versions=actual_versions, data_sha256=data_sha, code_sha256=code_sha)
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    cache = Path.home() / '.cache/neureptrace/bushmeg-expanded' / key
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    existing = cache / 'manifest.json'
    if existing.exists() and json.loads(existing.read_text()) != manifest:
        raise RuntimeError('Cache manifest mismatch')
    frozen._write_json(existing, manifest)
    (tmp / 'expanded_cache_path').write_text(str(cache))
    for row in references:
        seed = 0 if row['model'] == 'dct-reference' else 13
        save(cache, row['arm'], 'frozen', row['model'], seed, row['target'], {k: row[k] for k in ('hits', 'log_loss')})
    print('Prepared two distinct held-out segments per participant and validated frozen references.', flush=True)
    progress(cache)


def tasks(cache, phase):
    pending = []
    for index, target in enumerate(PARTICIPANTS):
        if phase.startswith('linear-'):
            model = f'logistic-{phase[7:]}-wide'
            for arm, fold in (('P1', 'frozen'), ('P4', 'frozen'), ('P4', 'alternate')):
                if not record_path(cache, arm, fold, model, 0, target).exists():
                    pending.append([index, arm, fold, 0])
        else:
            fold = phase[7:]
            for seed in SEEDS:
                names = [f'atcnet-{epoch}' for epoch in EPOCHS] + ['atcnet-selected']
                if any(not record_path(cache, 'P4', fold, name, seed, target).exists() for name in names):
                    pending.append([index, 'P4', fold, seed])
    return pending


def progress(cache):
    counts = {}
    for path in (cache / 'records').glob('*.json'):
        row = json.loads(path.read_text())
        key = '/'.join(str(row[name]) for name in ('arm', 'fold', 'model', 'seed'))
        counts[key] = counts.get(key, 0) + 1
    print('Completed private score counts', json.dumps(counts, sort_keys=True), flush=True)


def worker(tmp, phase, assignment):
    from bushmeg_expanded_linear import expanded_linear_control
    from bushmeg_expanded_neural import neural_control

    cache = cache_dir(tmp)
    with np.load(tmp / 'expanded_splits.npz') as file:
        values = {name: file[name] for name in file.files}
    inputs = previous.load_data(tmp)
    dct = np.load(tmp / 'dct.npy', mmap_mode='r').reshape(-1, 20, 273)
    baseline = np.load(tmp / 'baseline.npy', mmap_mode='r').reshape(-1, 273)
    labels, groups = values['labels'].reshape(-1), values['groups']
    jobs = json.loads((tmp / assignment).read_text())
    for index, arm, fold, seed in jobs:
        pool = values['pool' if fold == 'frozen' else 'alternate_pool']
        test = values['test' if fold == 'frozen' else 'alternate_test']
        fit, inner, validation, evaluation = previous.inner_rows(arm, index, pool, test, groups)
        target = PARTICIPANTS[index]
        fit_cache = cache / 'fits' / f'{phase}-{arm}-{fold}-{seed}-{target}'
        if phase.startswith('linear-'):
            result = expanded_linear_control(
                inputs, dct, values['dc_scale'], labels, groups.reshape(-1), fit, inner, validation, evaluation, phase[7:],
                baseline_means=baseline, checkpoint_dir=fit_cache, c_grid=SOURCE_GRID if arm == 'P1' else TARGET_GRID,
            )
            save(cache, arm, fold, f'logistic-{phase[7:]}-wide', 0, target, result)
        else:
            import torch
            torch.set_num_threads(2)
            results = neural_control(inputs, labels, fit, inner, validation, evaluation, float(values['sfreq']), seed, checkpoint_dir=fit_cache)
            for epoch, result in results.items():
                save(cache, arm, fold, f'atcnet-{epoch}', seed, target, result)
        gc.collect()
        if phase.startswith('neural-'):
            torch.cuda.empty_cache()
        progress(cache)


def stop_workers(processes):
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for process in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def run_phase(tmp, phase):
    cache = cache_dir(tmp)
    pending = tasks(cache, phase)
    if not pending:
        progress(cache)
        return
    if phase.startswith('linear-'):
        require_resources(tmp, minimum_memory_gib=16, minimum_disk_gib=2)
        count = 1 if phase == 'linear-raw' or memory_available() < 48 * 1024**3 else 2
        resources = [None] * count
    else:
        import torch
        require_resources(tmp, minimum_memory_gib=12, minimum_disk_gib=2)
        resources = [i for i in range(torch.cuda.device_count()) if torch.cuda.mem_get_info(i)[0] > 14 * 1024**3][:2]
        if not resources:
            raise RuntimeError('No GPU has sufficient available memory')
    processes = []
    old_handlers = {sig: signal.signal(sig, signal.default_int_handler) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        for rank, gpu in enumerate(resources):
            assigned = pending[rank::len(resources)]
            if not assigned:
                continue
            filename = f'assignment-{phase}-{rank}.json'
            frozen._write_json(tmp / filename, assigned)
            env = dict(os.environ)
            if gpu is not None:
                env['CUDA_VISIBLE_DEVICES'] = str(gpu)
            processes.append(subprocess.Popen([sys.executable, __file__, 'worker', phase, filename], env=env, start_new_session=True))
        codes = [process.wait() for process in processes]
        if any(codes) or tasks(cache, phase):
            raise RuntimeError('Incomplete expanded phase; completed fit and selection checkpoints remain on the host')
    finally:
        stop_workers(processes)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def public_metadata(manifest):
    metadata = dict(manifest)
    metadata['spec'] = dict(manifest['spec'])
    metadata['spec']['n_participants'] = len(metadata['spec'].pop('participants'))
    return metadata


def publish(tmp, final=False):
    from bushmeg_expanded_report import report

    cache = cache_dir(tmp)
    rows = [json.loads(path.read_text()) for path in (cache / 'records').glob('*.json')]
    output = tmp / 'public'
    report(rows, output, final=final)
    metadata = public_metadata(json.loads((cache / 'manifest.json').read_text()))
    metadata.update(code_commit=os.getenv('GITHUB_SHA'), workflow_run=os.getenv('GITHUB_RUN_ID'), workflow_attempt=os.getenv('GITHUB_RUN_ATTEMPT'))
    metadata.update(completed_scalar_records=len(rows), final=final)
    frozen._write_json(output / 'provenance.json', metadata)
    print((output / 'report.md').read_text(), flush=True)
    if final and os.getenv('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as stream:
            stream.write((output / 'report.md').read_text())


if __name__ == '__main__':
    os.umask(0o077)
    temporary = Path(os.environ['PILOT_TMP'])
    stage = sys.argv[1]
    if stage == 'worker':
        worker(temporary, sys.argv[2], sys.argv[3])
    elif stage == 'prepare':
        prepare(temporary)
        publish(temporary)
    elif stage == 'finish':
        publish(temporary, final=True)
    elif stage in PHASES:
        try:
            run_phase(temporary, stage)
        finally:
            publish(temporary)
    else:
        raise ValueError('Unknown expanded experiment stage')
