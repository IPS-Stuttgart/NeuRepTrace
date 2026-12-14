"""Segment, resource and resume invariants for the expanded experiment."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

import bushmeg_expanded_controls as control


def make_splits():
    groups = np.tile(np.repeat(np.arange(5), 144), (23, 1))
    test = np.stack([np.flatnonzero(groups[i] == i % 5) for i in range(23)])
    pool = np.stack([np.flatnonzero(groups[i] != i % 5) for i in range(23)])
    return groups, pool, test


def test_alternate_segment_is_fixed_disjoint_and_keeps_inner_groups_separate():
    groups, pool, test = make_splits()
    alt_pool, alt_test = control.alternate_splits(groups, pool, test)
    again = control.alternate_splits(groups, pool, test)
    np.testing.assert_array_equal(alt_pool, again[0])
    np.testing.assert_array_equal(alt_test, again[1])
    for i in range(23):
        assert not np.intersect1d(test[i], alt_test[i]).size
        np.testing.assert_array_equal(np.sort(np.r_[alt_pool[i], alt_test[i]]), np.arange(720))
        fit, inner, validation, evaluation = control.previous.inner_rows('P4', i, alt_pool, alt_test, groups)
        assert tuple(map(len, (fit, inner, validation, evaluation))) == (576, 432, 144, 144)
        assert not np.intersect1d(inner, validation).size
        assert not np.intersect1d(fit, evaluation).size
        assert not np.intersect1d(groups.reshape(-1)[inner], groups.reshape(-1)[validation]).size
        assert not np.intersect1d(groups.reshape(-1)[fit], groups.reshape(-1)[evaluation]).size


def test_non_segment_frozen_test_is_rejected():
    groups, pool, test = make_splits()
    test[0, 0], pool[0, 0] = pool[0, 0], test[0, 0]
    with pytest.raises(ValueError, match='one acquisition segment'):
        control.alternate_splits(groups, pool, test)


def test_data_digest_includes_values_dtype_shape_and_name():
    def digest(name, x):
        out = hashlib.sha256()
        control.array_digest(out, name, x)
        return out.hexdigest()
    values = np.arange(8).reshape(2, 4)
    expected = digest('x', values)
    assert expected == digest('x', np.asfortranarray(values))
    assert len({expected, digest('y', values), digest('x', values + 1), digest('x', values.astype(float)), digest('x', values.ravel())}) == 5
    assert digest('sfreq', np.asarray(600.0))


def test_resource_gate_runs_before_preparation(monkeypatch, tmp_path):
    monkeypatch.setattr(control, 'memory_available', lambda: 7 * 1024**3)
    monkeypatch.setattr(control.shutil, 'disk_usage', lambda path: SimpleNamespace(free=100 * 1024**3))
    monkeypatch.setattr(control.previous, 'prepare', lambda path: pytest.fail('Unsafe input preparation started'))
    with pytest.raises(RuntimeError, match='Insufficient'):
        control.prepare(tmp_path)


def test_resume_only_skips_complete_neural_bundles(tmp_path):
    assert len(control.tasks(tmp_path, 'linear-raw')) == 69
    assert len(control.tasks(tmp_path, 'neural-frozen')) == 69
    target = control.PARTICIPANTS[0]
    score = {'hits': 9, 'log_loss': 2.8}
    for epoch in control.EPOCHS:
        control.save(tmp_path, 'P4', 'frozen', f'atcnet-{epoch}', 13, target, score)
    assert len(control.tasks(tmp_path, 'neural-frozen')) == 69
    control.save(tmp_path, 'P4', 'frozen', 'atcnet-selected', 13, target, score)
    assert len(control.tasks(tmp_path, 'neural-frozen')) == 68
    assert len(control.tasks(tmp_path, 'neural-alternate')) == 69
    control.save(tmp_path, 'P1', 'frozen', 'logistic-raw-wide', 0, target, score)
    assert len(control.tasks(tmp_path, 'linear-raw')) == 68


def test_public_provenance_keeps_only_the_cohort_size():
    private = {'spec': {'participants': [1, 2, 3], 'seeds': [13, 29, 47]}, 'data_sha256': 'fixture'}
    public = control.public_metadata(private)
    assert public['spec'] == {'n_participants': 3, 'seeds': [13, 29, 47]}
    assert private['spec']['participants'] == [1, 2, 3]
