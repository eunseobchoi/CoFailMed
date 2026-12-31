"""Historical support comparisons in the two recomputation wrappers."""
import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

import recompute_amos as amos
from recompute_controls import compare_recorded_support


RECORDED = {'n_pools_total': 3, 'n_pools_supported': 2}
CURRENT = {**RECORDED, 'n_pools_finite': 2, 'n_pools_numerically_ineligible': 0}


@pytest.fixture
def frame():
    return pd.DataFrame({
        'case': range(120),
        'modality': ['ct'] * 60 + ['mri'] * 60,
        **{system: 0.5 for system in amos.SYSTEMS},
    })


def test_extra_missing_modality(frame):
    frame.loc[120] = {'case': 120, 'modality': None, **dict.fromkeys(amos.SYSTEMS, 0.5)}
    with pytest.raises(ValueError, match='60 CT and 60 MRI'):
        amos.validate_frame(frame)


def run_amos(frame, tmp_path, monkeypatch, actual, metric='M_eff'):
    def metrics(support):
        return {'ct': {metric: {'rows': [{'support': support}]}}}

    csv = tmp_path / 'cases.csv'
    reference = tmp_path / 'metrics.json'
    out = tmp_path / 'out.json'
    frame.to_csv(csv, index=False)
    reference.write_text(json.dumps({'by_modality': metrics(RECORDED)}))
    scorer = SimpleNamespace(aggregate_metrics=lambda _: metrics(actual))
    monkeypatch.setattr(amos, 'load_scorer', lambda: scorer)
    monkeypatch.setattr(sys, 'argv', ['recompute_amos', '--input-csv', str(csv),
                                     '--reference-metrics', str(reference), '--out', str(out)])
    return amos.main()


def test_historical_support(frame, tmp_path, monkeypatch):
    assert compare_recorded_support(dict.__eq__, CURRENT, RECORDED)
    assert run_amos(frame, tmp_path, monkeypatch, CURRENT) == 0


@pytest.mark.parametrize('change', [
    {'n_pools_finite': 0},
    {'n_pools_numerically_ineligible': 1},
    {'unexpected': 0},
])
def test_invalid_extra_fields(frame, tmp_path, monkeypatch, change):
    actual = {**CURRENT, **change}
    with pytest.raises(ValueError, match='unexpected support'):
        compare_recorded_support(dict.__eq__, actual, RECORDED)
    with pytest.raises(RuntimeError, match='numeric field mismatch'):
        run_amos(frame, tmp_path, monkeypatch, actual)


def test_recorded_drift(frame, tmp_path, monkeypatch):
    actual = {**CURRENT, 'n_pools_total': 4}
    assert not compare_recorded_support(dict.__eq__, actual, RECORDED)
    assert run_amos(frame, tmp_path, monkeypatch, actual) == 1


def test_amos_diagnostics_outside_meff(frame, tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match='numeric field mismatch'):
        run_amos(frame, tmp_path, monkeypatch, CURRENT, metric='other')


def test_missing_recorded_field(frame, tmp_path, monkeypatch):
    actual = CURRENT.copy()
    del actual['n_pools_total']
    assert not compare_recorded_support(dict.__eq__, actual, RECORDED)
    with pytest.raises(RuntimeError, match='missing=.*n_pools_total'):
        run_amos(frame, tmp_path, monkeypatch, actual)
