from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

import db
from xgb_engine import FrozenXGBEngine

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='session', autouse=True)
def frozen_artifacts_unchanged():
    manifest = json.loads((Path(__file__).parent / 'frozen_artifacts.sha256.json').read_text())
    def verify():
        for name, expected in manifest.items():
            h = hashlib.sha256()
            with (ROOT / name).open('rb') as f:
                for chunk in iter(lambda: f.read(1024*1024), b''):
                    h.update(chunk)
            assert h.hexdigest() == expected, f'Frozen artifact changed: {name}'
    verify()
    yield
    verify()


@pytest.fixture(autouse=True)
def protect_production_db(monkeypatch):
    original = db.connect
    def guarded(path=None):
        assert path is not None, 'Tests must name a temporary database'
        assert Path(path).resolve() != Path(db.DEFAULT_DB).resolve(), 'Production DB forbidden'
        assert Path(path).resolve() != (ROOT / 'simulation_runs/sepsislens-simulator.db').resolve(), 'User simulator DB forbidden'
        return original(path)
    monkeypatch.setattr(db, 'connect', guarded)


@pytest.fixture
def engine(tmp_path):
    e = FrozenXGBEngine(tmp_path / 'integration.db')
    yield e
    e.close()


@pytest.fixture(scope='session')
def reference():
    # Independent reference: no FrozenXGBPredictor preprocessing/prediction.
    booster = xgb.Booster()
    booster.load_model(ROOT / 'xgb_model.json')
    imputer = joblib.load(ROOT / 'sepsis_imputer.joblib')
    names = imputer['feature_columns']
    assert len(names) == 40
    assert names == booster.feature_names
    assert imputer['method'] == 'patient_ffill_then_train_median'
    medians = pd.Series(imputer['medians'])[names]
    def batch(raw):
        ordered = raw.sort_values('ICULOS', kind='mergesort')
        # Source patients are independent. No global fill or future backfill.
        features = ordered[names].astype(float).ffill().fillna(medians)
        assert np.isfinite(features.to_numpy()).all()
        scores = booster.predict(xgb.DMatrix(features, feature_names=names))
        return features, scores.astype(np.float64)
    return batch


@pytest.fixture(scope='session')
def patients():
    selections = [('A','p000001'), ('A','p000002'), ('B','p100001'), ('B','p100002')]
    return [(hospital, pid, pd.read_csv(ROOT / f'training_set{hospital}' / f'{pid}.psv',
                                      sep='|', dtype=np.float64))
            for hospital, pid in selections]
