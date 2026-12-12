import numpy as np
import pytest
import xgboost as xgb

from xgb_explain import explain_patient,XGBExplanationError
from xgb_predictor import FEATURES


def test_exact_frozen_xgboost_treeshap(engine,patients,reference):
    raw=patients[0][2].iloc[:6]
    explanation=explain_patient(engine.pred,raw)
    assert explanation['model_fingerprint']==engine.fingerprint
    assert explanation['iculos']==6
    assert len(explanation['attributions'])==40
    assert [r['feature'] for r in explanation['attributions']]==FEATURES
    assert abs(explanation['score_raw']-reference(raw)[1][-1])<=1e-6
    total=explanation['base_value']+sum(r['contribution'] for r in explanation['attributions'])
    assert np.isclose(total,explanation['model_margin'],atol=1e-5,rtol=1e-6)
    assert abs(1/(1+np.exp(-explanation['model_margin']))-explanation['score_raw'])<=1e-6
    assert explanation['calibration_status']=='uncalibrated'
    assert 'does not establish clinical causation' in explanation['notice']


def test_treeshap_failure_never_fabricated(engine,patients,monkeypatch):
    def fail(*args,**kw): raise RuntimeError('native TreeSHAP failed')
    monkeypatch.setattr(xgb.Booster,'predict',fail)
    with pytest.raises(XGBExplanationError,match='native TreeSHAP failed'):
        explain_patient(engine.pred,patients[0][2].iloc[:1])


def test_treeshap_feature_alignment_fails(engine,patients,monkeypatch):
    prepare=engine.pred.prepare_features
    monkeypatch.setattr(engine.pred,'prepare_features',lambda raw: prepare(raw)[list(reversed(FEATURES))])
    with pytest.raises(XGBExplanationError,match='feature order'):
        explain_patient(engine.pred,patients[0][2].iloc[:1])
