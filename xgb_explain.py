"""Exact frozen XGBoost TreeSHAP. Attribution is not clinical causation."""
import numpy as np
import xgboost as xgb

from xgb_predictor import FEATURES


class XGBExplanationError(RuntimeError):
    pass


ATTRIBUTION_NOTICE = (
    'TreeSHAP describes attribution to this frozen model’s raw log-odds output; '
    'it does not establish clinical causation or a calibrated clinical probability.'
)


def explain_patient(predictor, history):
    """Explain the latest revealed row using XGBoost's native exact TreeSHAP.

    Do not fabricate fallback values; callers must display an unavailable state
    when this raises. No LightGBM object is imported or used here.
    """
    try:
        features = predictor.prepare_features(history).iloc[[-1]]
        booster = predictor.model.get_booster()
        if list(features.columns) != FEATURES or booster.feature_names != FEATURES:
            raise XGBExplanationError('TreeSHAP feature order does not match the frozen model')
        matrix = xgb.DMatrix(features, feature_names=FEATURES)
        values = np.asarray(booster.predict(matrix, pred_contribs=True, approx_contribs=False))
        margin = float(booster.predict(matrix, output_margin=True)[0])
        score = float(booster.predict(matrix)[0])
        if values.shape != (1, 41) or not np.isfinite(values).all():
            raise XGBExplanationError('Invalid 40-feature TreeSHAP attribution')
        if not np.isclose(values.sum(dtype=np.float64), margin, atol=1e-5, rtol=1e-6):
            raise XGBExplanationError('TreeSHAP attribution does not reconstruct model margin')
        return {
            'method': 'XGBoost native exact TreeSHAP',
            'model_fingerprint': predictor.fingerprint,
            'iculos': int(features.ICULOS.iloc[0]),
            'score_raw': score,
            'calibration_status': 'uncalibrated',
            'output_units': 'raw log-odds',
            'base_value': float(values[0,-1]),
            'model_margin': margin,
            'attributions': [dict(feature=name, value=float(features[name].iloc[0]),
                                  contribution=float(values[0,i]))
                             for i,name in enumerate(FEATURES)],
            'notice': ATTRIBUTION_NOTICE,
        }
    except XGBExplanationError:
        raise
    except Exception as exc:
        raise XGBExplanationError(f'XGBoost TreeSHAP unavailable: {exc}') from exc
