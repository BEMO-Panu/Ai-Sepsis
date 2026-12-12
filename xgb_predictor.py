from pathlib import Path
import hashlib

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb


ROOT = Path(__file__).resolve().parent

MODEL_FILE = ROOT / "xgb_model.json"
IMPUTER_FILE = ROOT / "sepsis_imputer.joblib"

THRESHOLD = 0.629168272018

FEATURES = [
    "HR", "O2Sat", "Temp", "SBP", "MAP",
    "DBP", "Resp", "EtCO2", "BaseExcess",
    "HCO3", "FiO2", "pH", "PaCO2", "SaO2",
    "AST", "BUN", "Alkalinephos", "Calcium",
    "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium",
    "Phosphate", "Potassium", "Bilirubin_total",
    "TroponinI", "Hct", "Hgb", "PTT",
    "WBC", "Fibrinogen", "Platelets",
    "Age", "Gender", "Unit1", "Unit2",
    "HospAdmTime", "ICULOS",
]


class XGBPredictorError(ValueError):
    pass


class FrozenXGBPredictor:

    def __init__(self):

        self.model = xgb.XGBClassifier()
        self.model.load_model(str(MODEL_FILE))

        self.imputer = joblib.load(IMPUTER_FILE)

        if self.imputer.get("method") != \
                "patient_ffill_then_train_median":
            raise XGBPredictorError(
                "Imputer method mismatch"
            )

        if list(self.imputer["feature_columns"]) != FEATURES:
            raise XGBPredictorError(
                "Feature order mismatch"
            )

        self.medians = pd.Series(
            self.imputer["medians"],
            index=FEATURES,
            dtype=float,
        )

        if not np.isfinite(self.medians.to_numpy()).all():
            raise XGBPredictorError(
                "Invalid imputer medians"
            )

        booster = self.model.get_booster()

        if booster.num_features() != len(FEATURES):
            raise XGBPredictorError(
                "Model feature count mismatch"
            )

        if booster.feature_names is not None:
            if list(booster.feature_names) != FEATURES:
                raise XGBPredictorError(
                    "Model feature order mismatch"
                )

        self.threshold = THRESHOLD
        self.fingerprint = self._fingerprint()

    def _fingerprint(self):

        sha = hashlib.sha256()

        for path in [MODEL_FILE, IMPUTER_FILE]:
            sha.update(path.name.encode())

            with path.open("rb") as f:
                for chunk in iter(
                    lambda: f.read(1024 * 1024),
                    b"",
                ):
                    sha.update(chunk)

        return sha.hexdigest()[:16]

    def prepare_features(self, history):

        if history.empty:
            raise XGBPredictorError(
                "Patient history is empty"
            )

        missing = [
            c for c in FEATURES
            if c not in history.columns
        ]

        if missing:
            raise XGBPredictorError(
                f"Missing features: {missing}"
            )

        if "Patient_ID" in history and history["Patient_ID"].nunique(dropna=False) != 1:
            raise XGBPredictorError("History must contain exactly one patient")
        df = history.copy()

        df["ICULOS"] = pd.to_numeric(
            df["ICULOS"],
            errors="raise",
        )

        if (
            df["ICULOS"].isna().any()
            or not np.isfinite(df["ICULOS"]).all()
            or (df["ICULOS"] < 1).any()
            or (df["ICULOS"] % 1 != 0).any()
            or df["ICULOS"].duplicated().any()
        ):
            raise XGBPredictorError(
                "Invalid or duplicate ICULOS"
            )

        df = df.sort_values(
            "ICULOS",
            kind="mergesort",
        ).reset_index(drop=True)

        feats = df[FEATURES].copy()

        for col in FEATURES:
            feats[col] = pd.to_numeric(
                feats[col],
                errors="raise",
            )

        numeric = feats.to_numpy(dtype=float)

        if np.isinf(numeric).any():
            raise XGBPredictorError(
                "Infinite feature values"
            )

        # History นี้ต้องเป็นของผู้ป่วยรายเดียว
        # หากไม่มีค่ามาก่อน จะใช้ Median ของ Train
        feats = feats.ffill().fillna(self.medians)

        if not np.isfinite(
            feats.to_numpy(dtype=float)
        ).all():
            raise XGBPredictorError(
                "Missing values after preprocessing"
            )

        return feats

    def predict_patient(
        self,
        history,
        patient_id="UNKNOWN",
        hospital="LOCAL",
        return_features=False,
    ):

        feats = self.prepare_features(history)

        scores = self.model.predict_proba(
            feats
        )[:, 1].astype(np.float64)

        if not np.isfinite(scores).all():
            raise XGBPredictorError(
                "Invalid model scores"
            )

        result = pd.DataFrame({
            "ICULOS": feats["ICULOS"].astype(int),
            "score": scores,
            "alert": (
                scores >= self.threshold
            ).astype(int),
        })

        # ยังไม่ใช้ Platt Calibration
        # จึงไม่มีคอลัมน์ prob ใน Predictor นี้

        if return_features:
            return result, feats

        return result