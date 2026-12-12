from pathlib import Path
import tempfile
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

import db
from xgb_predictor import (
    FrozenXGBPredictor,
    THRESHOLD,
)


ROOT = Path(__file__).resolve().parent

MODEL_ARM = "XGB_FROZEN_V1_UNCALIBRATED"


class XGBEngineError(RuntimeError):
    pass


class FrozenXGBEngine:
    """Frozen raw XGBoost scores; one alert per patient/admission.

    Every hourly write, alert and audit entry commits in a single transaction.
    This engine deliberately requires a non-production database path.
    """
    def __init__(self, db_path=None):
        if db_path is None:
            raise XGBEngineError("Specify a separate database path explicitly")
        if Path(db_path).resolve() == Path(db.DEFAULT_DB).resolve():
            raise XGBEngineError("Production sepsislens.db is not allowed for XGB replay")
        self.pred = FrozenXGBPredictor()
        self.threshold = THRESHOLD
        self.fingerprint = self.pred.fingerprint
        self.con = db.connect(str(db_path))
        try:
            db.init_xgb_schema(self.con)
        except BaseException:
            self.con.close()
            raise

    def admit_patient(self, patient_id, hospital="A", ward="ICU-1", bed=None,
                      admission_id="simulation", *, preserve_patient_record=False):
        patient_id, admission_id = str(patient_id), str(admission_id)
        if not patient_id.strip() or not admission_id.strip():
            raise XGBEngineError("Patient and admission IDs cannot be empty")
        if hospital not in ("A", "B", "LOCAL"):
            raise XGBEngineError("Unknown hospital")
        with db.transaction(self.con):
            existing = self.con.execute(
                "SELECT * FROM xgb_admissions WHERE patient_id=? AND admission_id=?",
                (patient_id, admission_id)).fetchone()
            if existing:
                if (existing['hospital'], existing['ward'], existing['bed'],
                    existing['model_fingerprint']) != (hospital, ward, bed, self.fingerprint):
                    raise XGBEngineError("Admission metadata or model fingerprint changed")
                return
            registered = self.con.execute('SELECT * FROM patients WHERE patient_id=?',
                                          (patient_id,)).fetchone()
            if preserve_patient_record and registered is not None:
                if registered['hospital'] != hospital:
                    raise XGBEngineError('Existing patient hospital conflicts with simulator source')
                # Existing records/history remain untouched. New admission bed/
                # ward metadata belongs in xgb_admissions, not a legacy upsert.
            else:
                db.upsert_patient(self.con, patient_id, hospital, ward=ward, bed=bed,
                                  source="xgb_v1", actor="xgb_engine")
            self.con.execute("""INSERT INTO xgb_admissions
                VALUES (?,?,?,?,?,?,?)""", (patient_id, admission_id, hospital, ward,
                                           bed, db.now_iso(), self.fingerprint))
            db.audit(self.con, 'xgb_engine', 'xgb_admit', patient_id,
                     {'admission_id': admission_id, 'model_fingerprint': self.fingerprint})

    @staticmethod
    def validate_hour(value):
        # Never truncate fractional/negative/NaN/boolean hours into a valid key.
        if isinstance(value, (bool, np.bool_)):
            raise XGBEngineError("ICULOS must be a positive integer")
        try:
            if isinstance(value, str):
                import re
                if not re.fullmatch(r'[+]?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?', value):
                    raise ValueError('Malformed decimal hour')
            # Decimal(str(...)) preserves strings/Decimals exactly and avoids
            # float rounding before integrality validation. Already-rounded
            # binary floats cannot recover precision lost by the caller.
            number = Decimal(str(value))
        except (InvalidOperation, TypeError, ValueError, OverflowError) as exc:
            raise XGBEngineError("ICULOS must be a positive integer") from exc
        if (not number.is_finite() or number < 1 or number >= 2**53
                or number != number.to_integral_value()):
            raise XGBEngineError("ICULOS must be a finite positive integer below 2**53")
        return int(number)

    def history(self, patient_id, admission_id="simulation", upto=None):
        sql = "SELECT " + ','.join(db._q(c) for c in db.OBS_COLS) + " FROM observations WHERE patient_id=? AND admission_id=?"
        params = [str(patient_id), str(admission_id)]
        if upto is not None:
            sql += " AND hour_idx<=?"
            params.append(self.validate_hour(upto))
        return pd.read_sql_query(sql + " ORDER BY hour_idx", self.con,
                                 params=params).astype(np.float64)

    def process_hour(self, patient_id, observation, admission_id="simulation"):
        patient_id, admission_id = str(patient_id), str(admission_id)
        if not isinstance(observation, pd.DataFrame) or len(observation) != 1:
            raise XGBEngineError("process_hour requires a one-row DataFrame")
        if "ICULOS" not in observation:
            raise XGBEngineError("Missing ICULOS")
        hour = self.validate_hour(observation["ICULOS"].iloc[0])
        if 'Patient_ID' in observation and str(observation['Patient_ID'].iloc[0]) != patient_id:
            raise XGBEngineError("Observation patient ID mismatch")
        missing = set(db.OBS_COLS) - set(observation.columns)
        if missing:
            raise XGBEngineError(f"Missing observation features: {sorted(missing)}")
        with db.transaction(self.con):
            admission = self.con.execute(
                "SELECT * FROM xgb_admissions WHERE patient_id=? AND admission_id=?",
                (patient_id, admission_id)).fetchone()
            if admission is None:
                raise XGBEngineError("Patient admission does not exist")
            if admission['model_fingerprint'] != self.fingerprint:
                raise XGBEngineError("Admission model fingerprint mismatch")
            last = self.con.execute("""SELECT MAX(hour_idx) FROM observations
                WHERE patient_id=? AND admission_id=?""", (patient_id, admission_id)).fetchone()[0]
            if last is not None and hour <= last:
                raise XGBEngineError("Duplicate or out-of-order patient-hour")
            # Missing hours are permitted, but are never invented or forward-dated.
            values = observation[list(db.OBS_COLS)].apply(pd.to_numeric, errors='raise').iloc[0].to_numpy(dtype=float)
            if np.isinf(values).any():
                raise XGBEngineError("Infinite observation values")
            self.con.execute("INSERT INTO observations (patient_id,admission_id,hour_idx,recorded_at,source," +
                ','.join(db._q(c) for c in db.OBS_COLS) + ") VALUES (" +
                ','.join('?' for _ in range(5+len(values))) + ")",
                [patient_id, admission_id, hour, db.now_iso(), 'xgb_stream'] +
                [None if np.isnan(v) else float(v) for v in values])
            db.audit(self.con, 'xgb_engine', 'ingest', patient_id,
                     {'admission_id': admission_id, 'iculos': hour})
            history = self.history(patient_id, admission_id, upto=hour)
            predictions = self.pred.predict_patient(history, patient_id=patient_id)
            latest = predictions.iloc[-1]
            if int(latest['ICULOS']) != hour:
                raise XGBEngineError("Prediction hour mismatch")
            score = float(latest['score'])
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise XGBEngineError("Invalid XGBoost score")
            hit = score >= self.threshold
            # Raw score is NOT a clinically calibrated probability.
            self.con.execute("""INSERT INTO scores
                (patient_id,admission_id,iculos,computed_at,arm,score_raw,p_calibrated,
                 threshold,budget,alerting,model_fingerprint,calibration_status)
                VALUES (?,?,?,?,?,?,NULL,?,?,?,?, 'uncalibrated')""",
                (patient_id, admission_id, hour, db.now_iso(), MODEL_ARM, score,
                 self.threshold, 0.0, int(hit), self.fingerprint))
            db.audit(self.con, 'xgb_engine', 'score', patient_id,
                     {'admission_id': admission_id, 'iculos': hour, 'score_raw': score,
                      'calibration_status': 'uncalibrated', 'model_fingerprint': self.fingerprint})
            existing = self.con.execute("""SELECT id FROM alerts
                WHERE patient_id=? AND admission_id=? AND arm=?""",
                (patient_id, admission_id, MODEL_ARM)).fetchone()
            new_alert = bool(hit and existing is None)
            if new_alert:
                # Explanation is optional: scoring never invents attribution.
                alert_id = db.raise_alert(self.con, patient_id, hour,
                    "XGBoost raw score threshold exceeded", score, [], actor='xgb_engine')
                self.con.execute("""UPDATE alerts SET admission_id=?, arm=?,
                    calibration_status='uncalibrated' WHERE id=?""",
                    (admission_id, MODEL_ARM, alert_id))
                db.audit(self.con, 'xgb_engine', 'xgb_alert_metadata', patient_id,
                         {'admission_id': admission_id, 'alert_id': alert_id,
                          'calibration_status': 'uncalibrated'})
        return dict(patient_id=patient_id, admission_id=admission_id, iculos=hour,
                    score=score, threshold=self.threshold, threshold_hit=bool(hit),
                    new_alert=new_alert, calibration_status='uncalibrated',
                    model_fingerprint=self.fingerprint)

    def acknowledge(self, alert_id, by, note=None):
        with db.transaction(self.con):
            row = self.con.execute('SELECT arm FROM alerts WHERE id=?', (alert_id,)).fetchone()
            if row is None or row['arm'] != MODEL_ARM:
                raise XGBEngineError("Not an XGBoost alert")
            db.acknowledge(self.con, alert_id, by, note)

    def close(self):
        self.con.close()


def run_demo():


    path = ROOT / "training_setA"

    files = sorted(path.glob("*.psv"))

    if not files:
        raise FileNotFoundError(
            f"No PSV files found in {path}"
        )

    # ใช้ข้อมูลตัวอย่างชุดเล็กเพื่อตรวจระบบเท่านั้น
    file = files[0]

    raw = pd.read_csv(file, sep="|", dtype=np.float64)

    patient_id = file.stem

    with tempfile.TemporaryDirectory(
        prefix="sepsislens_xgb_"
    ) as temp_dir:

        test_db = Path(temp_dir) / "test.db"

        engine = FrozenXGBEngine(test_db)

        try:

            engine.admit_patient(
                patient_id,
                hospital="A",
                bed="01",
            )

            print("=" * 60)
            print("SEPSISLENS XGBOOST END-TO-END DEMO")
            print("=" * 60)

            for i in range(len(raw)):

                observation = raw.iloc[
                    i:i + 1
                ].copy()

                result = engine.process_hour(
                    patient_id,
                    observation,
                )

                print(
                    f"Hour {result['iculos']:3d} | "
                    f"Score {result['score']:.6f} | "
                    f"New Alert: {result['new_alert']}"
                )

            n_scores = engine.con.execute(
                """
                SELECT COUNT(*) AS n
                FROM scores
                WHERE patient_id = ?
                """,
                (patient_id,),
            ).fetchone()["n"]

            n_alerts = engine.con.execute(
                """
                SELECT COUNT(*) AS n
                FROM alerts
                WHERE patient_id = ?
                """,
                (patient_id,),
            ).fetchone()["n"]

            audit_result = db.verify_audit(
                engine.con
            )

            print("\n" + "=" * 60)
            print("XGBOOST DATABASE RESULTS")
            print("=" * 60)

            print("Patient:", patient_id)
            print("Hours processed:", len(raw))
            print("Scores stored:", n_scores)
            print("Alerts stored:", n_alerts)
            print("Audit chain OK:", audit_result["ok"])

            assert n_scores == len(raw)
            assert n_alerts <= 1
            assert audit_result["ok"]

            print("\n[PASS] Basic XGBoost DB replay")

        finally:
            engine.close()


if __name__ == "__main__":
    run_demo()