"""SepsisLens — ชั้นข้อมูล (WP11 ขั้น B1)

ฐานข้อมูล SQLite สำหรับโปรแกรมเดสก์ท็อป: เก็บคนไข้ · ค่าที่วัดรายชั่วโมง ·
คะแนนที่คำนวณ · การเตือน · และ **บันทึกที่ลบไม่ได้ (audit log)**

=============================================================================
🚨 ข้อกำหนดที่สำคัญที่สุด — ความตรงบิตของตัวเลข (เกณฑ์ G1)
=============================================================================
คะแนนที่คำนวณผ่านเส้นทาง DB **ต้องเท่ากับ** `predictor.predict_patient()`
ที่รับ DataFrame จาก `predictor.read_psv()` ตรง ๆ **ต่าง 0.000e+00**

วิธีที่ทำให้มั่นใจ (ตรวจแล้วใน `engine.verify_g1()`):

    read_psv()  ->  DataFrame **float64**  (pd.read_csv(dtype=np.float64))
                        |
                        v  เก็บลง SQLite คอลัมน์ชนิด REAL
    SQLite REAL = IEEE-754 binary64 = float64 เป๊ะ  ⇒ ไม่มีการปัดเศษ
                        |
                        v  อ่านกลับเป็น float64 + เรียงคอลัมน์เดิม
    predict_patient()  ->  ข้างในทำ `_to_loader_frame()` ซึ่ง astype(float32)
                           **การแคสต์ float32 อยู่ข้างใน predictor ไม่ใช่ที่นี่**

⚠️ **ห้ามแคสต์เป็น float32 ที่ชั้นนี้** — ถ้าทำ จะเป็นการปัดเศษสองรอบ
   (float64 -> float32 -> predictor แคสต์อีก) ซึ่งยังตรงอยู่ก็จริง
   แต่ทำให้ที่มาของตัวเลขอธิบายยากขึ้นโดยไม่จำเป็น ปล่อยให้ predictor
   เป็นเจ้าของการแคสต์เพียงที่เดียว (§19.1)

⚠️ **NaN ต้องเก็บเป็น NULL** — ค่าที่หายคือข้อมูล (§4.3) LightGBM รับ NaN ตรง ๆ
   ห้ามเติม 0 เด็ดขาด

=============================================================================
audit_log — ทำไมต้องมี และทำไมต้องลบไม่ได้
=============================================================================
ระบบที่ตัดสินใจเกี่ยวกับคนไข้ต้องตอบได้ว่า **ใครเห็นอะไร เมื่อไร ทำอะไร**
เราจึงใช้แนวเดียวกับ `results/test_read_ledger.jsonl` ของโครงงานเอง:
**ต่อท้ายอย่างเดียว + hash chain** และบังคับด้วย trigger ของ SQLite
(ลอง UPDATE หรือ DELETE แล้วจะ ABORT ทันที — มีเทสต์ยืนยัน)

⚠️ **ขอบเขตที่ต้องประกาศตรง ๆ:** hash chain กัน *การแก้ย้อนหลังแบบเงียบ ๆ*
   ผ่าน SQL ธรรมดาเท่านั้น คนที่มีสิทธิ์เขียนไฟล์ `.db` ยังลบทั้งไฟล์ได้
   ⇒ นี่คือ **detector ไม่ใช่รั้ว** — ตรงกับที่ §16.6 บันทึกไว้เรื่อง `test_guard`
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
import json
import os
import sqlite3
import uuid
import sys
from datetime import datetime, timezone

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):   # pragma: no cover
        pass

import numpy as np
import pandas as pd

import schema as S

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.path.join(ROOT, "sepsislens.db")

SCHEMA_VERSION = 1

# ---------------------------------------------------------------- คอลัมน์ข้อมูล
# ลำดับนี้ **ต้องตรงกับ `predictor.read_psv()` เป๊ะ** มิฉะนั้น G1 พัง
# ตรวจด้วย `assert_columns_match_reader()` และมีเทสต์ตรึงไว้
OBS_COLS: tuple[str, ...] = tuple(S.CLINICAL) + tuple(S.STATIC) + ("ICULOS",)
LABEL_COL = "SepsisLabel"
READER_COLS: tuple[str, ...] = OBS_COLS + (LABEL_COL,)

_IDENT_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")


def _q(name: str) -> str:
    """กันชื่อคอลัมน์แปลกปลอมก่อนเอาไปต่อสตริง SQL (ชื่อมาจากค่าคงที่ของเราเอง
    แต่การตรวจซ้ำถูกกว่าการเชื่อ)"""
    if not name or set(name) - _IDENT_OK or name[0].isdigit():
        raise ValueError(f"ชื่อคอลัมน์ไม่ปลอดภัยสำหรับ SQL: {name!r}")
    return f'"{name}"'


class DbError(RuntimeError):
    pass


# ============================================================ สคีมา

_OBS_DDL = ",\n    ".join(f"{_q(c)} REAL" for c in OBS_COLS)

SCHEMA_SQL = f"""
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);

CREATE TABLE IF NOT EXISTS patients (
    patient_id    TEXT PRIMARY KEY,
    hospital      TEXT NOT NULL CHECK (hospital IN ('A','B','LOCAL')),
    ward          TEXT NOT NULL DEFAULT 'ICU-1',
    bed           TEXT,
    admitted_at   TEXT NOT NULL,
    discharged_at TEXT,
    source        TEXT NOT NULL
);

-- ⚠️ คีย์ชั่วโมงชื่อ `hour_idx` ไม่ใช่ `iculos`
--    เพราะ **SQLite ไม่สนตัวพิมพ์เล็ก-ใหญ่ของชื่อคอลัมน์** ⇒ `iculos` จะชนกับ
--    คอลัมน์ข้อมูล `ICULOS` (ซึ่งต้องคงชื่อเดิมไว้ให้ตรงกับ predictor.read_psv())
--    บั๊กนี้เกิดจริงตอนรันครั้งแรก: "duplicate column name: ICULOS"
CREATE TABLE IF NOT EXISTS observations (
    patient_id  TEXT NOT NULL,
    hour_idx    INTEGER NOT NULL,
    recorded_at TEXT NOT NULL,
    source      TEXT NOT NULL,
    {_OBS_DDL},
    {_q(LABEL_COL)} REAL,
    PRIMARY KEY (patient_id, hour_idx),
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
);

-- ต่อท้ายอย่างเดียว: คะแนนทุกครั้งที่คำนวณ เก็บไว้หมด ไม่เขียนทับ
CREATE TABLE IF NOT EXISTS scores (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id   TEXT NOT NULL,
    iculos       INTEGER NOT NULL,
    computed_at  TEXT NOT NULL,
    arm          TEXT NOT NULL,
    score_raw    REAL NOT NULL,
    p_calibrated REAL NOT NULL,
    threshold    REAL NOT NULL,
    budget       REAL NOT NULL,
    alerting     INTEGER NOT NULL CHECK (alerting IN (0,1)),
    model_fingerprint TEXT NOT NULL,
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS ix_scores_pt ON scores (patient_id, iculos);

CREATE TABLE IF NOT EXISTS alerts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id    TEXT NOT NULL,
    raised_at     TEXT NOT NULL,
    raised_iculos INTEGER NOT NULL,
    level         TEXT NOT NULL,
    prob          REAL NOT NULL,
    reasons_json  TEXT NOT NULL,
    state         TEXT NOT NULL DEFAULT 'active'
                  CHECK (state IN ('active','acknowledged','resolved')),
    ack_by        TEXT,
    ack_at        TEXT,
    ack_note      TEXT,
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS ix_alerts_pt ON alerts (patient_id, state);

-- 🔒 บันทึกที่ลบไม่ได้ + hash chain
CREATE TABLE IF NOT EXISTS audit_log (
    seq       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        TEXT NOT NULL,
    actor     TEXT NOT NULL,
    action    TEXT NOT NULL,
    target    TEXT,
    detail_json TEXT NOT NULL DEFAULT '{{}}',
    prev_hash TEXT NOT NULL,
    this_hash TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS audit_no_update
BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log เป็น append-only: แก้ไม่ได้'); END;

CREATE TRIGGER IF NOT EXISTS audit_no_delete
BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log เป็น append-only: ลบไม่ได้'); END;

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


# ============================================================ เปิด/สร้าง

def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def connect(path: str = None) -> sqlite3.Connection:
    """เปิดฐานข้อมูล สร้างสคีมาถ้ายังไม่มี"""
    path = path or DEFAULT_DB
    con = sqlite3.connect(path, isolation_level=None)   # autocommit — เราคุม BEGIN เอง
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA_SQL)
    cur = con.execute("SELECT version FROM schema_version")
    row = cur.fetchone()
    if row is None:
        con.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
    elif row["version"] != SCHEMA_VERSION:
        raise DbError(
            f"สคีมาในไฟล์เป็นรุ่น {row['version']} แต่โค้ดเป็นรุ่น {SCHEMA_VERSION} "
            "— ต้องเขียน migration ก่อน ห้ามใช้ต่อ")
    return con


def assert_columns_match_reader() -> None:
    """ยามกันสคีมาเลื่อนจาก `predictor.read_psv()`

    ถ้าคอลัมน์หรือ **ลำดับ** ไม่ตรง คะแนนจะเพี้ยนแบบเงียบ ๆ
    ⇒ ต้องล้มดัง ๆ ตั้งแต่ตอน import ไม่ใช่ตอน demo หน้าอาจารย์
    """
    import predictor as P
    sample = os.path.join(ROOT, "challenge-2019", "training", "training_setA")
    if not os.path.isdir(sample):
        return                                  # ไม่มีข้อมูลดิบ = ข้ามการตรวจ
    f = next((x for x in sorted(os.listdir(sample)) if x.endswith(".psv")), None)
    if f is None:
        return
    got = tuple(P.read_psv(os.path.join(sample, f)).columns)
    if got != READER_COLS:
        raise DbError(
            "คอลัมน์ของ db.py ไม่ตรงกับ predictor.read_psv()\n"
            f"  reader: {got}\n  db    : {READER_COLS}")


# ============================================================ audit (hash chain)

GENESIS = "0" * 64


def _chain_hash(prev_hash: str, ts: str, actor: str, action: str,
                target: str, detail_json: str) -> str:
    payload = "\x1f".join([prev_hash, ts, actor, action, target or "", detail_json])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def audit(con: sqlite3.Connection, actor: str, action: str,
          target: str = None, detail: dict = None) -> int:
    """ต่อท้ายบันทึก 1 รายการ คืน `seq`

    `detail` ถูก serialise ด้วย `sort_keys=True` เพื่อให้ hash ทำซ้ำได้
    """
    ts = now_iso()
    dj = json.dumps(detail or {}, ensure_ascii=False, sort_keys=True,
                    separators=(",", ":"))
    row = con.execute("SELECT this_hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
    prev = row["this_hash"] if row else GENESIS
    h = _chain_hash(prev, ts, actor, action, target, dj)
    cur = con.execute(
        "INSERT INTO audit_log (ts,actor,action,target,detail_json,prev_hash,this_hash)"
        " VALUES (?,?,?,?,?,?,?)", (ts, actor, action, target, dj, prev, h))
    return int(cur.lastrowid)


def verify_audit(con: sqlite3.Connection) -> dict:
    """เดิน chain ทั้งเส้น คืน {'ok', 'n', 'problems'}"""
    problems: list[str] = []
    prev = GENESIS
    n = 0
    for r in con.execute("SELECT * FROM audit_log ORDER BY seq"):
        n += 1
        if r["prev_hash"] != prev:
            problems.append(f"seq {r['seq']}: prev_hash ไม่ต่อจากรายการก่อนหน้า")
        want = _chain_hash(r["prev_hash"], r["ts"], r["actor"], r["action"],
                           r["target"], r["detail_json"])
        if want != r["this_hash"]:
            problems.append(f"seq {r['seq']}: this_hash ไม่ตรงกับเนื้อหา (ถูกแก้?)")
        prev = r["this_hash"]
    return {"ok": not problems, "n": n, "problems": problems}


# ============================================================ คนไข้ + ค่าที่วัด

def upsert_patient(con: sqlite3.Connection, patient_id: str, hospital: str,
                   ward: str = "ICU-1", bed: str = None,
                   source: str = "psv", actor: str = "system") -> None:
    con.execute(
        "INSERT INTO patients (patient_id,hospital,ward,bed,admitted_at,source)"
        " VALUES (?,?,?,?,?,?)"
        " ON CONFLICT(patient_id) DO UPDATE SET ward=excluded.ward, bed=excluded.bed",
        (patient_id, hospital, ward, bed, now_iso(), source))
    audit(con, actor, "admit", patient_id,
          {"hospital": hospital, "ward": ward, "bed": bed, "source": source})


def insert_observations(con: sqlite3.Connection, patient_id: str,
                        df: pd.DataFrame, source: str = "psv",
                        actor: str = "system") -> int:
    """เขียนค่าที่วัดรายชั่วโมงจาก DataFrame รูปแบบ `predictor.read_psv()`

    🚨 **ห้ามแคสต์ dtype ที่นี่** — ส่งค่า float64 ลง SQLite REAL ตรง ๆ
       (ดูเหตุผลที่หัวไฟล์) NaN -> NULL อัตโนมัติผ่าน `None`
    """
    missing = [c for c in OBS_COLS if c not in df.columns]
    if missing:
        raise DbError(f"DataFrame ขาดคอลัมน์ที่จำเป็น: {missing[:8]}")
    has_label = LABEL_COL in df.columns

    cols = list(OBS_COLS) + ([LABEL_COL] if has_label else [])
    placeholders = ",".join("?" for _ in range(4 + len(cols)))
    sql = (f"INSERT OR REPLACE INTO observations"
           f" (patient_id,hour_idx,recorded_at,source,{','.join(_q(c) for c in cols)})"
           f" VALUES ({placeholders})")

    ts = now_iso()
    rows = []
    # .to_numpy(np.float64) รักษาค่าเดิมทุกบิต (df เป็น float64 อยู่แล้ว)
    block = df[cols].to_numpy(np.float64)
    iculos_all = df["ICULOS"].to_numpy(np.float64)
    for i in range(len(df)):
        vals = [None if np.isnan(v) else float(v) for v in block[i]]
        rows.append([patient_id, int(iculos_all[i]), ts, source] + vals)
    con.executemany(sql, rows)
    audit(con, actor, "ingest", patient_id,
          {"n_rows": len(rows), "source": source,
           "iculos_min": int(iculos_all.min()), "iculos_max": int(iculos_all.max())})
    return len(rows)


def _admission_scope(con, table, patient_id, admission_id):
    """Infer only an unambiguous single admission; never pick latest silently.

    Original Ensemble databases lack admission_id and are treated as legacy.
    Existing positional APIs work unchanged for single-admission databases.
    """
    columns = {r['name'] for r in con.execute(f'PRAGMA table_info({_q(table)})')}
    if 'admission_id' not in columns:
        if admission_id not in (None, 'legacy'):
            raise DbError('This legacy database has no such admission')
        return '', []
    if admission_id is None:
        found = [r[0] for r in con.execute(
            f'SELECT DISTINCT admission_id FROM {_q(table)} WHERE patient_id=?', (patient_id,))]
        if len(found) > 1:
            raise DbError('Multiple admissions: specify admission_id explicitly')
        admission_id = found[0] if found else 'legacy'
    return ' AND admission_id=?', [str(admission_id)]


def load_history(con: sqlite3.Connection, patient_id: str,
                 upto_iculos: int = None, *,
                 admission_id: str = None) -> pd.DataFrame:
    """อ่านประวัติคนไข้กลับมาเป็น DataFrame ที่ **เทียบเท่า `read_psv()` ทุกบิต**

    - ลำดับคอลัมน์ = `READER_COLS` (ตรงกับ reader เป๊ะ)
    - dtype = float64 (SQLite REAL) ⇒ ไม่มีการปัดเศษ
    - NULL -> NaN
    - เรียงตาม `iculos` เสมอ
    """
    admission_where, admission_args = _admission_scope(con, 'observations', patient_id, admission_id)
    cols = list(READER_COLS)
    sql = (f"SELECT {','.join(_q(c) for c in cols)} FROM observations"
           f" WHERE patient_id = ?")
    sql += admission_where
    args: list = [patient_id, *admission_args]
    if upto_iculos is not None:
        sql += " AND hour_idx <= ?"
        args.append(int(upto_iculos))
    sql += " ORDER BY hour_idx"
    df = pd.read_sql_query(sql, con, params=args)
    if df.empty:
        raise DbError(f"ไม่พบข้อมูลของคนไข้ {patient_id}")
    # pandas อาจอนุมาน int ถ้าคอลัมน์ไม่มี NaN เลย ⇒ บังคับ float64 ให้เหมือน reader
    for c in cols:
        if df[c].dtype != np.float64:
            df[c] = df[c].astype(np.float64)
    if df[LABEL_COL].isna().all():
        df = df.drop(columns=[LABEL_COL])        # ไฟล์ inference จริงไม่มี label
    return df


def active_patients(con: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT * FROM patients WHERE discharged_at IS NULL ORDER BY patient_id", con)


# ============================================================ คะแนน + การเตือน

def insert_scores(con: sqlite3.Connection, patient_id: str, arm: str,
                  iculos, score_raw, p_cal, alerting,
                  threshold: float, budget: float, fingerprint: str,
                  actor: str = "engine") -> int:
    ts = now_iso()
    rows = [(patient_id, int(i), ts, arm, float(s), float(p), float(threshold),
             float(budget), int(a), fingerprint)
            for i, s, p, a in zip(iculos, score_raw, p_cal, alerting)]
    con.executemany(
        "INSERT INTO scores (patient_id,iculos,computed_at,arm,score_raw,"
        "p_calibrated,threshold,budget,alerting,model_fingerprint)"
        " VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    audit(con, actor, "score", patient_id,
          {"arm": arm, "n_rows": len(rows), "threshold": round(float(threshold), 6),
           "budget": float(budget), "n_alert": int(sum(int(a) for a in alerting)),
           "model_fingerprint": fingerprint})
    return len(rows)


def latest_scores(con: sqlite3.Connection, patient_id: str,
                  upto: int = None, *, admission_id: str = None,
                  arm: str = None) -> pd.DataFrame:
    """Latest row per hour within one patient/admission/model arm.

    Old Ensemble callers need no new arguments when scope is unambiguous.
    Ambiguous omissions raise DbError rather than crossing admissions/arms.
    """
    extra, scope_args = _admission_scope(con, 'scores', patient_id, admission_id)
    where = 'patient_id=?' + extra
    args = [patient_id, *scope_args]
    if arm is None:
        arms = [r[0] for r in con.execute(
            'SELECT DISTINCT arm FROM scores WHERE ' + where, args)]
        if len(arms) > 1:
            raise DbError('Multiple model arms: specify arm explicitly')
        arm = arms[0] if arms else None
    if arm is not None:
        where += ' AND arm=?'
        args.append(str(arm))
    if upto is not None:
        where += ' AND iculos<=?'
        args.append(int(upto))
    sql = ('SELECT s.* FROM scores s JOIN ('
           'SELECT iculos, MAX(id) AS mid FROM scores WHERE ' + where +
           ' GROUP BY iculos) m ON s.id=m.mid ORDER BY s.iculos')
    return pd.read_sql_query(sql, con, params=args)


def raise_alert(con: sqlite3.Connection, patient_id: str, iculos: int,
                level: str, prob: float, reasons: list,
                actor: str = "engine") -> int:
    cur = con.execute(
        "INSERT INTO alerts (patient_id,raised_at,raised_iculos,level,prob,reasons_json)"
        " VALUES (?,?,?,?,?,?)",
        (patient_id, now_iso(), int(iculos), level, float(prob),
         json.dumps(reasons, ensure_ascii=False)))
    aid = int(cur.lastrowid)
    audit(con, actor, "alert_raise", patient_id,
          {"alert_id": aid, "iculos": int(iculos), "level": level,
           "prob": round(float(prob), 6)})
    return aid


def acknowledge(con: sqlite3.Connection, alert_id: int, by: str,
                note: str = None) -> None:
    row = con.execute("SELECT patient_id,state FROM alerts WHERE id = ?",
                      (alert_id,)).fetchone()
    if row is None:
        raise DbError(f"ไม่พบการเตือน id={alert_id}")
    if row["state"] != "active":
        raise DbError(f"การเตือน id={alert_id} อยู่ในสถานะ {row['state']} แล้ว")
    con.execute(
        "UPDATE alerts SET state='acknowledged', ack_by=?, ack_at=?, ack_note=?"
        " WHERE id = ?", (by, now_iso(), note, alert_id))
    audit(con, by, "alert_ack", row["patient_id"],
          {"alert_id": alert_id, "note": note})


def open_alerts(con: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT * FROM alerts WHERE state = 'active' ORDER BY raised_at DESC", con)


def alerts_of(con: sqlite3.Connection, patient_id: str) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT * FROM alerts WHERE patient_id = ? ORDER BY raised_at DESC",
        con, params=[patient_id])


# ============================================================ settings

def set_setting(con: sqlite3.Connection, key: str, value, actor: str = "user") -> None:
    con.execute("INSERT INTO settings (key,value) VALUES (?,?)"
                " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(value, ensure_ascii=False)))
    audit(con, actor, "setting", key, {"value": value})


def get_setting(con: sqlite3.Connection, key: str, default=None):
    row = con.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return default if row is None else json.loads(row["value"])


# XGBoost-specific, additive/backward-compatible extension. Ensemble callers
# keep their existing APIs and legacy admission; XGB explicitly opts in.


@contextmanager
def transaction(con):
    """Atomic write/audit unit; nested hourly units use SQLite savepoints."""
    nested = con.in_transaction
    savepoint = 'sepsislens_' + uuid.uuid4().hex
    con.execute(f'SAVEPOINT {savepoint}' if nested else 'BEGIN IMMEDIATE')
    try:
        yield
        con.execute(f'RELEASE SAVEPOINT {savepoint}' if nested else 'COMMIT')
    except BaseException:
        if nested:
            con.execute(f'ROLLBACK TO SAVEPOINT {savepoint}')
            con.execute(f'RELEASE SAVEPOINT {savepoint}')
        elif con.in_transaction:
            con.execute('ROLLBACK')
        raise


def init_xgb_schema(con):
    """Migrate only an explicitly selected XGB DB; never rewrite audit entries.

    Legacy calibrated values are retained with status 'legacy_unspecified'.
    New frozen XGB rows store NULL in p_calibrated and 'uncalibrated' status.
    """
    with transaction(con):
        con.execute("""CREATE TABLE IF NOT EXISTS xgb_admissions (
            patient_id TEXT NOT NULL, admission_id TEXT NOT NULL,
            hospital TEXT NOT NULL CHECK(hospital IN ('A','B','LOCAL')),
            ward TEXT NOT NULL, bed TEXT, admitted_at TEXT NOT NULL,
            model_fingerprint TEXT NOT NULL,
            PRIMARY KEY(patient_id, admission_id),
            FOREIGN KEY(patient_id) REFERENCES patients(patient_id))""")
        obs_columns = {r['name'] for r in con.execute('PRAGMA table_info(observations)')}
        if 'admission_id' not in obs_columns:
            con.execute(f"""CREATE TABLE observations_xgb_migration (
                patient_id TEXT NOT NULL, hour_idx INTEGER NOT NULL,
                recorded_at TEXT NOT NULL, source TEXT NOT NULL,
                {_OBS_DDL}, {_q(LABEL_COL)} REAL,
                admission_id TEXT NOT NULL DEFAULT 'legacy',
                PRIMARY KEY(patient_id, admission_id, hour_idx),
                FOREIGN KEY(patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE)""")
            cols = ','.join(_q(c) for c in ['patient_id','hour_idx','recorded_at','source',*READER_COLS])
            con.execute(f'INSERT INTO observations_xgb_migration ({cols}) SELECT {cols} FROM observations')
            con.execute('DROP TABLE observations')
            con.execute('ALTER TABLE observations_xgb_migration RENAME TO observations')
        score_columns = {r['name'] for r in con.execute('PRAGMA table_info(scores)')}
        if 'calibration_status' not in score_columns:
            con.execute("""CREATE TABLE scores_xgb_migration (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL, iculos INTEGER NOT NULL,
                computed_at TEXT NOT NULL, arm TEXT NOT NULL,
                score_raw REAL NOT NULL, p_calibrated REAL,
                threshold REAL NOT NULL, budget REAL NOT NULL,
                alerting INTEGER NOT NULL CHECK(alerting IN (0,1)),
                model_fingerprint TEXT NOT NULL,
                admission_id TEXT NOT NULL DEFAULT 'legacy',
                calibration_status TEXT NOT NULL DEFAULT 'legacy_unspecified',
                FOREIGN KEY(patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE)""")
            cols = ','.join(_q(r['name']) for r in con.execute('PRAGMA table_info(scores)'))
            con.execute(f'INSERT INTO scores_xgb_migration ({cols}) SELECT {cols} FROM scores')
            con.execute('DROP TABLE scores')
            con.execute('ALTER TABLE scores_xgb_migration RENAME TO scores')
        # The old XGB integration explicitly mirrored raw scores into p_calibrated.
        # Its known uncalibrated arm can be identified without inferring anything
        # about legacy Ensemble calibration or undocumented admission identities.
        changed = con.execute("""UPDATE scores SET p_calibrated=NULL,
            calibration_status='uncalibrated' WHERE arm='XGB_FROZEN_V1_UNCALIBRATED'
            AND calibration_status='legacy_unspecified'""").rowcount
        if changed:
            audit(con, 'xgb_schema', 'calibration_metadata_migration', detail={
                'rows': changed, 'arm': 'XGB_FROZEN_V1_UNCALIBRATED',
                'removed_legacy_raw_probability_mirror': True})
        con.execute('CREATE INDEX IF NOT EXISTS ix_scores_pt ON scores(patient_id, iculos)')
        alert_columns = {r['name'] for r in con.execute('PRAGMA table_info(alerts)')}
        for col, ddl in [('admission_id',"TEXT NOT NULL DEFAULT 'legacy'"),
                         ('arm',"TEXT NOT NULL DEFAULT 'legacy'"),
                         ('calibration_status',"TEXT NOT NULL DEFAULT 'legacy_unspecified'")]:
            if col not in alert_columns:
                con.execute(f'ALTER TABLE alerts ADD COLUMN {col} {ddl}')
        con.execute("""CREATE UNIQUE INDEX IF NOT EXISTS ux_xgb_score_hour
            ON scores(patient_id, admission_id, iculos)
            WHERE arm='XGB_FROZEN_V1_UNCALIBRATED'""")
        con.execute("""CREATE UNIQUE INDEX IF NOT EXISTS ux_xgb_admission_alert
            ON alerts(patient_id, admission_id)
            WHERE arm='XGB_FROZEN_V1_UNCALIBRATED'""")


# ============================================================ CLI

def _main(argv: list) -> int:
    cmd = argv[1] if len(argv) > 1 else "status"
    con = connect()
    if cmd == "status":
        for t in ("patients", "observations", "scores", "alerts", "audit_log"):
            n = con.execute(f"SELECT COUNT(*) c FROM {t}").fetchone()["c"]
            print(f"  {t:14s} {n:>8,}")
        v = verify_audit(con)
        print(f"\n  audit chain: {'ok' if v['ok'] else 'พบปัญหา'} "
              f"({v['n']} รายการ, ปัญหา {len(v['problems'])} ข้อ)")
        for p in v["problems"][:5]:
            print("   ", p)
    elif cmd == "verify":
        v = verify_audit(con)
        print(json.dumps(v, ensure_ascii=False, indent=2))
        return 0 if v["ok"] else 1
    elif cmd == "columns":
        assert_columns_match_reader()
        print(f"  คอลัมน์ตรงกับ predictor.read_psv() ครบ {len(READER_COLS)} ตัว")
    else:
        print("ใช้: python db.py [status|verify|columns]")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))

