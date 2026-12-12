"""
สัญญาข้อมูล (data contract) — นิยามว่าไฟล์แต่ละชุด "ต้องหน้าตาแบบไหน"

ทำไมต้องมีไฟล์นี้:
    ที่ผ่านมาเราตรวจข้อมูลด้วยสคริปต์ที่รันด้วยมือทีละครั้ง
    ถ้าใครแก้ cleaning.py แล้วลืมรัน audit จะไม่มีอะไรเตือนเลย
    ไฟล์นี้ทำให้ "ข้อกำหนดของข้อมูล" กลายเป็นโค้ดที่บังคับใช้ได้
    เรียก validate_*() ที่ต้นทางของทุกสคริปต์ที่อ่านข้อมูล

หลักการ:
    - fail fast — ถ้าข้อมูลผิดสัญญา ให้ล้มทันที ไม่ปล่อยให้ไหลไปถึงโมเดล
    - ข้อความ error ต้องบอกว่าผิดตรงไหนและควรทำอะไรต่อ
    - ทุกข้อกำหนดต้องมีเหตุผลกำกับ ไม่ใช่ตัวเลขลอย ๆ
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cleaning import CLINICAL, STATIC, VITALS, LABS
from reference_ranges import MIMIC_EXTRACT_RANGES, bounds_for

# ---------------------------------------------------------------- ค่าคงที่ของชุดข้อมูล
# ตัวเลขเหล่านี้ยืนยันแล้วกับไฟล์ .psv ต้นฉบับทั้ง 40,336 ไฟล์ (ดู 09_verify_source.py)
EXPECTED = {
    "n_rows": 1_552_210,
    "n_patients": 40_336,
    "n_patients_A": 20_336,
    "n_patients_B": 20_000,
    "n_positive_rows": 27_916,
    "n_septic_patients": 2_932,
    "raw_columns": 43,       # 40 ตัวแปร + SepsisLabel + patient_id + hospital
    "clean_columns": 111,    # 43 + 34 _measured + 34 _hours_since
}

KEY_COLS = ["patient_id", "hospital", "ICULOS"]
TARGET = "SepsisLabel"


class SchemaError(AssertionError):
    """ข้อมูลผิดสัญญา — ต้องแก้ก่อนใช้งานต่อ"""


def _fail(msg: str, fix: str = "") -> None:
    raise SchemaError(msg + (f"\n  วิธีแก้: {fix}" if fix else ""))


# ---------------------------------------------------------------- ตรวจร่วม
def _check_common(df: pd.DataFrame, name: str, strict_counts: bool) -> list:
    notes = []

    for c in KEY_COLS + [TARGET]:
        if c not in df.columns:
            _fail(f"[{name}] ขาดคอลัมน์บังคับ '{c}'",
                  "ตรวจว่าโหลดไฟล์ถูกตัวหรือไม่")

    if df.columns.duplicated().any():
        dup = df.columns[df.columns.duplicated()].tolist()
        _fail(f"[{name}] มีชื่อคอลัมน์ซ้ำ: {dup}")

    if strict_counts:
        if len(df) != EXPECTED["n_rows"]:
            _fail(f"[{name}] จำนวนแถว {len(df):,} != {EXPECTED['n_rows']:,}",
                  "ข้อมูลหายหรือถูกกรองโดยไม่ตั้งใจ")
        n_pat = df["patient_id"].nunique()
        if n_pat != EXPECTED["n_patients"]:
            _fail(f"[{name}] จำนวนคนไข้ {n_pat:,} != {EXPECTED['n_patients']:,}")

    # (คนไข้, ชั่วโมง) ต้องไม่ซ้ำ — ถ้าซ้ำ การเรียงลำดับจะไม่แน่นอน
    if df.duplicated(["patient_id", "ICULOS"]).any():
        n = int(df.duplicated(["patient_id", "ICULOS"]).sum())
        _fail(f"[{name}] มีคู่ (patient_id, ICULOS) ซ้ำ {n:,} แถว")

    # label ต้องเป็น 0/1 เท่านั้น
    vals = set(pd.unique(df[TARGET]))
    if not vals <= {0, 1}:
        _fail(f"[{name}] SepsisLabel มีค่านอกเหนือ 0/1: {sorted(vals)[:5]}")

    # ICULOS ต้องเป็นจำนวนเต็มบวก
    ic = df["ICULOS"].to_numpy(np.float64)
    if np.isnan(ic).any():
        _fail(f"[{name}] ICULOS มีค่า NaN")
    if (ic < 1).any():
        _fail(f"[{name}] ICULOS มีค่าน้อยกว่า 1")
    if not np.all(ic == np.floor(ic)):
        _fail(f"[{name}] ICULOS ไม่ใช่จำนวนเต็ม")

    # hospital ต้องมีแค่ A กับ B
    hosp = set(pd.unique(df["hospital"].astype(str)))
    if not hosp <= {"A", "B"}:
        _fail(f"[{name}] hospital มีค่าแปลกปลอม: {hosp}")

    # ห้ามมี inf ในคอลัมน์ตัวเลข
    num = df.select_dtypes(include=[np.number])
    inf_cols = [c for c in num.columns
                if np.isinf(num[c].to_numpy(np.float64)).any()]
    if inf_cols:
        _fail(f"[{name}] พบค่า inf ในคอลัมน์: {inf_cols[:5]}")

    notes.append(f"แถว {len(df):,} | คนไข้ {df['patient_id'].nunique():,} | "
                 f"คอลัมน์ {df.shape[1]}")
    return notes


def _check_sorted_and_monotonic(df: pd.DataFrame, name: str) -> list:
    """ตรวจว่าเรียงตาม (คนไข้, เวลา) และ label ไม่ย้อนกลับ"""
    notes = []
    pid = df["patient_id"].to_numpy()
    ic = df["ICULOS"].to_numpy(np.float64)
    same = pid[1:] == pid[:-1]

    if not np.all(ic[1:][same] > ic[:-1][same]):
        _fail(f"[{name}] ภายในคนไข้เดียวกัน ICULOS ไม่ได้เรียงจากน้อยไปมาก",
              "เรียก df.sort_values(['patient_id','ICULOS'], kind='mergesort') ก่อน")

    lab = df[TARGET].to_numpy()
    back = int(np.sum((lab[:-1] == 1) & (lab[1:] == 0) & same))
    if back:
        _fail(f"[{name}] SepsisLabel เปลี่ยนจาก 1 กลับเป็น 0 จำนวน {back:,} ครั้ง",
              "label ต้องเป็น monotonic ตามนิยามของชุดข้อมูล")

    notes.append("เรียงลำดับถูกต้อง และ label เป็น monotonic")
    return notes


# ---------------------------------------------------------------- ตรวจไฟล์ดิบ
def validate_raw(df: pd.DataFrame, strict_counts: bool = True) -> list:
    """ตรวจ sepsis_all.parquet — ข้อมูลดิบที่รวมจาก .psv แล้ว"""
    notes = _check_common(df, "sepsis_all", strict_counts)

    if df.shape[1] != EXPECTED["raw_columns"]:
        _fail(f"[sepsis_all] คอลัมน์ {df.shape[1]} != {EXPECTED['raw_columns']}")

    missing = [c for c in CLINICAL + STATIC if c not in df.columns]
    if missing:
        _fail(f"[sepsis_all] ขาดตัวแปร: {missing}")

    if strict_counts:
        n_pos = int(df[TARGET].sum())
        if n_pos != EXPECTED["n_positive_rows"]:
            _fail(f"[sepsis_all] แถว label=1 {n_pos:,} != "
                  f"{EXPECTED['n_positive_rows']:,}")

    notes += _check_sorted_and_monotonic(
        df.sort_values(["patient_id", "ICULOS"], kind="mergesort"), "sepsis_all")
    return notes


# ---------------------------------------------------------------- ตรวจไฟล์สะอาด
def validate_clean(df: pd.DataFrame, strict_counts: bool = True,
                   check_ranges: bool = True) -> list:
    """ตรวจ sepsis_clean.parquet — หลังทำความสะอาดแล้ว"""
    notes = _check_common(df, "sepsis_clean", strict_counts)

    if df.shape[1] != EXPECTED["clean_columns"]:
        _fail(f"[sepsis_clean] คอลัมน์ {df.shape[1]} != "
              f"{EXPECTED['clean_columns']}")

    # ฟีเจอร์กลุ่ม M2 ต้องครบ ไม่ขาดไม่เกิน
    for suffix in ("_measured", "_hours_since"):
        got = sorted(c[:-len(suffix)] for c in df.columns if c.endswith(suffix))
        if got != sorted(CLINICAL):
            _fail(f"[sepsis_clean] คอลัมน์ {suffix} ไม่ครบ 34 ตัว "
                  f"(ขาด {sorted(set(CLINICAL) - set(got))})")

    # flag ต้องเป็น 0/1 และ hours_since ต้องไม่ติดลบ
    for c in CLINICAL:
        m = df[f"{c}_measured"].to_numpy()
        if not set(np.unique(m)) <= {0, 1}:
            _fail(f"[sepsis_clean] {c}_measured มีค่านอก 0/1")
        hs = df[f"{c}_hours_since"].to_numpy(np.float64)
        if np.nanmin(hs) < 0 if np.isfinite(np.nanmin(hs)) else False:
            _fail(f"[sepsis_clean] {c}_hours_since มีค่าติดลบ")
        # ชั่วโมงที่วัดจริงต้องมี hours_since = 0
        bad = int(np.sum((m == 1) & (hs != 0)))
        if bad:
            _fail(f"[sepsis_clean] {c}: measured=1 แต่ hours_since != 0 "
                  f"({bad:,} แถว)")

    if check_ranges:
        for col in MIMIC_EXTRACT_RANGES:
            if col not in df.columns:
                continue
            _ol, vl, vh, _oh = bounds_for(col)
            v = df[col].to_numpy(np.float64)
            p = ~np.isnan(v)
            n_out = int(np.sum((v[p] < vl) | (v[p] > vh)))
            if n_out:
                _fail(f"[sepsis_clean] {col} มี {n_out:,} ค่าอยู่นอกช่วง VALID "
                      f"[{vl}, {vh}]",
                      "รัน 06_clean_data.py ใหม่")

    notes += _check_sorted_and_monotonic(
        df.sort_values(["patient_id", "ICULOS"], kind="mergesort"),
        "sepsis_clean")
    notes.append("ฟีเจอร์ M2 ครบ 34+34 และค่าอยู่ในช่วง VALID ทั้งหมด")
    return notes


# ---------------------------------------------------------------- ตรวจไฟล์ฟีเจอร์
# เกณฑ์ของ WP3 — ตัวเลข 0.2 มาจาก แผนลงมือ-WP3.md ข้อ 3.4
MAX_ABS_CORR_WITH_CLOCK = 0.20


def validate_features(df: pd.DataFrame, arm: str, strict_counts: bool = True,
                      iculos=None) -> list:
    """ตรวจไฟล์ features_<arm>.parquet ว่าตรงสัญญาของแขนนั้น

    พารามิเตอร์
        arm    : "M0" | "M1" | "M2" | "M3a"
        iculos : ถ้าส่งมา จะตรวจ corr ของฟีเจอร์ทุกตัวกับนาฬิกาด้วย
                 (ไฟล์ M1/M2/M3a ไม่มี ICULOS อยู่ในตัวเอง ต้องส่งมาจาก M0)

    ทำไมไฟล์ M1/M2/M3a จงใจไม่มีคอลัมน์ ICULOS:
        กฎ "ICULOS >= 53" อย่างเดียวได้ utility 0.2827 = 78.5% ของทีมที่ชนะ
        ถ้าปล่อยให้นาฬิกาติดไปกับไฟล์ ใครก็ตามที่เผลอ df.drop(['patient_id']) แล้วเทรน
        จะได้คะแนนสูงโดยไม่รู้ว่ามาจากไหน และ ablation ทั้งชุดตีความไม่ได้
        การจัดแถวใช้ "ลำดับแถว" แทน — ทุกไฟล์เรียงเหมือน sepsis_clean.parquet เป๊ะ
    """
    import features as F

    notes = []
    name = f"features_{arm}"

    if arm not in ("M0", "M1", "M2", "M3a"):
        _fail(f"[{name}] ไม่รู้จักแขน '{arm}'")

    for c in F.FEATURE_KEYS:
        if c not in df.columns:
            _fail(f"[{name}] ขาดคอลัมน์คีย์ '{c}'",
                  "ต้องมีไว้ join กับ splits และ label")

    if df.columns.duplicated().any():
        dup = df.columns[df.columns.duplicated()].tolist()
        _fail(f"[{name}] ชื่อคอลัมน์ซ้ำ: {dup[:5]}")

    if strict_counts and len(df) != EXPECTED["n_rows"]:
        _fail(f"[{name}] จำนวนแถว {len(df):,} != {EXPECTED['n_rows']:,}",
              "ทุกไฟล์ฟีเจอร์ต้องมีแถวเท่ากันและเรียงเหมือน sepsis_clean.parquet")

    # --- นาฬิกาต้องไม่หลุดเข้าแขนสรีรวิทยา ---------------------------------
    feat_cols = [c for c in df.columns if c not in F.FEATURE_KEYS]
    if arm == "M0":
        if sorted(feat_cols) != sorted(F.M0_COLUMNS):
            _fail(f"[{name}] คอลัมน์ไม่ตรงกับที่ประกาศไว้ "
                  f"(ขาด {sorted(set(F.M0_COLUMNS) - set(feat_cols))} | "
                  f"เกิน {sorted(set(feat_cols) - set(F.M0_COLUMNS))})")
    else:
        for c in ("ICULOS", "HospAdmTime", "HospAdmTime_missing"):
            if c in df.columns:
                _fail(f"[{name}] พบ '{c}' ในแขน {arm} — ห้ามเด็ดขาด",
                      "นาฬิกาอยู่ได้เฉพาะแขน M0 (กฎ ICULOS>=53 ได้ 0.2827 แล้ว)")

    banned = sorted(set(df.columns) & F.BANNED_COLUMNS)
    if banned:
        _fail(f"[{name}] พบคอลัมน์ต้องห้าม {banned}",
              "lab_sampling_rate = count/ICULOS เป็นฟังก์ชันของนาฬิกาตรง ๆ")

    # --- รายชื่อฟีเจอร์ต้องตรงกับที่โมดูลประกาศไว้ ---------------------------
    expect = F.feature_names(arm)
    if feat_cols != expect:
        miss = sorted(set(expect) - set(feat_cols))
        extra = sorted(set(feat_cols) - set(expect))
        _fail(f"[{name}] รายชื่อฟีเจอร์ไม่ตรงกับ features.feature_names('{arm}') "
              f"(ขาด {len(miss)} {miss[:3]} | เกิน {len(extra)} {extra[:3]})")

    # --- ค่าที่เป็นไปไม่ได้ ------------------------------------------------
    bad_inf, all_nan = [], []
    for c in feat_cols:
        v = df[c].to_numpy()
        if not np.issubdtype(v.dtype, np.number):
            _fail(f"[{name}] คอลัมน์ '{c}' ไม่ใช่ตัวเลข (dtype={v.dtype})")
        v = v.astype(np.float64, copy=False)
        if np.isinf(v).any():
            bad_inf.append((c, int(np.isinf(v).sum())))
        if np.isnan(v).all():
            all_nan.append(c)
    if bad_inf:
        _fail(f"[{name}] พบค่า inf: {bad_inf[:5]}", "ตัวหารขาด guard")
    if all_nan:
        _fail(f"[{name}] มีคอลัมน์ที่เป็น NaN ทั้งคอลัมน์: {all_nan[:5]}",
              "ฟีเจอร์ที่ไม่มีค่าเลยไม่มีประโยชน์ ต้องตัดออกหรือแก้สูตร")

    # --- ฟีเจอร์กลุ่ม M2 ห้ามเป็นนาฬิกาปลอมตัว ------------------------------
    if iculos is not None:
        ic = np.asarray(iculos, np.float64)
        if len(ic) != len(df):
            _fail(f"[{name}] ความยาว ICULOS ที่ส่งมา ({len(ic):,}) "
                  f"ไม่เท่าจำนวนแถว ({len(df):,})")
        over = []
        check = (F.feature_names("M2")[len(F.feature_names("M1")):]
                 if arm == "M2" else feat_cols)
        for c in check:
            v = df[c].to_numpy(np.float64)
            m = ~np.isnan(v)
            if m.sum() < 100 or np.std(v[m]) == 0:
                continue
            r = float(np.corrcoef(v[m], ic[m])[0, 1])
            if abs(r) >= MAX_ABS_CORR_WITH_CLOCK:
                over.append((c, round(r, 3)))
        if over and arm == "M2":
            _fail(f"[{name}] ฟีเจอร์กลุ่ม M2 ยังมี |corr กับ ICULOS| >= "
                  f"{MAX_ABS_CORR_WITH_CLOCK}: {over[:5]}",
                  "ต้อง residualise เพิ่ม หรือตัดทิ้งพร้อมบันทึกเหตุผล")
        notes.append(f"corr กับ ICULOS: ตรวจ {len(check)} ฟีเจอร์ "
                     f"เกินเกณฑ์ {len(over)} ตัว")

    notes.append(f"แถว {len(df):,} | ฟีเจอร์ {len(feat_cols)} | คีย์ "
                 f"{len(F.FEATURE_KEYS)} | ผ่านข้อกำหนดของแขน {arm}")
    return notes


# ---------------------------------------------------------------- ตรวจ splits
def validate_splits(splitdir: str, patient_ids=None) -> list:
    """ตรวจว่า splits ไม่ทับกัน ครบถ้วน และชุด external สะอาดจริง"""
    import os
    notes = []

    def load(n):
        p = os.path.join(splitdir, f"{n}.csv")
        if not os.path.exists(p):
            _fail(f"[splits] ไม่พบไฟล์ {n}.csv")
        return set(pd.read_csv(p)["patient_id"])

    tr, va, te = load("train_ids"), load("val_ids"), load("test_ids")

    for a, b, na, nb in [(tr, va, "train", "val"), (tr, te, "train", "test"),
                         (va, te, "val", "test")]:
        if a & b:
            _fail(f"[splits] {na} กับ {nb} ทับกัน {len(a & b):,} คน",
                  "การแบ่งข้อมูลผิด ต้องรัน 05_split_data.py ใหม่")

    total = len(tr) + len(va) + len(te)
    if total != EXPECTED["n_patients"]:
        _fail(f"[splits] รวมได้ {total:,} != {EXPECTED['n_patients']:,} คน")

    # ชุดข้ามโรงพยาบาลต้องไม่แตะ val/test เด็ดขาด
    for h in ("A", "B"):
        ext = load(f"hospital{h}_external_ids")
        if ext & va:
            _fail(f"[splits] hospital{h}_external ทับ val {len(ext & va):,} คน",
                  "ชุดนี้ห้ามทับ val เพราะจะรั่วจากการจูน threshold")
        if ext & te:
            _fail(f"[splits] hospital{h}_external ทับ test {len(ext & te):,} คน")
        notes.append(f"hospital{h}_external {len(ext):,} คน — ไม่ทับ val/test")

    if patient_ids is not None:
        allp = tr | va | te
        if allp != set(patient_ids):
            _fail(f"[splits] รายชื่อคนไข้ไม่ตรงกับไฟล์ข้อมูล "
                  f"(ต่างกัน {len(allp ^ set(patient_ids)):,} คน)")

    notes.append(f"train {len(tr):,} | val {len(va):,} | test {len(te):,} "
                 f"— ไม่ทับกันและครบถ้วน")
    return notes


# ---------------------------------------------------------------- ใช้จาก CLI
def _main() -> int:
    import os
    root = os.path.dirname(os.path.abspath(__file__))
    ok = True

    checks = [
        ("sepsis_all.parquet", validate_raw),
        ("sepsis_clean.parquet", validate_clean),
    ]
    for fname, fn in checks:
        path = os.path.join(root, fname)
        if not os.path.exists(path):
            print(f"[ข้าม] ไม่พบ {fname}")
            continue
        try:
            for n in fn(pd.read_parquet(path)):
                print(f"[ผ่าน] {fname}: {n}")
        except SchemaError as e:
            ok = False
            print(f"[ไม่ผ่าน] {fname}\n  {e}")

    try:
        for n in validate_splits(os.path.join(root, "splits")):
            print(f"[ผ่าน] splits: {n}")
    except SchemaError as e:
        ok = False
        print(f"[ไม่ผ่าน] splits\n  {e}")

    print("\n" + ("ข้อมูลตรงตามสัญญาทุกข้อ" if ok else "ข้อมูลผิดสัญญา — ต้องแก้ก่อนใช้งานต่อ"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_main())
