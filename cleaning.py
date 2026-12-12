"""
โมดูลทำความสะอาดข้อมูล — ใช้ได้ทั้งตอนเทรนและตอนใช้งานจริง

เหตุผลที่แยกเป็นโมดูล:
    ตอน deploy ระบบต้องทำความสะอาดข้อมูลด้วยวิธีเดียวกันเป๊ะกับตอนเทรน
    ถ้าเขียนแยกกัน 2 ที่ จะเกิดปัญหา train/serve skew
    (โมเดลเจอข้อมูลคนละแบบกับที่เคยเรียน แล้วทำนายเพี้ยน)

การตัดสินใจที่บันทึกไว้:
    - ใช้ช่วงค่าอ้างอิงจาก "ตารางที่ตีพิมพ์" เท่านั้น ไม่กำหนดเอง
      (MIMIC-Extract / mimic3-benchmarks — ดูที่มาใน reference_ranges.py)
      เหตุผล: เกณฑ์ที่ผู้วิจัยตั้งขึ้นเองเป็นจุดอ่อนตอนถูกตรวจงาน
      ตอบไม่ได้ว่า "เอาตัวเลขนี้มาจากไหน"
    - ทำ 2 ระดับตามวิธีของ MIMIC-Extract:
        นอกช่วง OUTLIER -> ทิ้ง (NaN)  |  นอกช่วง VALID -> ตรึงที่ขอบ VALID
    - เติมค่าที่หายด้วย forward fill เท่านั้น (ห้าม backward fill = ใช้ข้อมูลอนาคต)
    - ถ้าไม่มีค่าก่อนหน้าเลย ปล่อยเป็น NaN (LightGBM/XGBoost รับ NaN ได้)

=============================================================================
เพิ่มเมื่อ 21 ส.ค. 2569 — เพดานอายุของค่าที่ลากต่อ (forward-fill horizon)
=============================================================================
ปัญหาที่ผู้ตรวจงานจับได้:
    forward fill เดิม "ไม่มีเพดาน" ค่าหนึ่งค่าถูกลากต่อได้ไม่จำกัด
    วัดจริงจากข้อมูลชุดนี้ (คอลัมน์ <ตัวแปร>_hours_since):
        PTT              ลากต่อสูงสุด 334 ชั่วโมง (13.9 วัน)
        Lactate                        331 ชั่วโมง
        BaseExcess                     331 ชั่วโมง
        Fibrinogen                     330 ชั่วโมง
        TroponinI                      312 ชั่วโมง
        Bilirubin_direct               291 ชั่วโมง
    ค่าแลคเตทเมื่อ 13 วันก่อน ไม่ได้บอกอะไรเกี่ยวกับสภาพคนไข้ "ตอนนี้" เลย
    การลากต่อแบบนี้เท่ากับสร้างข้อมูลปลอมขึ้นมาเอง

หลักฐานว่าเรื่องนี้สำคัญ (ไม่ใช่แค่ความรู้สึก):
    Singh et al. (อันดับ 5 ของการแข่ง) ทำ ablation แล้วพบว่าการเติมค่า "ทำให้แย่ลง"
        XGBoost-W                       utility 0.4074
        XGBoost-W + Mean Imputation     utility 0.3969   (ลดลง 0.0105)
    ทีมนี้จึงเลือก "ไม่เติมค่าเลย" แล้วใช้ตัวแปรบอกความหาย (indicator) แทน
    และ 4 ใน 5 ฟีเจอร์สำคัญที่สุดของทีมเป็นตัวแปรบอกความหาย
    ส่วน Du et al. (อันดับ 2) ใช้ค่าเฉลี่ยเติมก่อนค่าแรก แล้วค่อย forward fill

หลักการที่ใช้ (sample-and-hold ที่มีอายุจำกัดต่อตัวแปร):
    [1] Hug CW, Szolovits P. ICU acuity: real-time models versus daily models.
        AMIA Annu Symp Proc. 2009;2009:260-264.
        -> เสนอแนวคิด "valid duration" ต่อตัวแปร สำหรับข้อมูล ICU
           ค่าที่เก่ากว่าอายุที่กำหนดถือว่าใช้ไม่ได้ ไม่ใช่ลากต่อไปเรื่อย ๆ
    [2] Hyland SL, Faltys M, Huser M, et al. Early prediction of circulatory failure
        in the intensive care unit using machine learning.
        Nat Med. 2020;26(3):364-373. doi:10.1038/s41591-020-0789-4
        -> ไปป์ไลน์ HiRID ใช้ forward fill ที่จำกัดเวลาแยกตามชนิดตัวแปร
           สัญญาณชีพอายุสั้น ค่าแล็บอายุยาวกว่า
    [3] Yeche H, Kuznetsova R, Zimmermann M, et al. HiRID-ICU-Benchmark:
        A Comprehensive Machine Learning Benchmark on High-resolution ICU Data.
        NeurIPS 2021 Datasets and Benchmarks Track.
        -> โค้ดเปิดที่ทำตามแนวทาง [2]

    !! ความซื่อสัตย์ที่ต้องเขียนในรายงาน !!
    ไม่มีเปเปอร์ไหนตีพิมพ์ "ตารางอายุรายตัวแปร" สำหรับตัวแปร 34 ตัวของ PhysioNet 2019
    ตัวเลขในตาราง FFILL_HORIZON_HOURS ข้างล่างจึงเป็น *การจับคู่ของเราเอง* เป็น 4 ระดับ
    เกณฑ์ที่ใช้ (ตรวจย้อนได้ด้วย measurement_gap_table()):
        - ทุกตัวแปร: เพดาน >= p50 ของระยะห่างการวัดจริง  -> ผ่าน 34/34 ตัว
        - ตั้งเป้าให้ >= p90 ด้วย                        -> ผ่าน 27/34 ตัว
        - อีก 7 ตัว (FiO2, EtCO2, pH, PaCO2, SaO2, Lactate, Bilirubin_direct)
          เพดาน "เข้มกว่า" p90 โดยตั้งใจ เพราะเป็นค่าที่เปลี่ยนเร็วทางคลินิก
          เช่น แลคเตทเมื่อ 37 ชั่วโมงก่อน (p90 ของ Lactate) ไม่ได้บอกสภาพตอนนี้เลย
          Surviving Sepsis Campaign แนะนำให้วัดแลคเตทซ้ำภายใน 2-6 ชั่วโมง
        รายชื่อ 7 ตัวนี้ต้องเขียนไว้ในหัวข้อข้อจำกัด — เป็นการตัดสินใจ ไม่ใช่ข้อเท็จจริง
    ต่างจากการตั้งช่วงค่าผิดปกติ ตรงนั้นเรายืนยันว่าใช้ตารางที่ตีพิมพ์เท่านั้น
    แต่ตรงนี้ไม่มีตารางให้ใช้ จึงต้องประกาศให้ชัดว่าเป็นการตัดสินใจของเรา

    ด้วยเหตุนี้ ค่าเริ่มต้นจึงเป็น "ปิด" (ffill_horizon=None)
    ผลลัพธ์เดิม sepsis_clean.parquet จึงไม่เปลี่ยน
    และเราสร้างไฟล์ที่สองไว้ทำ sensitivity analysis: sepsis_clean_capped.parquet
"""

import numpy as np
import pandas as pd

from reference_ranges import (MIMIC_EXTRACT_RANGES, NO_PUBLISHED_RANGE,
                              bounds_for)

# ---------------------------------------------------------------- นิยามคอลัมน์

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]

LABS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets",
]

CLINICAL = VITALS + LABS          # 34 ตัวแปรที่วัดจากคนไข้
STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
KEYS = ["patient_id", "hospital", "ICULOS"]
TARGET = "SepsisLabel"

# ช่วงค่าอ้างอิงมาจาก reference_ranges.py (ตารางที่ตีพิมพ์) — ไม่กำหนดเองที่นี่
RANGES = MIMIC_EXTRACT_RANGES


# ------------------------------------------------ เพดานอายุของค่าที่ลากต่อ (ffill horizon)
# 4 ระดับ พร้อมเหตุผลและตัวเลขที่วัดได้จริงจากข้อมูลชุดนี้
# (p90 = เปอร์เซ็นไทล์ 90 ของ "วัดครั้งล่าสุดเมื่อกี่ชั่วโมงที่แล้ว" — ดู measurement_gap_table())
FFILL_TIERS = {
    # ระดับ 1: มอนิเตอร์ต่อตลอดเวลา  p90 อยู่ที่ 0-1 ชม.  p99 อยู่ที่ 3-23 ชม.
    #          ค่าที่เก่ากว่า 4 ชม. ไม่ได้แปลว่า "ยังเป็นแบบนั้นอยู่" แต่แปลว่ามอนิเตอร์หลุด
    4: ["HR", "O2Sat", "SBP", "MAP", "DBP", "Resp"],

    # ระดับ 2: วัดด้วยมือ / ตั้งค่าเครื่องช่วยหายใจ  ปกติทำทุก 4-8 ชม.
    8: ["Temp", "EtCO2", "FiO2"],

    # ระดับ 3: แล็บที่สั่งประจำวัน (เคมี, CBC, blood gas)  p90 อยู่ที่ 13-37 ชม.
    #          หมอสั่งซ้ำอย่างน้อยวันละครั้งในคนไข้ ICU
    24: ["BaseExcess", "HCO3", "pH", "PaCO2", "SaO2", "Lactate",
         "BUN", "Calcium", "Chloride", "Creatinine", "Glucose",
         "Magnesium", "Phosphate", "Potassium",
         "Hct", "Hgb", "WBC", "Platelets"],

    # ระดับ 4: แล็บเฉพาะทางที่สั่งนาน ๆ ครั้ง  p90 อยู่ที่ 31-59 ชม.
    #          สั่งเมื่อสงสัยเป็นเรื่อง ๆ ไป ไม่ได้สั่งประจำ
    48: ["AST", "Alkalinephos", "Bilirubin_direct", "Bilirubin_total",
         "TroponinI", "PTT", "Fibrinogen"],
}

# แปลงเป็น dict รายตัวแปรเพื่อใช้งานสะดวก
FFILL_HORIZON_HOURS = {c: h for h, cols in FFILL_TIERS.items() for c in cols}

FFILL_HORIZON_CITATION = (
    "หลักการ sample-and-hold ที่มีอายุจำกัดต่อตัวแปร: "
    "Hug & Szolovits, AMIA Annu Symp Proc 2009;2009:260-264 | "
    "Hyland et al., Nat Med 2020;26(3):364-373 (HiRID) | "
    "Yeche et al., NeurIPS 2021 Datasets & Benchmarks (HiRID-ICU-Benchmark). "
    "ตัวเลขรายตัวแปรเป็นการจับคู่ 4 ระดับของเราเอง โดยให้ครอบคลุม >= p90 "
    "ของระยะห่างการวัดจริงในชุดข้อมูลนี้ — ไม่ใช่ตารางที่ตีพิมพ์"
)

# ตรวจตอน import ว่าไม่ลืมตัวแปรไหน และไม่มีตัวไหนอยู่ 2 ระดับ
assert set(FFILL_HORIZON_HOURS) == set(CLINICAL), (
    "FFILL_HORIZON_HOURS ไม่ครบ 34 ตัวแปร: "
    f"ขาด {set(CLINICAL) - set(FFILL_HORIZON_HOURS)} | "
    f"เกิน {set(FFILL_HORIZON_HOURS) - set(CLINICAL)}"
)
assert sum(len(v) for v in FFILL_TIERS.values()) == len(CLINICAL), \
    "มีตัวแปรอยู่มากกว่า 1 ระดับ"


# ---------------------------------------------------------------- ฟังก์ชันหลัก

def apply_reference_ranges(df: pd.DataFrame, ranges: dict = None) -> tuple:
    """ใช้ช่วงค่าอ้างอิงที่ตีพิมพ์ ตามวิธี 2 ระดับของ MIMIC-Extract

    ระดับ 1 (OUTLIER) : ค่านอกช่วงนี้ = เป็นไปไม่ได้ทางกายภาพ -> ทิ้งเป็น NaN
    ระดับ 2 (VALID)   : ค่านอกช่วงนี้แต่ยังอยู่ในช่วง OUTLIER -> ตรึงไว้ที่ขอบ

    คืนค่า: (dataframe, dict สรุปจำนวนที่ทิ้งและที่ตรึงต่อคอลัมน์)
    """
    ranges = ranges or RANGES
    stats = {}
    for col in ranges:
        if col not in df.columns:
            continue
        # ปรับขอบเขตให้อยู่ที่ความละเอียดเดียวกับข้อมูล (float32)
        # ป้องกันบั๊กค่าที่อยู่บนขอบพอดี เช่น FiO2 = 1.1
        out_lo, val_lo, val_hi, out_hi = bounds_for(col)

        # ทำงานบน numpy float64 เพื่อให้ผลแน่นอน ไม่ขึ้นกับ pandas casting
        # copy=True จำเป็น: pandas 3.0 คืน array แบบอ่านอย่างเดียวถ้าคอลัมน์เป็น float64 อยู่แล้ว
        # (zero-copy view) แล้วบรรทัด v[dropped] = np.nan จะ ValueError
        # ชุดข้อมูลจริงเป็น float32 จึงไม่เคยเจอ แต่ตอน deploy อาจได้ float64 เข้ามา
        v = df[col].to_numpy(np.float64, copy=True)

        # ระดับ 1 — ทิ้งค่าที่เป็นไปไม่ได้ (นอกช่วง OUTLIER)
        present = ~np.isnan(v)
        dropped = present & ((v < out_lo) | (v > out_hi))
        n_drop = int(dropped.sum())
        v[dropped] = np.nan

        # ระดับ 2 — ตรึงค่าที่สุดขั้วแต่ยังเป็นไปได้ (นอกช่วง VALID)
        present = ~np.isnan(v)
        low = present & (v < val_lo)
        high = present & (v > val_hi)
        n_low, n_high = int(low.sum()), int(high.sum())
        v[low] = val_lo
        v[high] = val_hi

        df[col] = v.astype(np.float32)

        if n_drop or n_low or n_high:
            stats[col] = {"dropped": n_drop, "clipped_low": n_low,
                          "clipped_high": n_high,
                          "range": (out_lo, val_lo, val_hi, out_hi)}
    return df, stats


def add_measured_flags(df: pd.DataFrame, cols: list = None) -> pd.DataFrame:
    """สร้างคอลัมน์ <ตัวแปร>_measured = 1 ถ้าชั่วโมงนั้นวัดจริง, 0 ถ้าไม่ได้วัด

    ต้องเรียก *ก่อน* forward fill เท่านั้น
    ฟีเจอร์กลุ่มนี้จัดอยู่ใน M2 (รูปแบบการวัด) สำหรับ ablation study

    หมายเหตุเรื่องนิยาม (ตัดสินใจแล้ว อย่าเปลี่ยนโดยไม่มีเหตุผล):
        flag นี้สร้าง *หลัง* ใช้ช่วงค่าอ้างอิงแล้ว จึงหมายถึง
        "ชั่วโมงนั้นได้ค่าที่ใช้งานได้" ไม่ใช่ "ชั่วโมงนั้นมีการสั่งตรวจ"
        ค่าที่ถูกทิ้งเพราะเป็นไปไม่ได้ (553 ค่า = 0.001% ของทุกช่อง) จึงนับเป็น 0
        เลือกแบบนี้เพื่อให้ flag สอดคล้องกับค่าที่อยู่ในตารางจริง
        และให้ hours_since ชี้ไปยังแถวที่มีค่าใช้งานได้เสมอ
    """
    cols = cols or CLINICAL
    cols = [c for c in cols if c in df.columns]
    flags = {f"{c}_measured": df[c].notna().to_numpy(np.int8) for c in cols}
    return pd.concat([df, pd.DataFrame(flags, index=df.index)], axis=1)


def add_hours_since(df: pd.DataFrame, cols: list = None,
                    group_col: str = "patient_id") -> pd.DataFrame:
    """สร้างคอลัมน์ <ตัวแปร>_hours_since = ผ่านไปกี่ชั่วโมงตั้งแต่วัดจริงครั้งล่าสุด

    - วัดในชั่วโมงนี้        -> 0
    - วัดเมื่อ 5 ชั่วโมงก่อน  -> 5
    - ยังไม่เคยวัดเลย       -> NaN  (ตัวมันเองก็เป็นข้อมูล)

    ใช้ ICULOS เป็นเวลาจริง (ตรวจแล้วว่าต่อเนื่องทุกชั่วโมง ไม่มีชั่วโมงหาย)
    """
    cols = cols or CLINICAL
    cols = [c for c in cols if c in df.columns]
    iculos = df["ICULOS"]
    grp = df[group_col]
    out = {}
    for c in cols:
        # เวลาที่วัดครั้งล่าสุด: เอา ICULOS เฉพาะแถวที่วัดจริง แล้ว ffill ภายในคนไข้
        last_t = iculos.where(df[c].notna()).groupby(grp, sort=False).ffill()
        out[f"{c}_hours_since"] = (iculos - last_t).to_numpy(np.float32)
    return pd.concat([df, pd.DataFrame(out, index=df.index)], axis=1)


def forward_fill_by_patient(df: pd.DataFrame, cols: list = None,
                            group_col: str = "patient_id") -> pd.DataFrame:
    """เติมค่าที่หายด้วยค่าล่าสุดของ *คนไข้คนเดียวกัน* เท่านั้น

    สำคัญ: groupby ป้องกันไม่ให้ค่าของคนไข้คนก่อนหน้าไหลข้ามมา
           ถ้าลืม groupby จะเกิด data leakage ข้ามผู้ป่วยทันที

    ไม่ใช้ backward fill เด็ดขาด เพราะเท่ากับใช้ข้อมูลอนาคต
    """
    cols = cols or CLINICAL
    cols = [c for c in cols if c in df.columns]
    df[cols] = df.groupby(group_col, sort=False)[cols].ffill()
    return df


def apply_ffill_horizon(df: pd.DataFrame, horizon: dict = None,
                        cols: list = None) -> tuple:
    """ลบค่าที่ "แก่เกินไป" ทิ้ง หลังจาก forward fill แล้ว

    ต้องเรียก *หลัง* forward_fill_by_patient() และต้องมีคอลัมน์ <ตัวแปร>_hours_since อยู่แล้ว
    (hours_since คำนวณจากการวัดจริง ก่อน fill จึงเป็น "อายุของค่า" ที่ถูกต้อง)

    เงื่อนไข: ถ้า hours_since > horizon[ตัวแปร]  ->  คืนค่าเป็น NaN
        hours_since = 0 แปลว่าวัดในชั่วโมงนี้เอง (เก็บไว้เสมอ)
        hours_since = NaN แปลว่าไม่เคยวัดเลย (ค่าก็เป็น NaN อยู่แล้ว)

    คืนค่า: (dataframe, dict จำนวนช่องที่ถูกลบต่อตัวแปร)

    หมายเหตุ: เราลบเฉพาะ "ค่า" ไม่ลบ <ตัวแปร>_measured และ <ตัวแปร>_hours_since
              เพราะสองตัวนั้นคือข้อมูลเรื่องรูปแบบการวัด (กลุ่ม M2)
              ซึ่งยังถูกต้องอยู่และเป็นสิ่งที่เราตั้งใจจะศึกษาแยกต่างหาก
    """
    horizon = horizon if horizon is not None else FFILL_HORIZON_HOURS
    cols = cols or CLINICAL
    stats = {}
    for c in cols:
        hs_col = f"{c}_hours_since"
        if c not in df.columns or hs_col not in df.columns or c not in horizon:
            continue
        age = df[hs_col].to_numpy(np.float64)
        # copy=True ด้วยเหตุผลเดียวกับใน apply_reference_ranges (pandas 3.0 read-only view)
        v = df[c].to_numpy(np.float64, copy=True)
        n_before = int((~np.isnan(v)).sum())          # มีค่ากี่ช่องก่อนลบ
        stale = (~np.isnan(v)) & (age > horizon[c])
        n = int(stale.sum())
        stats[c] = {"blanked": n, "horizon_h": horizon[c],
                    "nonnull_before": n_before,
                    "pct_of_nonnull_before": 100.0 * n / max(n_before, 1)}
        if n:
            v[stale] = np.nan
            df[c] = v.astype(np.float32)
    return df, stats


def measurement_gap_table(df: pd.DataFrame, cols: list = None) -> pd.DataFrame:
    """ตารางระยะห่างระหว่างการวัดจริง — ใช้ตรวจว่าเพดานที่ตั้งไว้สมเหตุสมผลไหม

    ต้องมีคอลัมน์ <ตัวแปร>_hours_since อยู่แล้ว
    เกณฑ์ที่เราประกาศไว้: เพดานของแต่ละระดับต้อง >= p90 ของตัวแปรในระดับนั้น
    """
    cols = cols or CLINICAL
    rows = []
    for c in cols:
        hs = f"{c}_hours_since"
        if hs not in df.columns:
            continue
        v = df[hs].to_numpy(np.float64)
        v = v[~np.isnan(v)]
        if len(v) == 0:
            continue
        h = FFILL_HORIZON_HOURS.get(c, np.nan)
        rows.append({"variable": c, "horizon_h": h,
                     "p50": np.percentile(v, 50), "p90": np.percentile(v, 90),
                     "p95": np.percentile(v, 95), "p99": np.percentile(v, 99),
                     "max": v.max(),
                     "horizon_covers_p90": bool(h >= np.percentile(v, 90))})
    return pd.DataFrame(rows).sort_values(["horizon_h", "p90"])


def fill_static_by_patient(df: pd.DataFrame, cols: list = None,
                           group_col: str = "patient_id") -> pd.DataFrame:
    """เติมข้อมูลคงที่ (อายุ เพศ หอผู้ป่วย) ด้วย forward fill เท่านั้น

    ประวัติการแก้ (สำคัญ):
        เวอร์ชันแรกใช้ backward fill ด้วย โดยให้เหตุผลว่า "ค่าพวกนี้ไม่เปลี่ยนตามเวลา
        จึงปลอดภัย" — เหตุผลนั้นเป็นจริงกับ *ชุดข้อมูลนี้* แต่ไม่ใช่คุณสมบัติของ *โค้ด*

        โมดูลนี้ประกาศว่าใช้ตอน deploy ได้ด้วย ถ้าข้อมูลจริงมี Unit1 ว่างในชั่วโมงแรก
        แล้วมาปรากฏชั่วโมงที่ 5 การ bfill จะดึงค่าจากอนาคตมาใช้ = ผิดกฎของโครงงานเอง
        และเกิด train/serve skew

        ตรวจแล้วว่าการตัด bfill ออกไม่เปลี่ยนผลกับข้อมูลชุดนี้เลย (0 เซลล์)
        เพราะคอลัมน์คงที่ทุกตัวมีค่าครบตั้งแต่แถวแรกอยู่แล้ว
    """
    cols = cols or STATIC
    cols = [c for c in cols if c in df.columns]
    df[cols] = df.groupby(group_col, sort=False)[cols].ffill()
    return df


def assert_static_constant(df: pd.DataFrame, cols: list = None,
                           group_col: str = "patient_id") -> None:
    """ตรวจว่าคอลัมน์คงที่ไม่เปลี่ยนค่าภายในคนไข้คนเดียวกันจริง

    ถ้าเปลี่ยน แปลว่าสมมติฐานของเราผิดและต้องทบทวนวิธีเติมค่า
    """
    cols = cols or STATIC
    bad = []
    for c in cols:
        if c not in df.columns:
            continue
        n = df.groupby(group_col, observed=True, sort=False)[c].nunique(dropna=True)
        n_varying = int((n > 1).sum())
        if n_varying:
            bad.append((c, n_varying))
    if bad:
        raise ValueError(f"คอลัมน์คงที่มีค่าเปลี่ยนภายในคนไข้: {bad}")


def safe_pulse_pressure(df: pd.DataFrame, clip_negative: bool = True) -> tuple:
    """PulsePressure = SBP - DBP พร้อมยามเฝ้าประตู (guard) ที่ต้องมี

    ทำไมต้อง guard (ผู้ตรวจงานชี้ และการตรวจสอบภายในของเราเองก็เจอ):
        ค่าความดันในชุดนี้ขัดแย้งกันเองอยู่จำนวนหนึ่ง เพราะมาจากอุปกรณ์คนละชนิด
        (cuff กับ arterial line) และเพราะ forward fill เอาค่าคนละเวลามาไว้แถวเดียวกัน
            ก่อน ffill : SBP < DBP 146 แถว | MAP < DBP 6,824 | MAP > SBP 1,184
            หลัง ffill : SBP < DBP 677 แถว | MAP < DBP 21,878 | MAP > SBP 2,903
        ถ้าคำนวณ SBP - DBP ตรง ๆ จะได้ค่าติดลบ ซึ่งเป็นไปไม่ได้ทางสรีรวิทยา
        โมเดลจะเรียนรู้ "ค่าติดลบ = อะไรบางอย่าง" ซึ่งจริง ๆ คือ artefact ของการเติมค่า

    วิธีจัดการ (ประกาศไว้ชัด ๆ ไม่ซ่อน):
        - แถวที่ SBP < DBP  ->  PulsePressure = NaN (ไม่ใช่ 0 ไม่ใช่ค่าสัมบูรณ์)
        - เพิ่มคอลัมน์ BP_inconsistent = 1 เพื่อให้โมเดลรู้ว่าแถวนี้ความดันขัดแย้งกัน
          (ตัวมันเองก็เป็นข้อมูล — บอกว่าข้อมูลชุดนี้เชื่อถือได้แค่ไหน)
    """
    if not {"SBP", "DBP"}.issubset(df.columns):
        return df, {}
    sbp = df["SBP"].to_numpy(np.float64)
    dbp = df["DBP"].to_numpy(np.float64)
    pp = sbp - dbp

    bad = np.zeros(len(df), dtype=bool)
    both = (~np.isnan(sbp)) & (~np.isnan(dbp))
    bad |= both & (sbp < dbp)
    if "MAP" in df.columns:
        mp = df["MAP"].to_numpy(np.float64)
        tri = both & (~np.isnan(mp))
        bad |= tri & ((mp < dbp) | (mp > sbp))

    n_bad = int(bad.sum())
    if clip_negative:
        pp[bad] = np.nan
    df["PulsePressure"] = pp.astype(np.float32)
    df["BP_inconsistent"] = bad.astype(np.int8)
    return df, {"bp_inconsistent_rows": n_bad,
                "pct": 100.0 * n_bad / max(len(df), 1)}


def clean(df: pd.DataFrame, add_measurement_features: bool = True,
          ffill_horizon=None, add_pulse_pressure: bool = False,
          return_stats: bool = False) -> tuple:
    """ทำความสะอาดครบทุกขั้นตอน — ใช้ตัวนี้ทั้งตอนเทรนและตอนใช้งานจริง

    ลำดับสำคัญมาก:
        1. เรียงตาม (คนไข้, เวลา) ก่อน  ไม่งั้น forward fill ผิดลำดับ
        2. แปลงค่าผิดปกติเป็น NaN
        3. สร้าง flag การวัด  <-- ต้องก่อน fill
        4. สร้าง hours_since  <-- ต้องก่อน fill
        5. forward fill
        6. ลบค่าที่แก่เกินเพดาน  <-- ใหม่ (ปิดไว้เป็นค่าเริ่มต้น)

    พารามิเตอร์
        ffill_horizon : None  = ไม่จำกัดอายุ (พฤติกรรมเดิม — ค่าเริ่มต้น)
                        "default" = ใช้ตาราง FFILL_HORIZON_HOURS
                        dict  = ตารางที่กำหนดเอง {ชื่อตัวแปร: ชั่วโมง}
                        ตั้งเป็น None เป็นค่าเริ่มต้นโดยตั้งใจ เพื่อไม่ให้ผลลัพธ์เดิม
                        (sepsis_clean.parquet และรายงานตรวจสอบ 4 ชั้น) เปลี่ยนโดยไม่รู้ตัว
        add_pulse_pressure : สร้าง PulsePressure พร้อม guard (ดู safe_pulse_pressure)
        return_stats : False = คืน (df, counts) เหมือนเดิมเป๊ะ (โค้ดเก่าใช้ได้ต่อ)
                       True  = คืน (df, counts, extra) โดย extra มีคีย์ horizon, bp

    คืนค่า: (dataframe, dict นับการแก้ค่านอกช่วง)  [+ dict สรุปเพิ่ม ถ้า return_stats=True]
    """
    # mergesort = stable sort  ป้องกันลำดับไม่แน่นอนถ้าเจอ (คนไข้, ชั่วโมง) ซ้ำ
    df = df.sort_values(["patient_id", "ICULOS"],
                        kind="mergesort").reset_index(drop=True)
    assert_static_constant(df)          # ยืนยันสมมติฐานก่อนเติมค่าคงที่
    df, counts = apply_reference_ranges(df)

    if add_measurement_features:
        df = add_measured_flags(df)
        df = add_hours_since(df)

    df = forward_fill_by_patient(df)
    df = fill_static_by_patient(df)

    horizon_stats = {}
    if ffill_horizon is not None:
        if not add_measurement_features:
            raise ValueError(
                "ffill_horizon ต้องใช้คู่กับ add_measurement_features=True "
                "เพราะต้องมีคอลัมน์ <ตัวแปร>_hours_since ไว้คำนวณอายุของค่า")
        table = FFILL_HORIZON_HOURS if ffill_horizon == "default" else ffill_horizon
        df, horizon_stats = apply_ffill_horizon(df, table)

    bp_stats = {}
    if add_pulse_pressure:
        df, bp_stats = safe_pulse_pressure(df)

    # ค่าเริ่มต้นคืน tuple 2 ตัวเหมือนเดิมเป๊ะ — 06_clean_data.py และ
    # 10_negative_control.py วนลูป counts.items() อยู่ ถ้าใส่คีย์แปลกปลอมเข้าไปจะพัง
    if return_stats:
        return df, counts, {"horizon": horizon_stats, "bp": bp_stats}
    return df, counts
