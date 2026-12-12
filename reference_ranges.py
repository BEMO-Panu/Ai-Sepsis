"""
ช่วงค่าอ้างอิงสำหรับตรวจจับค่าผิดปกติ — คัดลอกจากตารางที่ตีพิมพ์ ไม่ได้กำหนดเอง

แหล่งที่มา (ตารางเดียวกันเป๊ะทั้งสองแหล่ง ตรวจสอบแล้ว):

  [1] Wang S, McDermott MBA, Chauhan G, Ghassemi M, Hughes MC, Naumann T.
      MIMIC-Extract: A Data Extraction, Preprocessing, and Representation
      Pipeline for MIMIC-III. ACM CHIL 2020. arXiv:1907.08322
      ไฟล์: resources/variable_ranges.csv

  [2] Harutyunyan H, Khachatrian H, Kale DC, Ver Steeg G, Galstyan A.
      Multitask learning and benchmarking with clinical time series data.
      Scientific Data 6, 96 (2019).
      repo: YerevaNN/mimic3-benchmarks
      ไฟล์: mimic3benchmark/resources/variable_ranges.csv

ทำไมต้องใช้ตารางที่ตีพิมพ์:
    ถ้าเรากำหนดช่วงเอง ผู้ตรวจงานจะถามว่า "เอาตัวเลขนี้มาจากไหน"
    และเราจะตอบไม่ได้ นี่คือ investigator-defined threshold ซึ่งเป็นจุดอ่อน
    การใช้ตารางที่ผ่าน peer review แล้วทำให้อ้างอิงได้และทำซ้ำได้

วิธีใช้ตาม MIMIC-Extract (ทำ 2 ระดับ):
    ค่า < OUTLIER_LOW หรือ > OUTLIER_HIGH  -> ทิ้ง (NaN)   = เป็นไปไม่ได้แน่นอน
    ค่า < VALID_LOW                        -> ตรึงที่ VALID_LOW
    ค่า > VALID_HIGH                       -> ตรึงที่ VALID_HIGH

หมายเหตุสำคัญ:
    ตารางนี้ "อนุรักษ์นิยม" คือตัดเฉพาะค่าที่เป็นไปไม่ได้จริง ๆ
    ค่าที่ผิดปกติมากแต่ยังอยู่ในช่วง เช่น Resp = 100 ครั้ง/นาที จะไม่ถูกตัด
    เราเลือกไม่แก้ตัวเลขในตาราง เพื่อไม่ให้เป็นเกณฑ์ที่ผู้วิจัยตั้งเอง
"""

# (คอลัมน์ของเรา) : (ชื่อใน MIMIC-Extract, OUTLIER_LOW, VALID_LOW, VALID_HIGH, OUTLIER_HIGH)
MIMIC_EXTRACT_RANGES = {
    # ---- สัญญาณชีพ ----
    "HR":              ("Heart rate",                          0.0,   0.0,   350.0,   390.0),
    "O2Sat":           ("Oxygen saturation",                   0.0,   0.0,   100.0,   150.0),
    "Temp":            ("Temperature",                        14.2,  26.0,    45.0,    47.0),
    "SBP":             ("Systolic blood pressure",             0.0,   0.0,   375.0,   375.0),
    "MAP":             ("Mean blood pressure",                 0.0,  14.0,   330.0,   375.0),
    "DBP":             ("Diastolic blood pressure",            0.0,   0.0,   375.0,   375.0),
    "Resp":            ("Respiratory rate",                    0.0,   0.0,   300.0,   330.0),
    # ---- ค่าแล็บ ----
    "HCO3":            ("Bicarbonate",                         0.0,   0.0,    60.0,    66.0),
    "FiO2":            ("Fraction inspired oxygen",            0.2,   0.21,    1.0,     1.1),
    "pH":              ("pH",                                  6.3,   6.3,     8.4,    10.0),
    "PaCO2":           ("Partial pressure of carbon dioxide",  0.0,   0.0,   200.0,   220.0),
    "SaO2":            ("Oxygen saturation",                   0.0,   0.0,   100.0,   150.0),
    "AST":             ("Asparate aminotransferase",           0.0,   6.0, 20000.0, 22000.0),
    "BUN":             ("Blood urea nitrogen",                 0.0,   0.0,   250.0,   275.0),
    "Alkalinephos":    ("Alkaline phosphate",                  0.0,  20.0,  3625.0,  4000.0),
    "Chloride":        ("Chloride",                            0.0,  50.0,   175.0,   200.0),
    "Creatinine":      ("Creatinine",                          0.0,   0.1,    60.0,    66.0),
    "Glucose":         ("Glucose",                             0.0,  33.0,  2000.0,  2200.0),
    "Lactate":         ("Lactate",                             0.0,   0.4,    30.0,    33.0),
    "Magnesium":       ("Magnesium",                           0.0,   0.0,    20.0,    22.0),
    "Phosphate":       ("Phosphate",                           0.0,   0.5,    20.0,    22.0),
    "Potassium":       ("Potassium",                           0.0,   0.0,    12.0,    15.0),
    "Bilirubin_total": ("Bilirubin (total)",                   0.0,   0.1,    60.0,    66.0),
    "TroponinI":       ("Troponin-I",                          0.0,   0.01,   49.6,   575.0),
    "Hct":             ("Hematocrit",                          0.0,   0.0,    75.0,   100.0),
    "Hgb":             ("Hemoglobin",                          0.0,   0.0,    25.0,    30.0),
    "PTT":             ("Partial thromboplastin time",         0.0,  18.8,   150.0,   150.0),
    "WBC":             ("White blood cell count",              0.0,   0.0,  1000.0,  1100.0),
    "Platelets":       ("Platelets",                           0.0,   0.0,  2000.0,  2200.0),
}

# ตัวแปรที่ตารางอ้างอิงไม่มีช่วงระบุไว้ -> เราจะไม่แตะต้องเลย
# (ไม่กำหนดช่วงเอง เพราะจะกลายเป็นเกณฑ์ที่ผู้วิจัยตั้งขึ้น)
NO_PUBLISHED_RANGE = [
    "EtCO2",             # ไม่มีในตาราง
    "BaseExcess",        # ไม่มีในตาราง
    "Calcium",           # มีในตารางแต่ช่องว่างเปล่า
    "Bilirubin_direct",  # มีในตารางแต่ช่องว่างเปล่า
    "Fibrinogen",        # ไม่มีในตาราง
]

CITATION = (
    "Wang S, et al. MIMIC-Extract. ACM CHIL 2020 (arXiv:1907.08322); "
    "Harutyunyan H, et al. Sci Data 6:96 (2019), YerevaNN/mimic3-benchmarks"
)

# ---------------------------------------------------------------------------
# ชุดที่ 2 — ช่วงค่าที่ทีมแข่งขันจริงใช้ (สำหรับทำ sensitivity analysis)
# ---------------------------------------------------------------------------
# ทำไมต้องมีชุดที่ 2:
#     ตาราง MIMIC-Extract อนุรักษ์นิยมมาก ค่าอย่าง Resp = 100 ครั้ง/นาที ยังผ่าน
#     ในขณะที่ทีมที่แข่ง PhysioNet 2019 จริงหลายทีมใช้ช่วงที่แคบกว่ามาก
#     เราจึงเก็บช่วงของพวกเขาไว้เทียบ เพื่อวัดว่าการเลือกช่วงกระทบผลแค่ไหน
#     (ไม่ใช่การกำหนดตัวเลขเอง แต่เป็นการอ้างอิงสิ่งที่ทีมอื่นใช้จริง)
#
# ที่มา: โค้ดต้นฉบับที่เผยแพร่พร้อมการแข่งขัน อยู่ในโฟลเดอร์นี้
#   [A] CRASHers — sources/CRASHers/.../sequence_processing.py
#       ฟังก์ชัน generate_limits_vitals() + clean_vitals()
#       ทำเป็น NaN เหมือนเรา แต่ทำเฉพาะสัญญาณชีพ 7 ตัว ค่าแล็บปล่อยว่างทั้งหมด
#   [B] NNMIH — sources/NNMIH/.../ (ตัวแปร hr_b, hr_u ฯลฯ)
#       ใช้ np.clip ไม่ใช่ NaN และครอบคลุม 15 ตัวแปร

CRASHERS_VITAL_RANGES = {          # (lo, hi) -> นอกช่วงทำเป็น NaN
    "HR":    (20, 300),
    "Resp":  (1, 80),
    "O2Sat": (20, 100),
    "SBP":   (10, 300),
    "DBP":   (10, 280),
    "Temp":  (28, 48),
    "MAP":   (20, 300),
}

NNMIH_CLIP_RANGES = {              # (lo, hi) -> นอกช่วง clip; None = ไม่จำกัดด้านนั้น
    "HR": (30, 200), "Temp": (30, 45), "SBP": (40, 200), "MAP": (40, 200),
    "DBP": (40, 200), "Resp": (1, 60), "EtCO2": (1, 90),
    "BaseExcess": (None, 40), "FiO2": (0, 1), "Chloride": (60, None),
    "Creatinine": (1, 30), "Bilirubin_direct": (None, 25),
    "Potassium": (1, 10), "Hgb": (None, 25), "PTT": (None, 150),
    "WBC": (None, 300), "Fibrinogen": (None, 1000), "Platelets": (None, 1000),
}

TEAM_RANGE_CITATION = (
    "CRASHers และ NNMIH — โค้ดที่เผยแพร่พร้อม PhysioNet/CinC Challenge 2019, "
    "อยู่ใน challenge-2019/sources/"
)


def align_to_float32(x: float) -> float:
    """ปรับค่าขอบเขตให้อยู่ที่ความละเอียดเดียวกับข้อมูล (float32)

    ทำไมต้องมีฟังก์ชันนี้ (บั๊กจริงที่เจอตอนตรวจสอบ):
        ข้อมูลถูกเก็บเป็น float32 เพื่อประหยัดหน่วยความจำ
        ค่า FiO2 = 1.1 เมื่อเก็บเป็น float32 แล้วอ่านกลับมาเป็น float64
        จะได้ 1.100000023841858 ซึ่ง "มากกว่า" 1.1 โดยไม่ได้ตั้งใจ
        ทำให้ถูกตัดทิ้งทั้งที่ตามนิยามควรเก็บไว้แล้วตรึงที่ 1.0

        การปรับขอบเขตให้เป็น float32 ก่อนเทียบ ทำให้ผลลัพธ์แน่นอน
        และไม่ขึ้นกับว่าเทียบใน float32 หรือ float64

    ตัวอย่าง: align_to_float32(1.1) -> 1.100000023841858
    """
    import numpy as np
    return float(np.float32(x))


def bounds_for(col: str):
    """คืนขอบเขต 4 ค่าที่ปรับความละเอียดแล้ว: (out_lo, val_lo, val_hi, out_hi)"""
    _src, ol, vl, vh, oh = MIMIC_EXTRACT_RANGES[col]
    return tuple(align_to_float32(x) for x in (ol, vl, vh, oh))
