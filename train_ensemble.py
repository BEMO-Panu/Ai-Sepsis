import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier

def apply_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    print(" กำลังสร้างฟีเจอร์ Multi-organ & Patient Baseline...")
    df = df.copy()

    if "Patient_ID" in df.columns:
        df = df.sort_values(["Patient_ID", "ICULOS"]).reset_index(drop=True)
        grp = df.groupby("Patient_ID")
    else:
        grp = None

    # 1. Forward-fill ผลแล็บ
    vitals_labs = ["HR", "SBP", "MAP", "DBP", "Resp", "Temp", "O2Sat", "Lactate", "WBC", "Creatinine", "BUN"]
    present_cols = [c for c in vitals_labs if c in df.columns]
    if grp is not None:
        df[present_cols] = grp[present_cols].ffill()

    # 2. Baseline Normalization (เทียบกับสภาพปกติ 8 ชั่วโมงแรกของคนไข้คนนั้น)
    if grp is not None:
        for col in ["HR", "MAP", "Resp"]:
            if col in df.columns:
                # คำนวณค่าเฉลี่ย baseline ของแต่ละคน
                base_val = grp[col].transform(lambda s: s.iloc[:8].mean())
                df[f"{col}_diff_from_base"] = df[col] - base_val

    # 3. Clinical Indices & Multi-organ Interaction
    sbp_safe = df["SBP"].replace(0, np.nan)
    df["ShockIndex"] = df["HR"] / sbp_safe
    df["PulsePressure"] = df["SBP"] - df["DBP"]

    # การล้มเหลวข้ามระบบ (Circulatory + Respiratory): ความดันตกคู่กับหายใจเร็ว
    df["Shock_x_Tachypnea"] = (df["ShockIndex"] > 0.85).astype(float) * (df["Resp"] > 22).astype(float)

    # 4. Sustained Trend (ค่าเฉลี่ย 4 และ 8 ชม. เพื่อดูความต่อเนื่อง)
    if grp is not None:
        for col in ["HR", "MAP", "Resp"]:
            if col in df.columns:
                df[f"{col}_mean_4h"] = grp[col].rolling(4, min_periods=1).mean().reset_index(level=0, drop=True)
                df[f"{col}_delta_6h"] = grp[col].diff(periods=6).fillna(0.0).reset_index(level=0, drop=True)

    return df

def apply_label_shift(df: pd.DataFrame, lead_hours: int = 8) -> pd.DataFrame:
    """สอนโมเดลด้วยหน้าต่างเตือนล่วงหน้า 8 ชม. (เพื่อให้ครอบคลุมเกณฑ์ >= 6 ชม.)"""
    print(f" กำลังทำ Label Shift ย้อนหลัง {lead_hours} ชั่วโมง...")
    df = df.copy()
    if "Patient_ID" in df.columns:
        df = df.sort_values(["Patient_ID", "ICULOS"]).reset_index(drop=True)
        def shift_patient(series):
            shifted = series.rolling(window=lead_hours + 1, min_periods=1).max().shift(-lead_hours)
            return shifted.fillna(0).astype(int)
        df["Target_Early"] = df.groupby("Patient_ID")["SepsisLabel"].transform(shift_patient)
        df["Target_Early"] = np.maximum(df["Target_Early"], df["SepsisLabel"])
    else:
        df["Target_Early"] = df["SepsisLabel"]
    return df

# โหลดข้อมูล
print("กำลังโหลด combined_data.csv...")
df_raw = pd.read_csv("combined_data.csv")

df_shifted = apply_label_shift(df_raw, lead_hours=8)
df_feat = apply_clinical_features(df_shifted)

drop_cols = [c for c in ["Patient_ID", "SepsisLabel", "Target_Early", "hospital"] if c in df_feat.columns]
X = df_feat.drop(columns=drop_cols).apply(pd.to_numeric, errors="coerce")
y = df_feat["Target_Early"]

neg_pos_ratio = (len(y) - sum(y)) / sum(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# เทรนโมเดล
print(" กำลังเทรน XGBoost...")
xgb_model = XGBClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.03,
    scale_pos_weight=neg_pos_ratio * 1.1, eval_metric="logloss", random_state=42
)
xgb_model.fit(X_train, y_train)

print(" กำลังเทรน LightGBM...")
lgb_model = LGBMClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.03,
    scale_pos_weight=neg_pos_ratio * 1.1, random_state=42, verbose=-1
)
lgb_model.fit(X_train, y_train)

print(" กำลังเทรน Random Forest...")
rf_model = RandomForestClassifier(n_estimators=120, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1)
rf_model.fit(X_train.fillna(0), y_train)

# Ensemble Soft-voting
w_xgb, w_lgb, w_rf = 0.45, 0.45, 0.10
prob_xgb = xgb_model.predict_proba(X_test)[:, 1]
prob_lgb = lgb_model.predict_proba(X_test)[:, 1]
prob_rf = rf_model.predict_proba(X_test.fillna(0))[:, 1]
ensemble_prob = (w_xgb * prob_xgb) + (w_lgb * prob_lgb) + (w_rf * prob_rf)

# หา Optimal Threshold ทางคณิตศาสตร์ (F2-score: เน้นจับคนไข้แต่คุม Precision)
precision, recall, thresholds = precision_recall_curve(y_test, ensemble_prob)
f2_scores = (5 * precision * recall) / (4 * precision + recall + 1e-8)
best_idx = np.argmax(f2_scores)
optimal_thr = float(thresholds[best_idx])
print(f" Optimal Threshold ที่คำนวณได้: {optimal_thr:.3f} (AUROC: {roc_auc_score(y_test, ensemble_prob):.4f})")

# บันทึก Bundle
bundle = {
    "xgb": xgb_model,
    "lgb": lgb_model,
    "rf": rf_model,
    "weights": (w_xgb, w_lgb, w_rf),
    "threshold": optimal_thr,
    "feature_names": list(X.columns)
}
joblib.dump(bundle, "ensemble_sepsis_bundle.pkl")
print(" บันทึกไฟล์ ensemble_sepsis_bundle.pkl สำเร็จ")
