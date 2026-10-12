import numpy as np
import pandas as pd
import joblib

# 1. โหลด Bundle โมเดลทั้งหมด
bundle = joblib.load("ensemble_sepsis_bundle.pkl")
xgb_model = bundle["xgb"]
lgb_model = bundle["lgb"]
rf_model = bundle["rf"]
w_xgb, w_lgb, w_rf = bundle["weights"]
threshold = bundle["threshold"]

# 2. ข้อมูลคนไข้จำลอง 40 ฟีเจอร์
patient_data = np.full((1, 40), np.nan)
patient_data[0, 0] = 110  # HR สูง
patient_data[0, 1] = 94   # O2Sat ค่อนข้างต่ำ
patient_data[0, 2] = 38.8 # Temp มีไข้สูง
patient_data[0, 3] = 85   # SBP ความดันตก
patient_data[0, 34] = 68  # Age

df_patient = pd.DataFrame(patient_data)

# 3. รวมคะแนนจาก 3 โมเดล
p_xgb = xgb_model.predict_proba(df_patient)[0, 1]
p_lgb = lgb_model.predict_proba(df_patient)[0, 1]
p_rf = rf_model.predict_proba(df_patient.fillna(0))[0, 1]

final_score = (w_xgb * p_xgb) + (w_lgb * p_lgb) + (w_rf * p_rf)

print("=" * 45)
print(f"XGBoost Prob:       {p_xgb:.4f}")
print(f"LightGBM Prob:      {p_lgb:.4f}")
print(f"Random Forest Prob: {p_rf:.4f}")
print("-" * 45)
print(f"Ensemble Risk Score: {final_score:.4f}")

if final_score >= threshold:
    print(f"⚠️ เสี่ยงสูงต่อภาวะ Sepsis (Threshold = {threshold})")
else:
    print("✅ สัญญาณชีพอยู่ในเกณฑ์ปลอดภัย")
print("=" * 45)