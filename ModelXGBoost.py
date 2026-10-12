import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report, average_precision_score

def train_sepsis_model(input_file, model_output_file):
    print(f"📥 กำลังโหลดข้อมูลจาก '{input_file}'...")
    df = pd.read_csv(input_file)
    
    print("🔀 กำลังแบ่งชุดข้อมูล Train/Test (Patient-level Split)...")
    # 1. ดึงรายชื่อผู้ป่วยทั้งหมดออกมาแบบไม่ซ้ำ
    unique_patients = df['Patient_ID'].unique()
    
    # 2. แบ่งรายชื่อผู้ป่วยออกเป็น Train 80% และ Test 20%
    train_patients, test_patients = train_test_split(unique_patients, test_size=0.2, random_state=42)
    
    # 3. กรองข้อมูลกลับไปตามรายชื่อผู้ป่วย
    train_df = df[df['Patient_ID'].isin(train_patients)]
    test_df = df[df['Patient_ID'].isin(test_patients)]
    
    # 4. แยก Features (X) และ Target (y)
    # ไม่เอา Patient_ID เข้าไปเทรนเพราะเป็นแค่ชื่อ
    X_train = train_df.drop(columns=['Patient_ID', 'SepsisLabel'])
    y_train = train_df['SepsisLabel']
    X_test = test_df.drop(columns=['Patient_ID', 'SepsisLabel'])
    y_test = test_df['SepsisLabel']
    
    print(f"   - ชุด Train: {X_train.shape[0]} แถว (ผู้ป่วย {len(train_patients)} คน)")
    print(f"   - ชุด Test: {X_test.shape[0]} แถว (ผู้ป่วย {len(test_patients)} คน)")

    # คำนวณสัดส่วนคนปกติ / คนเป็น Sepsis เพื่อปรับ weight
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_weight = neg_count / pos_count
    print(f"⚖️ สัดส่วนข้อมูล Imbalanced -> ปรับ scale_pos_weight เป็น: {scale_weight:.2f}")

    print("\n🧠 กำลังเทรนโมเดล XGBoost... (อาจใช้เวลา 1-5 นาที ขึ้นอยู่กับ CPU)")
    # สร้างโมเดล XGBoost
    model = xgb.XGBClassifier(
        n_estimators=150,           # จำนวนต้นไม้
        max_depth=6,                # ความลึกของต้นไม้
        learning_rate=0.1,          # ความเร็วในการเรียนรู้
        scale_pos_weight=scale_weight, # ช่วยเรื่องข้อมูล Imbalanced
        random_state=42,
        n_jobs=-1                   # ใช้ CPU ทุก Core
    )
    

    model.fit(X_train, y_train)
    
    print("กำลังทดสอบกับชุด Test...")
    # ทำนายความน่าจะเป็น (Probability)
    y_pred_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    
    # ประเมินผล
    auroc = roc_auc_score(y_test, y_pred_prob)
    auprc = average_precision_score(y_test, y_pred_prob)
    
    print("\n=======================================")
    print("ผลการทดสอบโมเดล XGBoost (Baseline)")
    print("=======================================")
    print(f"AUROC Score: {auroc:.4f}")
    print(f"AUPRC Score: {auprc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print(f"\nกำลังบันทึกโมเดลเป็น '{model_output_file}'...")
    model.save_model(model_output_file)

if __name__ == "__main__":
    INPUT_FILE = "cleaned_data.csv"
    OUTPUT_MODEL = "xgb_sepsis_model.json"
    
    train_sepsis_model(INPUT_FILE, OUTPUT_MODEL)