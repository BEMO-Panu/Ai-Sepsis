# SepsisLens
ระบบต้นแบบเฝ้าระวังผู้ป่วย ICU ด้วย frozen XGBoost, SIRS และสรุปข้อมูลภาษาไทยผ่าน Gemini

## Dashboard preview

[Open the Streamlit demo](https://sepsislens-bemo.streamlit.app/) · Research prototype for simulation only

SepsisLens replays ICU records one hour at a time. The dashboard compares alerts from a frozen XGBoost model with alerts based on SIRS criteria. Select a bed to inspect the score history, see which measurements are missing and trace when each alert first appeared.

![SepsisLens dashboard with a simulated ICU bed list, patient details and separate XGBoost and SIRS charts](docs/sepsislens-dashboard.png)

In this example, the selected bed has a SIRS alert while the model score remains below its threshold. The two charts show how those signals changed over five hours. The raw model score is not a calibrated probability.

## ผู้พัฒนา
นาย สรวิศ ผดุงกุล

นาย ภาณุ  พรธวัลวงศา  

**Research Prototype — Not for Clinical Use**

## ติดตั้ง

ติดตั้ง Python 3.11 ขึ้นไป แล้วรันจากโฟลเดอร์โปรเจกต์

```bash
python3 -m pip install -r requirements-simulator.txt
```

บน Windows ใช้ `py -3` แทน `python3` ได้ เวอร์ชัน dependencies ใน requirements-runtime.txt มาจากเครื่องพัฒนา ความเข้ากันได้ของทุกเวอร์ชัน Python และ Windows ยังต้องตรวจบนเครื่องปลายทาง

## เตรียมข้อมูลก่อนจำลอง

ดาวน์โหลด PhysioNet Challenge 2019 version 1.0.0 จาก
https://physionet.org/content/challenge-2019/1.0.0/
แล้วแตกไฟล์ PSV ให้ได้โครงสร้างนี้โดยไม่มีโฟลเดอร์ซ้อนเพิ่ม

```text
Ai-Sepsis/
  xgb_dashboard.py
  xgb_model.json
  sepsis_imputer.joblib
  training_setA/
    p000001.psv
    ...
  training_setB/
    p100001.psv
    ...
```

ข้อมูลผู้ป่วย PSV และ cleaned_data.csv ต้องจัดเตรียมแยกจาก GitHub
ใช้ข้อมูลต้นฉบับตามเงื่อนไขของ PhysioNet และคงชื่อไฟล์ไว้เพื่อให้ simulator ระบุผู้ป่วยและโรงพยาบาลได้ถูกต้อง
รายชื่อ train/validation/test ที่รวมไว้เป็นไฟล์กำหนด split เดิม

## เปิดโปรแกรม

```bash
python3 -m streamlit run xgb_dashboard.py
```

macOS ดับเบิลคลิก `Start.command` ได้ หากสิทธิ์เปิดไฟล์ถูกเปลี่ยนหลังดาวน์โหลด ใช้ `chmod +x Start.command`
Windows เปิด `Start.bat` หรือใช้ `py -3 -m streamlit run xgb_dashboard.py`
โปรแกรมสร้างฐานข้อมูลใหม่ใน simulation_runs/ เมื่อเริ่มใช้งาน

## Gemini

เปิดแถบด้านข้าง “เชื่อมต่อ Gemini” ใส่ API key และชื่อโมเดลที่บัญชีเข้าถึงได้ แล้วกดทดสอบ
ค่าเริ่มต้นคือ gemini-3.8-flash ซึ่งต้องมีให้ใช้ในบัญชีของผู้ใช้
หรือกำหนด GEMINI_API_KEY และ GEMINI_MODEL เป็น environment variables
Key ที่ใส่ใน UI เก็บใน session การสรุปส่งข้อเท็จจริงของชั่วโมงที่เปิดเผยไป Google และอาจมีค่าใช้จ่าย
ปุ่มทดสอบตรวจการเข้าถึงโมเดล ส่วนการสร้างสรุปรอการตอบกลับเครือข่ายได้ 60 วินาที
หน้าจอแสดงสรุปตามกฎระหว่างรอและเมื่อ API ขัดข้อง

## ไฟล์หลัก

- xgb_dashboard.py — หน้าจอ ICU การควบคุมจำลองและรายละเอียดผู้ป่วย
- xgb_simulator.py — replay ตามลำดับเวลาและจัดการ admission
- xgb_predictor.py — โหลด frozen model และ imputer เตรียม 40 features และทำนาย
- xgb_engine.py — ประมวลผลรายชั่วโมงพร้อมบันทึกข้อมูลและแจ้งเตือน
- xgb_explain.py — SHAP attribution ของ XGBoost
- db.py และ schema.py — SQLite, transaction, admission isolation และ audit
- sirs.py, sirs_store.py และ sirs_dashboard.py — คำนวณ SIRS พร้อมแสดงข้อมูลที่ขาดและ alert แยก
- patient_summary.py — สรุปตามกฎและเชื่อม Gemini
- news2*.py — ส่วนรองรับงาน NEWS2 เดิม ซึ่งปิดใน workflow V1.0
- tests/ — regression tests ของ runtime ที่รวมในคลังนี้

XGBoost แสดง Raw Model Score ใช้ threshold คงที่ 0.629168272018
การแจ้งเตือนและสรุปใช้ข้อมูลถึงชั่วโมงที่เปิดเผยแล้วเท่านั้น

## ทดสอบ

```bash
python3 -m pytest -q
```

tests/conftest.py ตรวจ SHA256 ของ frozen artifacts ทั้งหกไฟล์ก่อนและหลังทดสอบ
จึงต้องมี cleaned_data.csv ฉบับ frozen เดิมพร้อมชุด PSV ก่อนรัน tests
ดาวน์โหลด PSV อย่างเดียวไม่ทำให้มี cleaned_data.csv ฉบับ frozen
ขอสำเนา artifact นี้จากเจ้าของโครงการและเทียบกับ tests/frozen_artifacts.sha256.json
คลังนี้รวม tests สำหรับ runtime ส่วนผลการประเมิน Phase 4 และชุดวิจัยเต็มเก็บแยกในโครงการต้นฉบับ

โมเดลและ imputer รวมไว้เพื่อเปิดโปรแกรมได้โดยไม่ต้องฝึกใหม่

## Interactive Demo สำหรับเปิดผ่านเว็บ

ไฟล์เริ่มต้นสำหรับโฮสต์คือ `streamlit_app.py`

```bash
python3 -m streamlit run streamlit_app.py
```

หน้าแรกอธิบายโครงการและมีปุ่มเปิดเดโม ผู้เข้าชมแต่ละ session ใช้ฐานข้อมูลชั่วคราวคนละชุด
ประวัติเดโมออนไลน์อาจหายเมื่อ session ถูกเก็บกวาดหรือบริการรีสตาร์ต
การเปิดไฟล์ xgb_dashboard.py ตามปกติยังใช้ฐานข้อมูลในเครื่องตามเดิม

ครั้งแรกที่เปิดเดโม ระบบโหลดข้อมูลผู้ป่วยที่กำหนดไว้ 24 รายจาก PhysioNet
(โรงพยาบาล A 12 รายและ B 12 ราย) และเทียบ SHA256 กับ web_demo_sources.json ก่อนใช้งาน
รองรับการแสดง 4, 8, 12 และ 20 เตียงตาม session และมีผู้ป่วยสำรองสำหรับรับใหม่
ข้อมูลที่โหลดเก็บในเครื่องโฮสต์ ชุด GitHub มีเฉพาะรายการไฟล์และ hash
การเดโมใช้ข้อมูลกลุ่มเดิมแบบกำหนดรายชื่อ ไม่ใช่ผลประเมินความแม่นยำชุดใหม่

### ตั้งค่าบน Streamlit Community Cloud

1. เข้าสู่ระบบที่ https://share.streamlit.io/ และเชื่อมบัญชี GitHub
2. เลือก Create app และ Deploy from GitHub
3. Repository ใช้ `BEMO-Panu/Ai-Sepsis`
4. Branch ใช้ `main`
5. Main file path ใช้ `streamlit_app.py`
6. ใช้ Python ที่รองรับ requirements-runtime.txt และกด Deploy
7. เปิด URL ที่บริการสร้าง แล้วทดสอบเปิดเดโมก่อนนำลิงก์ไปใส่ใน Resume

Gemini เป็นส่วนเสริม ผู้เข้าชมเปิดเดโมหลักได้ด้วยสรุปตามกฎ
หากตั้ง GEMINI_API_KEY ระดับเซิร์ฟเวอร์ ทุก session อาจใช้โควตาของ key นั้น
สำหรับเว็บสาธารณะ ใช้ช่อง key เฉพาะ session เมื่อจะสาธิต Gemini

แหล่งข้อมูล https://physionet.org/content/challenge-2019/1.0.0/
เอกสารการ deploy https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app
