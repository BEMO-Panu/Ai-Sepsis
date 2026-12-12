# V1.0 Research Demo entry point. Archived Ensemble implementation is preserved below.
import streamlit as st
from xgb_dashboard import render
render()
st.stop()

import os
import json
import glob
import time
import pandas as pd
import streamlit as st
import plotly.express as px
import joblib
from live_monitor import prepare_features, check_clinical_infection_criteria

st.set_page_config(page_title="SepsisLens - Real-time SEWS", layout="wide", page_icon="🏥")

BUFFER_DIR = "./live_buffer"
BUNDLE_PATH = "ensemble_sepsis_bundle.pkl"

@st.cache_resource
def get_bundle():
    return joblib.load(BUNDLE_PATH)

bundle = get_bundle()
xgb_m, lgb_m, rf_m = bundle["xgb"], bundle["lgb"], bundle["rf"]
w_xgb, w_lgb, w_rf = bundle["weights"]
feature_names = bundle["feature_names"]

st.title("🏥 SepsisLens — ระบบเฝ้าระวังภาวะติดเชื้อในกระแสเลือด (ICU Real-Time)")
st.markdown("ระบบติดตามสตรีมข้อมูลสัญญาณชีพผู้ป่วย พร้อมแจ้งเตือนตามเกณฑ์ 3-Tier Escalation Pathway")

# แผงควบคุมด้านบน
top_col1, top_col2, top_col3 = st.columns([2, 1, 1])
auto_refresh = top_col1.checkbox("🔄 เปิดการอัปเดตอัตโนมัติ (Live Refresh ทุก 1 วิ)", value=True)

# อ่านไฟล์ทั้งหมดจาก live_buffer
patient_files = sorted(glob.glob(os.path.join(BUFFER_DIR, "*.jsonl")))

if not patient_files:
    st.info("💡 กำลังรอข้อมูลจากระบบสตรีมเมอร์... (กรุณารัน mock_emr.py เพื่อเริ่มปล่อยข้อมูล)")
    time.sleep(2)
    if auto_refresh:
        st.rerun()
else:
    bed_data = []

    for p_file in patient_files:
        p_id = os.path.basename(p_file).replace(".jsonl", "")
        lines = []
        with open(p_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        lines.append(json.loads(line))
                    except:
                        pass
        if not lines:
            continue

        df_p = pd.DataFrame(lines).sort_values("ICULOS").reset_index(drop=True)
        current_hr = int(df_p['ICULOS'].iloc[-1])

        # คำนวณคะแนนทุกชั่วโมงย้อนหลังเพื่อทำกราฟแนวโน้ม
        X_all = prepare_features(df_p, feature_names)
        p1 = xgb_m.predict_proba(X_all)[:, 1]
        p2 = lgb_m.predict_proba(X_all)[:, 1]
        p3 = rf_m.predict_proba(X_all.fillna(0))[:, 1]
        scores = (w_xgb * p1) + (w_lgb * p2) + (w_rf * p3)
        df_p['Score'] = scores

        live_score = scores[-1]
        recent_scores = scores[-2:] if len(scores) >= 2 else scores

        is_sustained_high = (len(recent_scores) == 2 and all(s >= 0.70 for s in recent_scores))
        is_sustained_mod = (len(recent_scores) == 2 and all(s >= 0.58 for s in recent_scores))
        has_clinical = check_clinical_infection_criteria(df_p)
        latest_map = df_p['MAP'].dropna().iloc[-1] if not df_p['MAP'].dropna().empty else 75.0
        is_hypotensive = (latest_map < 65.0)

        # จัดสถานะการ์ด
        if (is_sustained_high and has_clinical) or (is_sustained_mod and is_hypotensive) or (live_score >= 0.85):
            status = "🔴 วิกฤต Sepsis (แจ้งแพทย์ทันที)"
            card_class = "danger"
        elif is_sustained_mod and has_clinical:
            status = "🟡 เฝ้าระวังระดับสูง (พิจารณาเจาะ Lactate/CBC)"
            card_class = "warning-high"
        elif live_score >= 0.50:
            status = "🟡 เฝ้าระวัง (สัญญาณชีพเริ่มแกว่ง)"
            card_class = "warning"
        else:
            status = "🟢 ปกติ"
            card_class = "normal"

        bed_data.append({
            "p_id": p_id,
            "iculos": current_hr,
            "score": live_score,
            "status": status,
            "card_class": card_class,
            "df_p": df_p
        })

    # สรุปตัวเลขสถิติบน Header
    count_red = sum(1 for b in bed_data if "🔴" in b["status"])
    count_yellow = sum(1 for b in bed_data if "🟡" in b["status"])
    count_green = sum(1 for b in bed_data if "🟢" in b["status"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("จำนวนเตียงทั้งหมด", f"{len(bed_data)} เตียง")
    m2.metric("วิกฤต Sepsis 🔴", f"{count_red} เตียง", delta_color="inverse")
    m3.metric("เฝ้าระวัง 🟡", f"{count_yellow} เตียง")
    m4.metric("ปกติ 🟢", f"{count_green} เตียง")

    st.divider()

    # แสดงผลการ์ดเตียงแบบ Responsive Grid (แถวละ 3 การ์ด)
    cols = st.columns(3)
    for i, b in enumerate(bed_data):
        with cols[i % 3]:
            with st.container(border=True):
                # สีพื้นหัวการ์ด
                if "🔴" in b["status"]:
                    st.error(f"### เตียง {b['p_id']} — {b['status']}")
                elif "🟡" in b["status"]:
                    st.warning(f"### เตียง {b['p_id']} — {b['status']}")
                else:
                    st.success(f"### เตียง {b['p_id']} — {b['status']}")

                c1, c2 = st.columns(2)
                c1.write(f"⏱️ **อยู่ใน ICU:** {b['iculos']} ชม.")
                c2.write(f"🎯 **ความเสี่ยง:** `{b['score']*100:.1f}%`")

                # กราฟแนวโน้มความเสี่ยงย้อนหลัง (Sparkline)
                fig = px.line(
                    b['df_p'], x='ICULOS', y='Score',
                    range_y=[0, 1], height=150,
                    labels={"ICULOS": "ชม.", "Score": "ความเสี่ยง"}
                )
                fig.add_hline(y=0.70, line_dash="dash", line_color="red", annotation_text="เกณฑ์วิกฤต")
                fig.update_layout(margin=dict(l=5, r=5, t=10, b=10), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

                # ดึงสัญญาณชีพล่าสุดมาสรุป
                latest = b['df_p'].iloc[-1]
                v_hr = latest.get('HR', '-')
                v_resp = latest.get('Resp', '-')
                v_map = latest.get('MAP', '-')
                v_temp = latest.get('Temp', '-')
                st.caption(f"HR: **{v_hr}** | Resp: **{v_resp}** | MAP: **{v_map}** | Temp: **{v_temp}**")

    if auto_refresh:
        time.sleep(1.0)
        st.rerun()