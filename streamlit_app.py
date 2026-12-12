"""Public portfolio entry point with isolated visitor simulation sessions."""
from pathlib import Path
import tempfile

import streamlit as st

from web_demo_data import ensure_demo_sources
from xgb_dashboard import render

st.set_page_config(page_title='SepsisLens — Interactive Demo', layout='wide')


def visitor_database(state):
    if 'web-demo-directory' not in state:
        state['web-demo-directory'] = tempfile.TemporaryDirectory(prefix='sepsislens-visitor-')
    return Path(state['web-demo-directory'].name) / 'simulation.db'


if not st.session_state.get('web-demo-started'):
    st.image(str(Path(__file__).parent / 'assets/branding/sepsislens-logo-v1.png'), width=230)
    st.title('ลองเฝ้าระวังผู้ป่วย ICU ด้วย SepsisLens')
    st.write('สำรวจโปรเจกต์ผ่านการจำลองข้อมูลผู้ป่วยรายชั่วโมง ดูคะแนน XGBoost '
             'เปรียบเทียบ SIRS และตรวจสอบที่มาของคะแนนด้วย SHAP')
    st.caption('Research Prototype — Not for Clinical Use')
    st.info('กดเริ่ม แล้วใช้ “เริ่มจำลอง” หรือ “ชั่วโมงถัดไป” เลือกเตียงจากตารางเพื่อดูรายละเอียด '
            'ข้อมูลเดโมมาจาก PhysioNet Challenge 2019 โรงพยาบาล A และ B')
    if st.button('เปิด Interactive Demo', type='primary'):
        st.session_state['web-demo-started'] = True
        st.rerun()
    st.link_button('ดู Source Code บน GitHub', 'https://github.com/BEMO-Panu/Ai-Sepsis')
else:
    try:
        with st.spinner('กำลังเตรียมข้อมูลเดโมจาก PhysioNet…'):
            ensure_demo_sources()
    except Exception:
        st.error('ยังเตรียมข้อมูลเดโมไม่ได้ กรุณาลองใหม่ ข้อมูลต้องตรง SHA256 ต้นฉบับก่อนเริ่มจำลอง')
        st.button('ลองโหลดข้อมูลอีกครั้ง')
        st.stop()
    render(session_database=visitor_database(st.session_state))
