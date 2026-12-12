"""Presentation only. SIRS never changes the XGBoost score or alert."""
from contextlib import closing
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DECISIONS = {'MET': 'เข้าเกณฑ์ ≥2 ข้อ', 'NOT_MET': 'ไม่เข้าเกณฑ์ ≥2 ข้อ',
             'UNKNOWN': 'ข้อมูลไม่พอตัดสิน'}
COMPONENTS = {'temperature': 'อุณหภูมิ', 'heart_rate': 'ชีพจร',
              'respiration': 'การหายใจ / PaCO₂', 'leukocytes': 'WBC / bands'}


def assessment_label(data):
    if data is None:
        return 'ยังไม่เปิด SIRS'
    latest = data['latest'] if data else None
    return 'รอข้อมูล' if latest is None else DECISIONS[latest['decision']]


def acknowledge(database, patient_id, admission_id, alert_id):
    from xgb_simulator import ReplaySimulator
    with closing(ReplaySimulator(database)) as sim:
        sim.acknowledge_sirs(alert_id,patient_id,admission_id,'dashboard')


def render_patient(database, bed):
    data=bed.get('sirs')
    if data is None:
        st.info('session เดิมยังไม่เปิด SIRS ใช้ปุ่มเปิดการเปรียบเทียบในแถบด้านข้าง โดยไม่ reset ผู้ป่วย')
        return
    if data['latest'] is None:
        st.info('SIRS รอข้อมูลชั่วโมงแรก')
        return
    latest=data['latest']
    st.write(f"**รายละเอียด SIRS** · {assessment_label(data)} · ICU {latest['iculos']}")
    score = str(latest['total']) if latest['total'] is not None else f"{latest['score_lower']}–{latest['score_upper']} (ช่วงคะแนน ไม่ครบ)"
    st.caption(f'คะแนน SIRS: {score} / 4 · ข้อมูลขาดไม่ได้หมายถึงค่าปกติ')
    values=latest['values']
    def shown(name, unit=''):
        value=values.get(name)
        return 'ไม่มีข้อมูล' if value is None else f'{value:g}{unit}'
    measurements = {
        'temperature': f"{shown('Temp',' °C')}",
        'heart_rate': f"{shown('HR', ' /นาที')}",
        'respiration': f"Resp {shown('Resp', ' /นาที')} · PaCO₂ {shown('PaCO2', ' mmHg')}",
        'leukocytes': f"WBC {shown('WBC', ' ×10³/µL')} · Bands {shown('Bands','%')}",
    }
    for column, name in zip(st.columns(4), ('temperature','heart_rate','respiration','leukocytes')):
        result=latest['components'].get(name)
        label='เข้าเกณฑ์' if result == 1 else 'ไม่เข้าเกณฑ์' if result == 0 else 'ข้อมูลไม่พอ'
        column.markdown(f"**{COMPONENTS[name]}**  \n{label}")
        column.caption(measurements[name])
    alert=data['alert']
    if alert:
        state, action=st.columns([1.5,1])
        state.write(f"SIRS alert: {'กำลังแจ้งเตือน' if alert['state']=='active' else 'รับทราบแล้ว'} · ครั้งแรก ICU {alert['raised_iculos']}")
        if alert['state']=='active':
            action.button('รับทราบ SIRS alert',key=f"sirs-ack-{alert['id']}",
                      on_click=acknowledge,args=(database,bed['patient_id'],bed['admission_id'],alert['id']))
    else:
        st.write('SIRS alert: ยังไม่มีการแจ้งเตือนที่ยืนยันได้')
    st.caption('SIRS สะท้อนการอักเสบ ไม่ยืนยัน Sepsis · ใช้ข้อมูล PhysioNet ชั่วโมงเดียว ไม่เติมค่าที่ขาด')


def render_trend(bed):
    data=bed.get('sirs')
    if data and data['history']:
        alert=data['alert']
        history=pd.DataFrame(data['history'])
        fig=go.Figure()
        fig.add_scatter(x=history.iculos,y=history.score_upper,name='ขอบบนที่เป็นไปได้',
                        line=dict(color='#CBD5E1',dash='dot'))
        fig.add_scatter(x=history.iculos,y=history.score_lower,name='จำนวนข้อที่ยืนยันได้',
                        fill='tonexty',line=dict(color='#D97706'))
        fig.add_scatter(x=history.iculos,y=history.total,name='คะแนนครบ',connectgaps=False,mode='lines+markers')
        fig.add_hline(y=2,line_dash='dash')
        if alert:
            fig.add_vline(x=alert['raised_iculos'],line_dash='dot',line_color='#DC2626')
        fig.update_layout(height=210,xaxis_title='ICU hour',yaxis_title='SIRS criteria (0–4)',
                          showlegend=False,yaxis_range=[0,4.2],margin=dict(t=20,b=20),uirevision=bed['admission_id'])
        st.plotly_chart(fig,width='stretch',key='sirs-trend')
        st.caption('SIRS: พื้นที่แรเงา = ช่วงคะแนนเมื่อข้อมูลไม่ครบ')
