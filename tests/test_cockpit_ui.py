"""Semantic regression; viewport fit is verified separately in a real browser."""
from contextlib import closing
import json
from streamlit.testing.v1 import AppTest
from conftest import ROOT
import xgb_dashboard
from xgb_simulator import ReplaySimulator


def test_ward_selection_uses_displayed_patient_ids_and_ignores_invalid_rows(monkeypatch):
    import streamlit as st
    state={'xgb-ward-overview':{'selection':{'rows':[1]}}}
    monkeypatch.setattr(st,'session_state',state)
    xgb_dashboard._select_ward_patient('patient',['p000006','p100001'])
    assert state['patient']=='p100001'
    assert state['xgb-saved:patient']=='p100001'
    state['xgb-ward-overview']['selection']['rows']=[2]
    xgb_dashboard._select_ward_patient('patient',['p000006','p100001'])
    assert state['patient']=='p100001'
    state['xgb-ward-overview']['selection']['rows']=[]
    xgb_dashboard._select_ward_patient('patient',['p000006','p100001'])
    assert state['patient']=='p100001'


def test_ward_order_stays_fixed_during_replay_and_resorts_when_paused():
    import pandas as pd
    frame=pd.DataFrame({'รหัสผู้ป่วย':['p2','p1'],'score':[.9,.1]})
    held,order=xgb_dashboard._stable_ward_order(frame,[('p1',0),('p2',0)],True)
    assert held['รหัสผู้ป่วย'].tolist()==['p1','p2']
    refreshed,order=xgb_dashboard._stable_ward_order(frame,order,False)
    assert refreshed['รหัสผู้ป่วย'].tolist()==['p2','p1']
    vacant=pd.DataFrame({'รหัสผู้ป่วย':['—','—','p1']})
    restored,_=xgb_dashboard._stable_ward_order(vacant,[('p1',0),('—',0),('—',1)],True)
    assert restored['รหัสผู้ป่วย'].tolist()==['p1','—','—']


def click(app,label):
    next(b for b in app.button if b.label==label).click().run()


def test_cockpit_twenty_beds_scores_and_details_do_not_change_clock(tmp_path,monkeypatch):
    path=tmp_path/'cockpit.db'
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',path)
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=30).run()
    app.sidebar.checkbox[0].uncheck().run()
    click(app,'เริ่มจำลอง')
    for _ in range(6):click(app,'ชั่วโมงถัดไป')
    click(app,'หยุดชั่วคราว')
    assert not app.exception
    assert len(app.dataframe[0].value)==20
    assert not any(s.label=='เรียงลำดับ' for s in app.selectbox)
    assert app.dataframe[0].value['เตียง'].tolist()==[f'{n:02d}' for n in range(1,21)]
    assert {'SIRS ≥2','SIRS alert'}.issubset(app.dataframe[0].value.columns)
    assert len(app.metric)==4 and app.metric[0].value=='6'
    assert len(app.get('plotly_chart'))==2
    # Secondary content is a popover, not an expanding document under the cockpit.
    labels=[p.proto.popover.label for p in app.get('popover')]
    assert {'ประวัติ','SHAP'}.issubset(labels)
    assert 'ข้อมูลโมเดล' not in labels
    assert 'SIRS รายละเอียด' not in labels
    assert any('รายละเอียด SIRS' in item.value for item in app.markdown)
    assert all(any(label in item.value for item in app.markdown)
               for label in ('อุณหภูมิ', 'ชีพจร', 'การหายใจ / PaCO₂', 'WBC / bands'))
    assert all(e.label not in {'ข้อมูลโมเดลและ admission','ประวัติ admission ของผู้ป่วย',
                             'คำอธิบาย XGBoost SHAP — รายละเอียดเพิ่มเติม'} for e in app.expander)
    assert any('จัดการเตียง' in e.label for e in app.sidebar.expander)
    with closing(ReplaySimulator(path)) as sim:
        before=list(sim.con.iterdump())
    assert not any(c.label in {'ดูคำอธิบายโมเดล XGBoost SHAP','แสดงกราฟ SIRS'} for c in app.checkbox)
    assert not app.exception
    assert len(app.dataframe[-1].value)==5
    assert set(app.dataframe[-1].value['ฟีเจอร์'])
    with closing(ReplaySimulator(path)) as sim:
        assert sim.state['current_hour']==6
        assert list(sim.con.iterdump())==before
    chart=json.loads(app.get('plotly_chart')[0].proto.spec)
    x=chart['data'][0]['x']
    if isinstance(x,dict):
        import base64
        import numpy as np
        x=np.frombuffer(base64.b64decode(x['bdata']),dtype=x['dtype'])
    assert max(x)<=6
    assert any(s.get('y0')==0.629168272018 for s in chart['layout']['shapes'])
    sirs_chart=json.loads(app.get('plotly_chart')[1].proto.spec)
    assert sirs_chart['data'][0]['name']=='ขอบบนที่เป็นไปได้'


def test_sorting_by_bed_or_score_is_explicit(tmp_path):
    with closing(ReplaySimulator(tmp_path/'sort.db', specs=xgb_dashboard.demo_patient_specs(4))) as sim:
        sim.start()
        for _ in range(3): sim.step()
        snapshot=sim.snapshot()
    by_bed=xgb_dashboard.filtered_ward(snapshot, descending=None)
    assert by_bed['เตียง'].tolist()==['01','02','03','04']
    scores=xgb_dashboard.filtered_ward(snapshot, descending=True)['คะแนนความเสี่ยง XGBoost'].dropna().tolist()
    assert scores==sorted(scores, reverse=True)


def test_cockpit_acknowledgment_remains_independent_and_reset_clears_visible_scores(tmp_path,monkeypatch):
    path=tmp_path/'cockpit-ack.db'
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',path)
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=30).run()
    app.sidebar.checkbox[0].uncheck().run()
    click(app,'เริ่มจำลอง')
    for _ in range(6):click(app,'ชั่วโมงถัดไป')
    click(app,'หยุดชั่วคราว')
    click(app,'รับทราบ SIRS alert')
    with closing(ReplaySimulator(path)) as sim:
        bed=sim.snapshot()['beds'][0]
        assert bed['alert_status']=='active'
        assert bed['sirs']['alert']['state']=='acknowledged'
        assert sim.state['current_hour']==6
    click(app,'รับทราบการแจ้งเตือน')
    click(app,'เริ่ม admission ใหม่')
    assert not app.exception
    assert app.metric[0].value=='รอข้อมูล'
    with closing(ReplaySimulator(path)) as sim:
        assert sim.state['current_hour']==0
        assert all(b['trend']==[] and b['sirs']['history']==[] for b in sim.snapshot()['beds'])
        assert sim.con.execute('SELECT COUNT(*) FROM scores').fetchone()[0]>0
