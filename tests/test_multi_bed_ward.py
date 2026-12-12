import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import db
import xgb_dashboard
import xgb_simulator
from xgb_dashboard import initialize_dashboard,ward_overview,create_demo_session
from xgb_simulator import ReplaySimulator,demo_patient_specs,patient_spec
from xgb_engine import MODEL_ARM
from conftest import ROOT


@pytest.mark.parametrize('count',[4,8,12,20])
def test_configurable_bed_counts_correct_assignments(tmp_path,count):
    specs=demo_patient_specs(count)
    assert len(specs)==count
    assert len({s['patient_id'] for s in specs})==count
    assert [s['bed'] for s in specs]==[f'{i:02d}' for i in range(1,count+1)]
    assert sum(s['hospital']=='A' for s in specs)==count//2
    assert sum(s['hospital']=='B' for s in specs)==count//2
    sim=initialize_dashboard(tmp_path/'ward.db',count)
    try:
        snapshot=sim.snapshot()
        overview=ward_overview(snapshot)
        assert len(overview)==count
        assert overview['รหัสผู้ป่วย'].tolist()==[s['patient_id'] for s in specs]
        assert overview['โรงพยาบาล'].tolist()==[s['hospital'] for s in specs]
        assert overview['เตียง'].tolist()==[s['bed'] for s in specs]
        assert overview['คะแนนความเสี่ยง XGBoost'].isna().all()
        assert overview['ชั่วโมงแจ้งเตือนครั้งแรก'].isna().all()
        assert sim.con.execute('SELECT COUNT(*) FROM xgb_admissions').fetchone()[0]==count
    finally: sim.close()


def test_twenty_bed_interleaved_parity_and_alert_history(tmp_path,reference,record_property):
    sim=initialize_dashboard(tmp_path/'twenty.db')
    try:
        assert len(sim.config['patients'])==20
        sim.start()
        for hour in range(1,7):
            sim.step()
            snapshot=sim.snapshot()
            assert len(snapshot['beds'])==20
            for bed in snapshot['beds']:
                assert all(r['iculos']<=hour for r in bed['trend'])
                assert bed['first_alert_hour'] is None or bed['first_alert_hour']<=hour
                alerts=sim.alert_history(bed['patient_id'])
                assert len(alerts)<=1
                assert alerts.empty or alerts.raised_iculos.max()<=hour
        maximum=0.0
        for spec in sim.config['patients']:
            raw=pd.read_csv(spec['source'],sep='|',dtype=float)
            raw=raw[raw.ICULOS<=sim.state['current_hour']]
            expected=reference(raw)[1]
            scores=db.latest_scores(sim.con,spec['patient_id'],admission_id=sim.config['admission_id'],arm=MODEL_ARM)
            assert len(scores)==len(raw)
            assert scores.patient_id.eq(spec['patient_id']).all()
            np.testing.assert_array_equal(scores.iculos,raw.ICULOS)
            maximum=max(maximum,float(np.max(np.abs(scores.score_raw.to_numpy()-expected))))
        record_property('twenty_bed_sqlite_max_absolute_difference',maximum)
        assert maximum<=1e-6
        old_id=sim.config['admission_id']
        sim.pause()
        with pytest.raises(ValueError): sim.step()
        sim.resume();sim.step()
        sim.reset()
        assert sim.config['admission_id']!=old_id
        assert sim.state['current_hour']==0
        for bed in sim.snapshot()['beds']:
            assert not bed['trend']
            assert sim.alert_history(bed['patient_id']).empty
        with pytest.raises(ValueError): sim.alert_history('other-patient')
        assert db.verify_audit(sim.con)['ok']
    finally: sim.close()


def test_existing_four_bed_session_not_replaced_by_twenty(tmp_path):
    path=tmp_path/'existing.db'
    sim=initialize_dashboard(path,4)
    sim.start();sim.step();sim.pause()
    before=list(sim.con.iterdump())
    admission=sim.config['admission_id']
    sim.close()
    reopened=initialize_dashboard(path,20)
    try:
        assert len(reopened.config['patients'])==4
        assert reopened.config['admission_id']==admission
        assert list(reopened.con.iterdump())==before
        new_path=create_demo_session(path,20)
        assert new_path!=path
        assert list(reopened.con.iterdump())==before
        new=ReplaySimulator(new_path)
        try: assert len(new.config['patients'])==20
        finally: new.close()
    finally: reopened.close()


def test_eligible_patient_fallback_and_invalid_sources(tmp_path,monkeypatch):
    for hospital,pid in [('A','p000001'),('B','p100001')]:
        folder=tmp_path/f'training_set{hospital}'
        folder.mkdir()
        (folder/f'{pid}.psv').write_bytes((ROOT/f'training_set{hospital}'/f'{pid}.psv').read_bytes())
    (tmp_path/'training_setA/p000000.psv').write_text('ICULOS|HR\n1|80\n')
    monkeypatch.setattr(xgb_simulator,'ROOT',tmp_path)
    specs=demo_patient_specs(20)
    assert len(specs)==2
    assert {s['patient_id'] for s in specs}=={'p000001','p100001'}
    with pytest.raises(ValueError): demo_patient_specs(5)


def test_thai_ward_selection_shows_only_one_patient_chart(tmp_path,monkeypatch):
    path=tmp_path/'ui.db'
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',path)
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=30).run()
    assert not app.exception
    assert app.sidebar.selectbox[0].value==20
    assert len(app.dataframe[0].value)==20
    assert len(app.metric)==4
    assert len(app.get('plotly_chart'))==0
    app.sidebar.checkbox[0].uncheck().run()
    next(b for b in app.button if b.label=='เริ่มจำลอง').click().run()
    for _ in range(6): next(b for b in app.button if b.label=='ชั่วโมงถัดไป').click().run()
    assert len(app.get('plotly_chart'))==2  # XGBoost and SIRS for the selected patient
    from test_dashboard_notifications import select_patient
    hospital_b=app.dataframe[0].value.query('โรงพยาบาล == "B"')['รหัสผู้ป่วย'].iloc[0]
    select_patient(app,path,hospital_b)
    assert not app.exception
    assert any('รายละเอียดผู้ป่วย' in h.value and 'โรงพยาบาล B' in h.value for h in app.subheader)
    assert app.metric[0].value=='6'
    assert len(app.get('plotly_chart'))==2
    assert app.dataframe[0].value['ชั่วโมง ICU ปัจจุบัน'].max()<=6
    assert app.dataframe[0].value['ชั่วโมงแจ้งเตือนครั้งแรก'].dropna().max()<=6
    assert len(app.dataframe[-1].value)==5
    assert any('ชั่วโมง ICU 6' in c.value for c in app.caption)
    # Changing desired size alone must not alter the active session.
    sim=ReplaySimulator(path);old=sim.config['admission_id'];sim.close()
    app.sidebar.selectbox[0].set_value(8).run()
    assert len(app.dataframe[0].value)==20
    sim=ReplaySimulator(path)
    try: assert sim.config['admission_id']==old
    finally: sim.close()
    next(b for b in app.button if b.label=='สร้าง session สาธิตใหม่').click().run()
    assert not app.exception
    assert len(app.dataframe[0].value)==8
    sim=ReplaySimulator(path)
    try: assert sim.config['admission_id']==old
    finally: sim.close()


def test_alert_details_bounded_by_captured_view_and_admission(tmp_path,monkeypatch):
    sim=initialize_dashboard(tmp_path/'bounded.db',4)
    try:
        before=sim.snapshot()
        monkeypatch.setattr(sim.engine.pred,'predict_patient',lambda history,**kw:
                            pd.DataFrame({'ICULOS':history.ICULOS,'score':0.99}))
        sim.start();sim.step()
        assert len(sim.alert_history('p000001'))==1
        assert sim.alert_history('p000001',admission_id=before['admission_id'],upto=0).empty
        sim.reset()
        sim.start();sim.step()
        assert sim.alert_history('p000001',admission_id=before['admission_id'],upto=1).empty
    finally: sim.close()


@pytest.mark.parametrize('count',[4,8,12,20])
def test_cli_bed_count_and_default_twenty(tmp_path,count):
    import subprocess,sys
    path=tmp_path/'cli.db'
    args=[sys.executable,str(ROOT/'xgb_simulator.py'),'--db',str(path),'--command','status']
    if count!=20: args+=['--beds',str(count)]
    result=subprocess.run(args,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr
    view=json.loads(result.stdout)
    assert len(view['beds'])==count
    assert view['state']['current_hour']==0
    assert all(not b['trend'] for b in view['beds'])
