from contextlib import closing
from streamlit.testing.v1 import AppTest
from conftest import ROOT
import xgb_dashboard
from xgb_simulator import ReplaySimulator


def button(app,label):
    return next(b for b in app.button if b.label==label)


def select_patient(app, path, patient_id):
    # AppTest does not expose dataframe row clicks; exercise the same
    # selection callback with the displayed row identities.
    import streamlit as st
    from unittest.mock import patch
    with closing(ReplaySimulator(path)) as sim:
        key=f"xgb-patient-{sim.snapshot()['admission_id']}"
    ids=app.dataframe[0].value['รหัสผู้ป่วย'].tolist()
    state={'xgb-ward-overview':{'selection':{'rows':[ids.index(patient_id)]}}}
    with patch.object(st,'session_state',state):
        xgb_dashboard._select_ward_patient(key,ids)
    app.session_state[f'xgb-saved:{key}']=state[f'xgb-saved:{key}']
    app.run()
    return key


def setup_app(tmp_path,monkeypatch):
    path=tmp_path/'notifications.db'
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',path)
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=20).run()
    app.sidebar.checkbox[0].uncheck().run()
    button(app,'เริ่มจำลอง').click().run()
    return app,path


def test_compact_notification_selects_bed_without_advancing_or_acknowledging(tmp_path,monkeypatch):
    app,path=setup_app(tmp_path,monkeypatch)
    app.selectbox(key='ward-hospital').set_value('B').run()
    for _ in range(3): button(app,'ชั่วโมงถัดไป').click().run()
    with closing(ReplaySimulator(path)) as sim:
        snap=sim.snapshot()
        bed=next(b for b in snap['beds'] if b['hospital']=='A' and b['alert_status']=='active')
        before='\n'.join(sim.con.iterdump())
    alert_button=next(b for b in app.button if b.label.startswith(f"เปิดเตียง {bed['bed']} ·"))
    alert_button.click().run()
    assert not app.exception
    key=f"xgb-patient-{snap['admission_id']}"
    assert app.session_state[key]==bed['patient_id']
    assert app.selectbox(key='ward-hospital').value=='B'
    assert any(f"รายละเอียดผู้ป่วย {bed['patient_id']}" in h.value for h in app.subheader)
    assert len(app.get('dialog'))==0
    with closing(ReplaySimulator(path)) as sim:
        assert '\n'.join(sim.con.iterdump())==before
    # User can freely change away from the notification-selected bed.
    select_patient(app,path,'p100002')
    assert app.session_state[key]=='p100002'
    assert any('รายละเอียดผู้ป่วย p100002' in h.value for h in app.subheader)
    assert app.metric[0].value=='3'


def test_all_beds_selectable_despite_filters_and_active_alerts(tmp_path,monkeypatch):
    app,path=setup_app(tmp_path,monkeypatch)
    for _ in range(3): button(app,'ชั่วโมงถัดไป').click().run()
    app.text_input(key='ward-search').set_value('does-not-exist').run()
    assert app.dataframe[0].value.empty
    app.text_input(key='ward-search').set_value('').run()
    assert len(app.dataframe[0].value)==20
    for pid in ['p000006','p100010','p000001']:
        key=select_patient(app,path,pid)
        assert app.session_state[key]==pid
        assert any(f'รายละเอียดผู้ป่วย {pid}' in h.value for h in app.subheader)
        assert not app.exception
        assert len(app.get('dialog'))==0
    select_patient(app,path,'p000006')
    button(app,'รับทราบการแจ้งเตือน').click().run()
    assert not any(b.label.startswith('เปิดเตียง 06 ·') for b in app.button)
    assert app.metric[0].value=='3'


def test_notification_scope_reset_and_switch_database(tmp_path,monkeypatch):
    app,path=setup_app(tmp_path,monkeypatch)
    for _ in range(3): button(app,'ชั่วโมงถัดไป').click().run()
    assert any(b.label.startswith('เปิดเตียง') for b in app.button)
    button(app,'เริ่ม admission ใหม่').click().run()
    assert not any(b.label.startswith('เปิดเตียง') for b in app.button)
    assert app.metric[0].value=='รอข้อมูล'
    app.sidebar.text_input[0].set_value(str(tmp_path/'other.db')).run()
    assert not app.exception
    assert not any(b.label.startswith('เปิดเตียง') for b in app.button)


def test_idle_timer_never_reruns_app_and_navigation_precedes_ward(tmp_path,monkeypatch):
    import streamlit as st
    path=tmp_path/'idle.db'
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',path)
    callbacks=[]
    original=st.fragment
    def capture(*args,**kwargs):
        decorate=original(*args,**kwargs)
        def wrap(fn):
            
            if fn.__name__ == 'timer_tick':
                callbacks.append(fn)
            return decorate(fn)
        return wrap
    monkeypatch.setattr(st,'fragment',capture)
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=20).run()
    reruns=[]
    with monkeypatch.context() as patch:
        patch.setattr(st,'rerun',lambda *a,**kw:reruns.append(True))
        for _ in range(3): callbacks[-1]()
    assert not reruns
    button(app,'เริ่มจำลอง').click().run()
    button(app,'หยุดชั่วคราว').click().run()
    with monkeypatch.context() as patch:
        patch.setattr(st,'rerun',lambda *a,**kw:reruns.append(True))
        callbacks[-1]()
    assert not reruns
    app.selectbox(key='ward-hospital').set_value('B').run()
    assert app.metric[0].value=='รอข้อมูล'
    assert not app.exception


def test_running_timer_never_reruns_app_or_recreates_bed_selector(tmp_path,monkeypatch):
    import streamlit as st
    from functools import wraps
    path=tmp_path/'running-fragments.db'
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',path)
    callbacks=[]
    selector_fragments=[]
    executing=[]
    original_fragment=st.fragment
    original_dataframe=st.dataframe
    def capture(*args,**kwargs):
        decorate=original_fragment(*args,**kwargs)
        def wrap(fn):
            if fn.__name__ == 'timer_tick': callbacks.append(fn)
            @wraps(fn)
            def track(*a,**kw):
                executing.append(fn.__name__)
                try:
                    return fn(*a,**kw)
                finally:
                    executing.pop()
            return decorate(track)
        return wrap
    def observe_selector(*args,**kwargs):
        if kwargs.get('key')=='xgb-ward-overview':
            selector_fragments.append(tuple(executing))
        return original_dataframe(*args,**kwargs)
    monkeypatch.setattr(st,'fragment',capture)
    monkeypatch.setattr(st,'dataframe',observe_selector)
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=20).run()
    button(app,'เริ่มจำลอง').click().run()
    key=select_patient(app,path,'p100002')
    draws=len(selector_fragments)
    def forbid_rerun(*args,**kwargs):
        raise AssertionError('Scheduled tick must never request a whole-page rerun')
    with monkeypatch.context() as patch:
        patch.setattr(st,'rerun',forbid_rerun)
        for _ in range(3): callbacks[-1]()
    with closing(ReplaySimulator(path)) as sim:
        assert sim.state['current_hour']==3
        for bed in sim.snapshot()['beds']:
            assert all(row['iculos']<=3 for row in bed['trend'])
    assert len(selector_fragments)==draws
    assert selector_fragments and all(fragment == ('live_view',) for fragment in selector_fragments)
    app.run()
    assert app.session_state[key]=='p100002'
    assert app.metric[0].value=='3'
    assert not app.exception
    # Explicit controls and filters retain the selection and do not add a tick.
    button(app,'หยุดชั่วคราว').click().run()
    app.selectbox(key='ward-hospital').set_value('A').run()
    assert app.session_state[key]=='p100002'
    button(app,'จำลองต่อ').click().run()
    assert app.session_state[key]=='p100002'
    assert app.selectbox(key='ward-hospital').value=='A'
    assert app.metric[0].value=='3'
