from contextlib import closing
from copy import deepcopy
from streamlit.testing.v1 import AppTest
from conftest import ROOT
import xgb_dashboard as ui
from xgb_simulator import ReplaySimulator
from test_dashboard_notifications import select_patient


def click(app,label):
    return next(b for b in app.button if b.label==label).click().run()


def start_app(tmp_path,monkeypatch):
    path=tmp_path/'toast.db'
    monkeypatch.setattr(ui,'DEFAULT_SIM_DB',path)
    monkeypatch.setattr(ui,'_toast_now',lambda:100.0)
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=20).run()
    app.sidebar.checkbox[0].uncheck().run()
    click(app,'เริ่มจำลอง')
    for _ in range(3): click(app,'ชั่วโมงถัดไป')
    assert not app.exception
    return app,path


def cards(app,prefix):
    return [b for b in app.button if str(b.key).startswith(prefix)]


def test_toast_limit_expiry_dedup_and_session_scope():
    active=[dict(alert_id=i) for i in range(5)]
    scope=('demo.db','admission1')
    state=ui.update_toasts(None,scope,active,100)
    assert len(state['cards'])==3
    assert {c['id'] for c in state['cards']}=={2,3,4}
    old=deepcopy(state)
    assert len(ui.update_toasts(state,scope,active,107.99)['cards'])==3
    assert state==old  # pure transition, no mutation of a captured view
    expired=ui.update_toasts(state,scope,active,108)
    assert not expired['cards']
    assert not ui.update_toasts(expired,scope,active,109)['cards']
    assert ui.update_toasts(expired,scope,active+[dict(alert_id=5)],110)['cards']==[dict(id=5,expires=118)]
    assert len(ui.update_toasts(expired,('other.db','admission1'),active,110)['cards'])==3
    assert len(ui.update_toasts(expired,('demo.db','admission2'),active,110)['cards'])==3
    assert not ui.update_toasts(state,scope,[],101)['cards']


def test_toast_open_selects_correct_patient_without_clock_or_ack(tmp_path,monkeypatch):
    app,path=start_app(tmp_path,monkeypatch)
    assert 1<=len(cards(app,'toast-open-'))<=3
    target=next(b for b in cards(app,'toast-open-') if 'เตียง 06' in b.label)
    with closing(ReplaySimulator(path)) as sim:
        before='\n'.join(sim.con.iterdump())
    target.click().run()
    assert not app.exception
    assert any('รายละเอียดผู้ป่วย p000006' in h.value for h in app.subheader)
    assert not any('เตียง 06' in b.label for b in cards(app,'toast-open-'))
    assert any(b.label.startswith('เปิดเตียง 06 ·') for b in app.button)
    with closing(ReplaySimulator(path)) as sim:
        assert '\n'.join(sim.con.iterdump())==before
    key=select_patient(app,path,'p100001')
    assert app.session_state[key]=='p100001'


def test_toast_close_auto_expiry_ack_and_reset_leave_inbox_safe(tmp_path,monkeypatch):
    app,path=start_app(tmp_path,monkeypatch)
    close=cards(app,'toast-close-')[0]
    target=close.key.replace('toast-close-','toast-open-',1)
    with closing(ReplaySimulator(path)) as sim:
        before='\n'.join(sim.con.iterdump())
    close.click().run()
    app.run()
    assert target not in [b.key for b in cards(app,'toast-open-')]
    assert any(b.label.startswith('เปิดเตียง') for b in app.button)
    with closing(ReplaySimulator(path)) as sim:
        assert '\n'.join(sim.con.iterdump())==before
    monkeypatch.setattr(ui,'_toast_now',lambda:109.0)
    app.run()
    assert not cards(app,'toast-open-')
    assert any(b.label.startswith('เปิดเตียง') for b in app.button)
    click(app,'เริ่ม admission ใหม่')
    assert not cards(app,'toast-open-')
    assert not any(b.label.startswith('เปิดเตียง') for b in app.button)
    click(app,'เริ่มจำลอง')
    for _ in range(3): click(app,'ชั่วโมงถัดไป')
    assert cards(app,'toast-open-')
    select_patient(app,path,'p000006')
    click(app,'รับทราบการแจ้งเตือน')
    assert not any('เตียง 06' in b.label for b in cards(app,'toast-open-'))
    assert not app.exception


def test_future_alerts_and_previous_database_never_show_cards(tmp_path,monkeypatch):
    app,path=start_app(tmp_path,monkeypatch)
    with closing(ReplaySimulator(path)) as sim:
        snapshot=sim.snapshot()
    assert all(b['first_alert_hour'] is None or b['first_alert_hour']<=3 for b in snapshot['beds'])
    future=deepcopy(snapshot)
    future['beds'][0].update(alert_status='active',alert_id=999999,first_alert_hour=4)
    assert 999999 not in [b['alert_id'] for b in ui.active_alert_beds(future)]
    app.sidebar.text_input[0].set_value(str(tmp_path/'fresh.db')).run()
    assert not cards(app,'toast-open-')
    assert not any(b.label.startswith('เปิดเตียง') for b in app.button)
    assert app.metric[0].value=='รอข้อมูล'
    assert not app.exception


def test_fragment_requests_navigation_after_clicked_card_is_removed(tmp_path,monkeypatch):
    import streamlit as st
    import pytest
    path=tmp_path/'fragment.db'
    monkeypatch.setattr(ui,'DEFAULT_SIM_DB',path)
    panels=[]
    original=st.fragment
    def capture(*a,**kw):
        decorate=original(*a,**kw)
        def wrap(fn):
            if fn.__name__=='notification_panel': panels.append(fn)
            return decorate(fn)
        return wrap
    monkeypatch.setattr(st,'fragment',capture)
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=20).run()
    with closing(ReplaySimulator(path)) as sim:
        scope=ui.notification_scope(path,sim.snapshot())
    # A real fragment rerun (unlike AppTest's full render) cannot rely on
    # drawing the clicked button: its callback already removed that card.
    monkeypatch.setattr(st,'session_state',{'xgb-notification-target':(scope,'p000006')})
    class AppNavigation(Exception): pass
    def request_app(): raise AppNavigation()
    monkeypatch.setattr(st,'rerun',request_app)
    with pytest.raises(AppNavigation): panels[-1]()
