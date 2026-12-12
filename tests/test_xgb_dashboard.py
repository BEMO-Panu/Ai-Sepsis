from streamlit.testing.v1 import AppTest

from conftest import ROOT
import xgb_dashboard


def test_dashboard_controls_and_revealed_data(tmp_path,monkeypatch):
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',tmp_path/'dashboard.db')
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=15).run()
    assert not app.exception
    assert not app.error
    assert not app.sidebar.radio  # archived Ensemble is outside V1.0
    app.sidebar.checkbox[0].uncheck().run()
    assert not app.exception
    assert len(app.metric)==4  # one selected patient; ward table covers all beds
    assert len(app.dataframe[0].value)==20
    assert all(app.metric[i].value=='รอข้อมูล' for i in range(0,4,4))
    next(b for b in app.button if b.label=='เริ่มจำลอง').click().run()
    assert not app.exception
    for _ in range(6):
        next_hour=next(b for b in app.button if b.label=='ชั่วโมงถัดไป')
        next_hour.click().run()
        assert not app.exception
        assert not any("หยุดการจำลองเนื่องจากข้อผิดพลาด" in e.value for e in app.error)
    assert app.metric[0].value=='6'
    assert app.metric[3].value=='6'  # p000001 first alert
    assert any('0.629168272018'==m.value for m in app.metric)
    ack=next(b for b in app.button if b.label=='รับทราบการแจ้งเตือน')
    ack.click().run()
    assert not app.exception
    assert any('รับทราบแล้ว' in m.value for m in app.markdown)
    pause=next(b for b in app.button if b.label=='หยุดชั่วคราว')
    pause.click().run()
    assert not app.exception
    assert app.metric[0].value=='6'
    resume=next(b for b in app.button if b.label=='จำลองต่อ')
    resume.click().run()
    next(b for b in app.button if b.label=='ชั่วโมงถัดไป').click().run()
    assert app.metric[0].value=='7'
    next(b for b in app.button if b.label=='เริ่ม admission ใหม่').click().run()
    assert not app.exception
    assert app.metric[0].value=='รอข้อมูล'
    assert app.metric[3].value=='ยังไม่แจ้งเตือน'


def test_legacy_entry_point_is_out_of_scope_and_hidden(tmp_path,monkeypatch):
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',tmp_path/'dashboard.db')
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=15).run()
    assert not app.exception
    assert not app.sidebar.radio and not app.error
    assert any('Legacy Ensemble: OUT OF SCOPE' in c.value for c in app.caption)


def test_dashboard_attribution_uses_revealed_hour_and_failure_is_explicit(tmp_path,monkeypatch):
    import xgb_simulator
    from xgb_explain import XGBExplanationError
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',tmp_path/'dashboard.db')
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=15).run()
    app.sidebar.checkbox[0].uncheck().run()
    next(b for b in app.button if b.label=='เริ่มจำลอง').click().run()
    next(b for b in app.button if b.label=='ชั่วโมงถัดไป').click().run()
    assert not app.exception
    assert any("admission_id" in frame.value.columns for frame in app.dataframe)
    assert len(app.dataframe[-1].value)==5
    assert any('ชั่วโมง ICU 1' in c.value for c in app.caption)
    def fail(*a,**kw): raise XGBExplanationError('TreeSHAP failure')
    monkeypatch.setattr(xgb_simulator,'explain_patient',fail)
    app.run()
    assert not app.exception
    assert all("ฟีเจอร์" not in frame.value.columns for frame in app.dataframe)  # no fabricated attributions
    assert any('ไม่สามารถแสดงคำอธิบายโมเดล: TreeSHAP failure' in w.value for w in app.warning)


def test_p4_timer_only_progression_and_future_visibility(tmp_path,monkeypatch):
    import streamlit as st
    from xgb_simulator import ReplaySimulator
    path=tmp_path/'timer.db'
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',path)
    callbacks=[]
    original_fragment=st.fragment
    def capture_fragment(*a,**kw):
        decorate=original_fragment(*a,**kw)
        def capture(fn):
            
            if fn.__name__ == 'timer_tick':
                callbacks.append(fn)
            return decorate(fn)
        return capture
    monkeypatch.setattr(st,'fragment',capture_fragment)
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=15).run()
    assert not app.exception
    # Automatic remains enabled. Start/full reruns and unrelated UI toggles
    # must not count as timer events.
    next(b for b in app.button if b.label=='เริ่มจำลอง').click().run()
    app.run()
    assert app.metric[0].value=='รอข้อมูล'
    # Invoke the actual registered timer callback as a scheduled fragment event.
    def timer_event():
        callback=callbacks[-1]
        with monkeypatch.context() as patch:
            patch.setattr(st,'rerun',lambda *a,**kw:None)
            callback()
        app.run()
        assert not app.exception
    for hour in range(1,7):
        timer_event()
        assert app.metric[0].value==str(hour)
        if hour<6: assert app.metric[3].value=='ยังไม่แจ้งเตือน'
        with ReplayView(path) as view:
            for bed in view['beds']:
                assert all(r['iculos']<=hour for r in bed['trend'])
                assert bed['first_alert_hour'] is None or bed['first_alert_hour']<=hour
        # Re-rendering attribution does not advance time.
        app.run()
        assert app.metric[0].value==str(hour)
    assert app.metric[3].value=='6'
    next(b for b in app.button if b.label=='รับทราบการแจ้งเตือน').click().run()
    assert app.metric[0].value=='6'
    next(b for b in app.button if b.label=='หยุดชั่วคราว').click().run()
    timer_event()
    assert app.metric[0].value=='6'
    next(b for b in app.button if b.label=='จำลองต่อ').click().run()
    assert app.metric[0].value=='6'
    timer_event()
    assert app.metric[0].value=='7'
    next(b for b in app.button if b.label=='เริ่ม admission ใหม่').click().run()
    timer_event()
    assert app.metric[0].value=='รอข้อมูล'
    next(b for b in app.button if b.label=='เริ่มจำลอง').click().run()
    assert app.metric[0].value=='รอข้อมูล'
    timer_event()
    assert app.metric[0].value=='1'
    assert app.metric[3].value=='ยังไม่แจ้งเตือน'
    app.sidebar.checkbox[0].uncheck().run()
    timer_event()
    assert app.metric[0].value=='1'


class ReplayView:
    def __init__(self,path): self.path=path
    def __enter__(self):
        from xgb_simulator import ReplaySimulator
        self.sim=ReplaySimulator(self.path)
        return self.sim.snapshot()
    def __exit__(self,*args): self.sim.close()
