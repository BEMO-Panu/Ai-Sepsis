import pytest
from streamlit.testing.v1 import AppTest

import db
import xgb_dashboard
from xgb_dashboard import initialize_dashboard
from xgb_simulator import ReplaySimulator, patient_spec, CONFIG_KEY, STATE_KEY
from xgb_engine import FrozenXGBEngine, XGBEngineError
from conftest import ROOT


@pytest.mark.parametrize('existing_file',[False,True])
def test_dashboard_initializes_absent_session(tmp_path,monkeypatch,existing_file):
    path=tmp_path/'startup.db'
    if existing_file:
        con=db.connect(str(path));con.close()
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',path)
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=15).run()
    assert not app.exception
    assert not app.error
    assert len(app.metric)==4
    assert len(app.dataframe[0].value)==20
    sim=ReplaySimulator(path)
    try:
        assert sim.state=={'status':'ready','current_hour':0}
        assert {p['hospital'] for p in sim.config['patients']}=={'A','B'}
        assert sim.con.execute('SELECT COUNT(*) FROM xgb_admissions').fetchone()[0]==20
        assert sim.con.execute('SELECT COUNT(*) FROM scores').fetchone()[0]==0
    finally: sim.close()


def test_startup_preserves_valid_existing_session_and_restart(tmp_path,monkeypatch):
    path=tmp_path/'existing.db'
    sim=ReplaySimulator(path,[patient_spec('B','p100001','custom-bed')])
    sim.start();sim.step();sim.pause()
    original_config=sim.config
    before=list(sim.con.iterdump())
    sim.close()
    def no_defaults(): raise AssertionError('Must not evaluate default patients for existing session')
    monkeypatch.setattr(xgb_dashboard,'default_patient_specs',no_defaults)
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',path)
    for _ in range(2):
        app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=15).run()
        assert not app.exception
        assert not app.error
        assert app.metric[0].value=='1'
        reopened=initialize_dashboard(path)
        try:
            assert reopened.config==original_config
            assert reopened.state=={'status':'paused','current_hour':1}
            assert list(reopened.con.iterdump())==before
        finally: reopened.close()


@pytest.mark.parametrize('failure',['second_admission','configuration','state'])
def test_dashboard_initialization_failure_rolls_back_and_retry(tmp_path,monkeypatch,failure):
    path=tmp_path/'failure.db'
    # Preserve pre-existing patient bytes even when a default replay ID overlaps.
    con=db.connect(str(path))
    db.upsert_patient(con,'p000001','A',ward='legacy-ward',bed='legacy-bed',source='existing')
    before_patients=[tuple(r) for r in con.execute('SELECT * FROM patients')]
    before_audit=[tuple(r) for r in con.execute('SELECT * FROM audit_log')]
    con.close()
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',path)
    original_admit=FrozenXGBEngine.admit_patient
    original_setting=db.set_setting
    with monkeypatch.context() as patch:
        if failure=='second_admission':
            def fail(self,pid,*args,**kw):
                if pid=='p000002': raise RuntimeError('injected startup failure')
                return original_admit(self,pid,*args,**kw)
            patch.setattr(FrozenXGBEngine,'admit_patient',fail)
        else:
            target=CONFIG_KEY if failure=='configuration' else STATE_KEY
            def fail(con,key,*args,**kw):
                if key==target: raise RuntimeError('injected startup failure')
                return original_setting(con,key,*args,**kw)
            patch.setattr(db,'set_setting',fail)
        app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=15).run()
        assert not app.exception
        assert 'injected startup failure' in app.error[0].value
    con=db.connect(str(path))
    assert [tuple(r) for r in con.execute('SELECT * FROM patients')]==before_patients
    assert [tuple(r) for r in con.execute('SELECT * FROM audit_log')]==before_audit
    assert con.execute('SELECT COUNT(*) FROM xgb_admissions').fetchone()[0]==0
    assert db.get_setting(con,CONFIG_KEY) is None
    assert db.get_setting(con,STATE_KEY) is None
    con.close()
    # Retry the same existing file through the actual dashboard, not only API.
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=15).run()
    assert not app.exception
    assert not app.error
    sim=ReplaySimulator(path)
    admission=sim.config['admission_id']
    try:
        assert sim.con.execute("SELECT * FROM patients WHERE patient_id='p000001'").fetchone() is not None
        assert tuple(sim.con.execute("SELECT * FROM patients WHERE patient_id='p000001'").fetchone())==before_patients[0]
        assert sim.con.execute('SELECT COUNT(*) FROM xgb_admissions').fetchone()[0]==20
    finally: sim.close()
    app.run()
    restarted=ReplaySimulator(path)
    try: assert restarted.config['admission_id']==admission
    finally: restarted.close()


def test_startup_existing_patient_hospital_conflict_is_not_overwritten(tmp_path):
    path=tmp_path/'conflict.db'
    con=db.connect(str(path))
    db.upsert_patient(con,'p000001','B',bed='existing',source='legacy')
    before=[tuple(r) for r in con.execute('SELECT * FROM patients')]
    con.close()
    with pytest.raises(XGBEngineError,match='hospital conflicts'):
        initialize_dashboard(path)
    con=db.connect(str(path))
    assert [tuple(r) for r in con.execute('SELECT * FROM patients')]==before
    assert con.execute('SELECT COUNT(*) FROM xgb_admissions').fetchone()[0]==0
    assert db.get_setting(con,CONFIG_KEY) is None
    con.close()


def test_direct_xgb_dashboard_entry_renders(tmp_path,monkeypatch):
    from unittest.mock import patch
    import xgb_simulator
    path=tmp_path/'direct-entry.db'
    # AppTest executes the script as __main__, separate from the imported module.
    monkeypatch.setattr(xgb_simulator,'DEFAULT_SIM_DB',path)
    app=AppTest.from_file(str(ROOT/'xgb_dashboard.py'),default_timeout=15).run()
    assert not app.exception
    assert not app.error
    assert any('SepsisLens' in m.value and 'Research Prototype' in m.value for m in app.markdown)
    assert len(app.metric)==4
    assert len(app.dataframe[0].value)==20
    assert set(app.dataframe[0].value['โรงพยาบาล'])=={'A','B'}
    assert all(app.metric[i].value=='รอข้อมูล' for i in range(0,4,4))
