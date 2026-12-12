from decimal import Decimal
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pytest

import db
from xgb_engine import FrozenXGBEngine, XGBEngineError, MODEL_ARM
from xgb_simulator import ReplaySimulator, patient_spec, CONFIG_KEY, STATE_KEY


def test_p0_repeated_hours_admission_and_arm_scope(engine,patients):
    raw=patients[0][2].iloc[:2]
    for admission,hr in [('one',99),('two',155)]:
        engine.admit_patient('p',admission_id=admission)
        data=raw.copy()
        data['HR']=hr
        for i in range(2): engine.process_hour('p',data.iloc[i:i+1],admission_id=admission)
    with pytest.raises(db.DbError,match='Multiple admissions'): db.load_history(engine.con,'p')
    with pytest.raises(db.DbError,match='Multiple admissions'): db.latest_scores(engine.con,'p')
    for admission,hr in [('one',99),('two',155)]:
        history=db.load_history(engine.con,'p',admission_id=admission)
        assert history.ICULOS.tolist()==[1,2]
        assert history.HR.tolist()==[hr,hr]
        scores=db.latest_scores(engine.con,'p',admission_id=admission,arm=MODEL_ARM)
        assert scores.admission_id.eq(admission).all()
        assert scores.arm.eq(MODEL_ARM).all()
        assert scores.patient_id.eq('p').all()
        assert len(db.latest_scores(engine.con,'p',1,admission_id=admission,arm=MODEL_ARM))==1
    engine.con.execute('''INSERT INTO scores
        (patient_id,admission_id,iculos,computed_at,arm,score_raw,p_calibrated,threshold,budget,alerting,model_fingerprint)
        VALUES ('p','one',1,'now','ensemble',0.123,0.1,0.5,0,0,'ensemble')''')
    with pytest.raises(db.DbError,match='Multiple model arms'):
        db.latest_scores(engine.con,'p',admission_id='one')
    assert db.latest_scores(engine.con,'p',admission_id='one',arm='ensemble').score_raw.tolist()==[0.123]
    assert len(db.latest_scores(engine.con,'p',admission_id='one',arm=MODEL_ARM))==2
    assert db.latest_scores(engine.con,'p',admission_id='unknown',arm=MODEL_ARM).empty


def test_p0_original_ensemble_database_api(tmp_path,patients):
    con=db.connect(str(tmp_path/'legacy.db'))
    db.upsert_patient(con,'old','A')
    db.insert_observations(con,'old',patients[0][2].iloc[:2])
    db.insert_scores(con,'old','ensemble',[1,2],[.3,.4],[.2,.3],[0,0],.5,0,'old')
    assert len(db.load_history(con,'old',1))==1
    assert len(db.latest_scores(con,'old',1))==1
    assert len(db.load_history(con,'old',admission_id='legacy'))==2
    assert len(db.latest_scores(con,'old',admission_id='legacy',arm='ensemble'))==2
    with pytest.raises(db.DbError): db.load_history(con,'old',admission_id='not-legacy')
    con.close()


@pytest.mark.parametrize('stage',['second_admission','configuration','state'])
def test_p1_session_atomic_failure_and_retry(tmp_path,monkeypatch,stage):
    path=tmp_path/'session.db'
    specs=[patient_spec('A','p000001','01'),patient_spec('B','p100001','02')]
    admit=FrozenXGBEngine.admit_patient
    setting=db.set_setting
    with monkeypatch.context() as patch:
        if stage=='second_admission':
            def fail(self,pid,*a,**kw):
                if pid=='p100001': raise RuntimeError('injected')
                return admit(self,pid,*a,**kw)
            patch.setattr(FrozenXGBEngine,'admit_patient',fail)
        else:
            key=CONFIG_KEY if stage=='configuration' else STATE_KEY
            def fail(con,k,*a,**kw):
                if k==key: raise RuntimeError('injected')
                return setting(con,k,*a,**kw)
            patch.setattr(db,'set_setting',fail)
        with pytest.raises(RuntimeError): ReplaySimulator(path,specs)
    con=db.connect(str(path))
    for table in ['patients','xgb_admissions','settings','audit_log']:
        assert con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]==0
    con.close()
    sim=ReplaySimulator(path,specs)
    try:
        assert sim.con.execute('SELECT COUNT(*) FROM xgb_admissions').fetchone()[0]==2
        assert sim.state['status']=='ready'
        assert db.verify_audit(sim.con)['ok']
        sim.start();sim.step()
        assert sim.state['current_hour']==1
    finally: sim.close()


@pytest.mark.parametrize('bad', ['1.0000000000000001','0.99999999999999999999',
    Decimal('2.0000000000000000001'),'1e-100000','1_0',' 1 ','','1/1','NaN','Infinity',
    np.bool_(True),True,False,complex(1,0),float('nan'),float('inf'),Decimal('NaN'),
    Decimal('Infinity'), '9007199254740991.1','9007199254740992','1e100000',None])
def test_p2_exact_invalid_hours(bad):
    with pytest.raises(XGBEngineError): FrozenXGBEngine.validate_hour(bad)


@pytest.mark.parametrize('value,expected',[(1,1),(1.0,1),('1.000',1),('1e2',100),
    (Decimal('54.000'),54),('+2',2),(np.int64(3),3),('9007199254740991',2**53-1)])
def test_p2_exact_valid_hours(value,expected):
    assert FrozenXGBEngine.validate_hour(value)==expected


class FaultConnection:
    """Delegate to actual SQLite; inject a chosen SQL execution failure."""
    def __init__(self,con,fail): self.con=con;self.fail=fail;self.fired=False
    def __getattr__(self,name): return getattr(self.con,name)
    def execute(self,sql,*a,**kw):
        if not self.fired and self.fail(sql):
            self.fired=True
            raise sqlite3.OperationalError('injected SQL failure')
        return self.con.execute(sql,*a,**kw)


@pytest.mark.parametrize('stage',['DROP TABLE observations','ALTER TABLE scores','CREATE UNIQUE INDEX'])
def test_migration_failure_rolls_back_and_retry(tmp_path,patients,stage):
    con=db.connect(str(tmp_path/'legacy.db'))
    db.upsert_patient(con,'old','A')
    db.insert_observations(con,'old',patients[0][2].iloc[:1])
    db.insert_scores(con,'old','ensemble',[1],[.4],[.3],[0],.5,0,'legacy')
    before=list(con.iterdump())
    fault=FaultConnection(con,lambda sql:sql.startswith(stage))
    with pytest.raises(sqlite3.OperationalError): db.init_xgb_schema(fault)
    assert fault.fired
    assert not con.in_transaction
    assert list(con.iterdump())==before
    db.init_xgb_schema(con)
    assert len(db.load_history(con,'old',admission_id='legacy'))==1
    assert db.latest_scores(con,'old',admission_id='legacy',arm='ensemble').p_calibrated.iloc[0]==.3
    assert db.verify_audit(con)['ok']
    con.close()


def test_engine_commit_failure_rolls_back_and_retry(engine,patients):
    engine.admit_patient('p')
    original=engine.con
    before=list(original.iterdump())
    engine.con=FaultConnection(original,lambda sql:sql=='COMMIT')
    with pytest.raises(sqlite3.OperationalError): engine.process_hour('p',patients[0][2].iloc[:1])
    assert not original.in_transaction
    assert list(original.iterdump())==before
    engine.con=original
    engine.process_hour('p',patients[0][2].iloc[:1])
    assert db.verify_audit(original)['ok']


def test_p3_interleaved_every_persisted_tuple(engine,reference,patients,record_property):
    streams=[]
    expected={}
    for hospital,pid,raw in patients:
        for admission in ['first','second']:
            data=raw.copy()
            if admission=='second':
                data['HR']=data.HR*1.2
                data.loc[data.index[:2],'HR']=np.nan
            engine.admit_patient(pid,hospital,bed=pid,admission_id=admission)
            scores=reference(data)[1]
            for hour,score in zip(data.ICULOS,scores):
                expected[(pid,admission,int(hour))]=float(score)
            streams.append((pid,admission,data))
    for i in range(max(len(f) for _,_,f in streams)):
        for pid,admission,data in reversed(streams):
            if i<len(data): engine.process_hour(pid,data.iloc[i:i+1],admission_id=admission)
    persisted=engine.con.execute('''SELECT patient_id,admission_id,iculos,score_raw
        FROM scores WHERE arm=?''',(MODEL_ARM,)).fetchall()
    actual={tuple(r[:3]):r[3] for r in persisted}
    assert len(persisted)==len(actual)==len(expected)==252
    assert actual.keys()==expected.keys()
    maximum=max(abs(actual[key]-expected[key]) for key in expected)
    record_property('max_interleaved_sqlite_absolute_difference',maximum)
    print(f'P3: 8 patient/admission streams, 252 persisted tuples, max_abs={maximum:.12g}')
    assert maximum<=1e-6
    assert db.verify_audit(engine.con)['ok']


def test_simulator_tick_commit_failure_rolls_back(engine,tmp_path,monkeypatch):
    sim=ReplaySimulator(tmp_path/'tick.db',[patient_spec('A','p000001','01'),patient_spec('B','p100001','02')])
    try:
        sim.start()
        con=sim.con
        before=list(con.iterdump())
        fault=FaultConnection(con,lambda sql:sql=='COMMIT')
        sim.con=sim.engine.con=fault
        with pytest.raises(sqlite3.OperationalError): sim.step()
        assert list(con.iterdump())==before
        assert sim.state['current_hour']==0
        sim.con=sim.engine.con=con
        sim.step()
        assert sim.state['current_hour']==1
        assert db.verify_audit(con)['ok']
    finally: sim.close()


@pytest.mark.parametrize('action',['pause','reset'])
def test_pause_reset_contention(tmp_path,monkeypatch,action):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    path=tmp_path/'contended.db'
    specs=[patient_spec('A','p000001','01'),patient_spec('B','p100001','02')]
    sim=ReplaySimulator(path,specs)
    sim.start()
    admission=sim.config['admission_id']
    sim.close()
    in_tick=Event();release_tick=Event();control_started=Event()
    process=FrozenXGBEngine.process_hour
    def blocked(self,pid,*a,**kw):
        result=process(self,pid,*a,**kw)
        if pid=='p000001':
            in_tick.set()
            assert release_tick.wait(timeout=5)
        return result
    monkeypatch.setattr(FrozenXGBEngine,'process_hour',blocked)
    # Each thread creates/owns its SQLite connection. The controller's schema
    # initialization also waits behind the tick's BEGIN IMMEDIATE write lock.
    def tick():
        replay=ReplaySimulator(path)
        try: replay.step()
        finally: replay.close()
    def control():
        control_started.set()
        replay=ReplaySimulator(path)
        try: getattr(replay,action)()
        finally: replay.close()
    with ThreadPoolExecutor(max_workers=2) as pool:
        tick_future=pool.submit(tick)
        assert in_tick.wait(timeout=5)
        control_future=pool.submit(control)
        assert control_started.wait(timeout=5)
        assert not control_future.done()
        release_tick.set()
        tick_future.result(timeout=10)
        control_future.result(timeout=10)
    final=ReplaySimulator(path)
    try:
        if action=='pause':
            assert final.state=={'status':'paused','current_hour':1}
            assert final.config['admission_id']==admission
            assert all(len(b['trend'])==1 for b in final.snapshot()['beds'])
        else:
            assert final.state=={'status':'ready','current_hour':0}
            assert final.config['admission_id']!=admission
            assert all(not b['trend'] for b in final.snapshot()['beds'])
        assert final.con.execute('SELECT COUNT(*) FROM scores WHERE admission_id=?',(admission,)).fetchone()[0]==2
        assert db.verify_audit(final.con)['ok']
    finally: final.close()


def test_irregular_hour_replay_no_fabricated_future(tmp_path,monkeypatch,patients,reference):
    # Isolated input-reader seam uses real frozen-model inference with gaps.
    raw_a=patients[0][2].iloc[[0,2,5]].copy()
    raw_b=patients[2][2].iloc[[1,3,6]].copy()
    frames={'p000001':raw_a,'p100001':raw_b}
    read=pd.read_csv
    def reader(path,*a,**kw):
        pid=Path(path).stem
        return frames[pid].copy() if pid in frames else read(path,*a,**kw)
    monkeypatch.setattr(pd,'read_csv',reader)
    sim=ReplaySimulator(tmp_path/'gaps.db',[patient_spec('A','p000001','01'),patient_spec('B','p100001','02')])
    try:
        sim.start()
        observed=[]
        while sim.state['status']=='running':
            sim.step()
            view=sim.snapshot()
            observed.append(view['state']['current_hour'])
            for bed in view['beds']:
                assert all(r['iculos']<=view['state']['current_hour'] for r in bed['trend'])
                assert bed['first_alert_hour'] is None or bed['first_alert_hour']<=view['state']['current_hour']
        assert observed==[1,2,3,4,6,7]
        for bed in sim.snapshot()['beds']:
            raw=frames[bed['patient_id']]
            assert [r['iculos'] for r in bed['trend']]==raw.ICULOS.tolist()
            np.testing.assert_allclose([r['score_raw'] for r in bed['trend']],reference(raw)[1],atol=1e-6,rtol=0)
    finally: sim.close()


def test_patient_and_ward_performance_smoke(engine,patients,reference,record_property):
    from time import perf_counter
    # Explicit smoke budgets, not a claim of production capacity or an SLA.
    timings=[]
    for hospital,pid,raw in patients: engine.admit_patient(pid,hospital,bed=pid)
    began=perf_counter()
    for i in range(max(len(f) for _,_,f in patients)):
        for _,pid,raw in patients:
            if i<len(raw):
                start=perf_counter()
                engine.process_hour(pid,raw.iloc[i:i+1])
                timings.append(perf_counter()-start)
    wall=perf_counter()-began
    assert len(timings)==126
    p95=float(np.percentile(timings,95))
    record_property('patient_hour_p95_seconds',p95)
    record_property('four_patient_ward_126_hours_seconds',wall)
    print(f'Performance smoke: 126 updates / 4 beds; p95={p95:.6f}s; ward total={wall:.6f}s')
    assert p95<1.0
    assert wall<15.0


def test_simultaneous_initializers_create_one_session(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    path=tmp_path/'initialize.db'
    # Establish only the original empty schema before concurrent connections.
    con=db.connect(str(path));con.close()
    specs=[patient_spec('A','p000001','01'),patient_spec('B','p100001','02')]
    barrier=Barrier(2)
    def initialize():
        barrier.wait(timeout=5)
        sim=ReplaySimulator(path,specs)
        try: return sim.config['admission_id']
        finally: sim.close()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(lambda _:initialize(),range(2)))
    assert results[0]==results[1]
    sim=ReplaySimulator(path)
    try:
        assert sim.con.execute('SELECT COUNT(*) FROM xgb_admissions').fetchone()[0]==2
        assert sim.state['current_hour']==0
        assert db.verify_audit(sim.con)['ok']
    finally: sim.close()
