from contextlib import closing
import numpy as np
import pytest

import db
from xgb_simulator import ReplaySimulator,patient_spec


@pytest.fixture
def simulator(tmp_path):
    sim=ReplaySimulator(tmp_path/'sim.db',[patient_spec('A','p000001','01'),
                                        patient_spec('B','p100001','02')])
    yield sim
    sim.close()


def test_hourly_replay_controls_no_future_and_parity(simulator,reference,patients):
    sim=simulator
    assert sim.state=={'status':'ready','current_hour':0}
    assert all(b['latest_score'] is None and not b['trend'] for b in sim.snapshot()['beds'])
    with pytest.raises(ValueError): sim.step()
    with pytest.raises(ValueError): sim.explain('p000001')
    sim.start()
    for hour in range(1,7):
        sim.step()
        snapshot=sim.snapshot()
        assert snapshot['state']['current_hour']==hour
        for bed in snapshot['beds']:
            assert len(bed['trend'])==hour
            assert max(r['iculos'] for r in bed['trend'])==hour
            if bed['first_alert_hour'] is not None: assert bed['first_alert_hour']<=hour
        if hour<6: assert snapshot['beds'][0]['first_alert_hour'] is None
    assert sim.snapshot()['beds'][0]['first_alert_hour']==6
    before=sim.snapshot()
    sim.pause()
    with pytest.raises(ValueError): sim.step()
    assert sim.snapshot()['beds']==before['beds']
    sim.resume()
    sim.step()
    assert sim.state['current_hour']==7
    explanation=sim.explain('p000001')
    assert explanation['iculos']==7
    while sim.state['status']=='running': sim.step()
    assert sim.state['status']=='completed'
    for bed in sim.snapshot()['beds']:
        raw=next(raw for _,pid,raw in patients if pid==bed['patient_id'])
        expected=reference(raw)[1]
        actual=np.array([r['score_raw'] for r in bed['trend']])
        assert len(actual)==len(raw)
        assert np.max(np.abs(actual-expected))<=1e-6
    assert db.verify_audit(sim.con)['ok']


def test_reset_new_admission_preserves_audit_and_previous_alert(simulator):
    sim=simulator
    sim.start()
    for _ in range(6): sim.step()
    old=sim.config['admission_id']
    old_audit=[tuple(r) for r in sim.con.execute('SELECT * FROM audit_log')]
    sim.reset()
    assert sim.config['admission_id']!=old
    assert sim.state['current_hour']==0
    assert all(b['first_alert_hour'] is None and not b['trend'] for b in sim.snapshot()['beds'])
    assert [tuple(r) for r in sim.con.execute('SELECT * FROM audit_log')][:len(old_audit)]==old_audit
    sim.start()
    for _ in range(6): sim.step()
    assert sim.con.execute("SELECT COUNT(*) FROM alerts WHERE patient_id='p000001'").fetchone()[0]==2
    assert sim.snapshot()['beds'][0]['first_alert_hour']==6
    assert db.verify_audit(sim.con)['ok']


def test_restart_resume_existing_cursor(simulator,tmp_path):
    simulator.start()
    simulator.step()
    simulator.pause()
    other=ReplaySimulator(tmp_path/'sim.db')
    try:
        assert other.state['current_hour']==1
        other.resume()
        other.step()
        assert other.state['current_hour']==2
        assert len(other.snapshot()['beds'][0]['trend'])==2
    finally: other.close()


def test_partial_tick_failure_hides_uncommitted_hour_and_retries(simulator,monkeypatch):
    sim=simulator
    sim.start()
    original=sim.engine.process_hour
    with monkeypatch.context() as patch:
        def fail(pid,*args,**kw):
            if pid=='p100001': raise RuntimeError('bed failed')
            return original(pid,*args,**kw)
        patch.setattr(sim.engine,'process_hour',fail)
        with pytest.raises(RuntimeError): sim.step()
    assert sim.state['current_hour']==0
    assert all(not b['trend'] for b in sim.snapshot()['beds'])
    sim.step()
    assert sim.state['current_hour']==1
    assert sim.con.execute('SELECT COUNT(*) FROM scores').fetchone()[0]==2
    assert db.verify_audit(sim.con)['ok']


def test_duplicate_beds_rejected(tmp_path):
    with pytest.raises(ValueError,match='unique'):
        ReplaySimulator(tmp_path/'bad.db',[patient_spec('A','p000001','01'),patient_spec('A','p000002','01')])


def test_mismatched_patient_source_rejected(tmp_path):
    spec=patient_spec('A','p000001','01')
    spec['source']=patient_spec('A','p000002','02')['source']
    with pytest.raises(ValueError,match='source must match'):
        ReplaySimulator(tmp_path/'bad.db',[spec])


def test_changed_source_fingerprint_rejected(tmp_path):
    spec=patient_spec('A','p000001','01')
    spec['source_sha256']='0'*64
    with pytest.raises(ValueError,match='source changed'):
        ReplaySimulator(tmp_path/'bad.db',[spec])


@pytest.mark.parametrize('changed', [False, True])
def test_existing_session_can_move_only_with_identical_patient_data(tmp_path, monkeypatch, changed):
    import shutil
    import sqlite3
    import xgb_simulator
    path=tmp_path/'portable.db'
    specs=[patient_spec('A','p000001','01'),patient_spec('B','p100001','02')]
    with closing(ReplaySimulator(path,specs)) as sim:
        sim.start()
        for _ in range(6): sim.step()
        sim.pause()
        state=dict(sim.state)
        admissions=[b['admission_id'] for b in sim.snapshot()['beds']]
        scores=sim.con.execute('SELECT * FROM scores ORDER BY id').fetchall()
        original=db.get_setting(sim.con,xgb_simulator.CONFIG_KEY)
    target=tmp_path/'renamed package'
    for spec in specs:
        directory=target/f"training_set{spec['hospital']}"
        directory.mkdir(parents=True)
        shutil.copy2(spec['source'],directory/f"{spec['patient_id']}.psv")
    if changed:
        with (target/'training_setB/p100001.psv').open('a') as stream: stream.write('\n')
    monkeypatch.setattr(xgb_simulator,'ROOT',target)
    if changed:
        with pytest.raises(ValueError,match='source changed'): ReplaySimulator(path)
        con=sqlite3.connect(path);con.row_factory=sqlite3.Row
        assert db.get_setting(con,xgb_simulator.CONFIG_KEY)==original
        con.close()
    else:
        with closing(ReplaySimulator(path)) as sim:
            assert sim.state==state
            assert [b['admission_id'] for b in sim.snapshot()['beds']]==admissions
            assert [tuple(r) for r in sim.con.execute('SELECT * FROM scores ORDER BY id')]==[tuple(r) for r in scores]
            assert db.verify_audit(sim.con)['ok']
            assert all(str(target) in s['source'] for s in sim.config['patients'])


def test_simulator_cli_completes_separate_database(tmp_path):
    import json
    import subprocess
    import sys
    from conftest import ROOT
    path=tmp_path/'cli.db'
    run=subprocess.run([sys.executable,str(ROOT/'xgb_simulator.py'),'--db',str(path),
                        '--interval','0','--patient','A:p000001:01',
                        '--patient','B:p100001:02'],capture_output=True,text=True,timeout=30)
    assert run.returncode==0,run.stderr
    scores=[json.loads(line) for line in run.stdout.splitlines() if line.startswith('{"patient_id"')]
    assert len(scores)==54+24
    assert sum(s['new_alert'] for s in scores if s['patient_id']=='p000001')==1
    assert next(s['iculos'] for s in scores if s['patient_id']=='p000001' and s['new_alert'])==6
    sim=ReplaySimulator(path)
    try:
        assert sim.state['status']=='completed'
        assert db.verify_audit(sim.con)['ok']
    finally: sim.close()


def test_failed_tick_rolls_back_every_bed_and_cursor(simulator,monkeypatch):
    simulator.start()
    before=tuple(simulator.con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]
                 for t in ['observations','scores','alerts','audit_log'])
    original=simulator.engine.process_hour
    def fail(pid,*args,**kw):
        if pid=='p100001': raise RuntimeError('failed second bed')
        return original(pid,*args,**kw)
    monkeypatch.setattr(simulator.engine,'process_hour',fail)
    with pytest.raises(RuntimeError): simulator.step()
    after=tuple(simulator.con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]
                for t in ['observations','scores','alerts','audit_log'])
    assert before==after
    assert simulator.state['current_hour']==0
    assert db.verify_audit(simulator.con)['ok']


def test_stale_controller_follows_new_reset_admission(simulator,tmp_path):
    other=ReplaySimulator(tmp_path/'sim.db')
    try:
        simulator.start()
        simulator.step()
        other.reset()
        assert simulator.snapshot()['admission_id']==other.config['admission_id']
        assert not simulator.snapshot()['beds'][0]['trend']
        other.start()
        simulator.step()
        assert len(other.snapshot()['beds'][0]['trend'])==1
    finally: other.close()
