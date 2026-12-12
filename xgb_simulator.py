"""Admission-scoped hourly replay for the existing frozen XGBoost engine.

Only revealed patient-hours are processed. Reset starts new admissions and
preserves prior audit history. No future predictions are precomputed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time
import uuid

import numpy as np
import pandas as pd

import db
from xgb_engine import FrozenXGBEngine, MODEL_ARM, XGBEngineError
from xgb_explain import explain_patient
from xgb_predictor import THRESHOLD

ROOT = Path(__file__).resolve().parent
DEFAULT_SIM_DB = ROOT / 'simulation_runs' / 'sepsislens-simulator.db'
CONFIG_KEY = 'xgb_sim_config_v1'
STATE_KEY = 'xgb_sim_state_v1'


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def patient_spec(hospital, patient_id, bed, ward='ICU-1'):
    if hospital not in ('A','B'):
        raise ValueError('Replay hospital must be A or B')
    if Path(patient_id).name != patient_id or not patient_id.startswith('p'):
        raise ValueError('Invalid patient ID')
    path = ROOT / f'training_set{hospital}' / f'{patient_id}.psv'
    if not path.is_file():
        raise FileNotFoundError(f'Replay source missing: {path}')
    return dict(patient_id=patient_id, hospital=hospital, bed=str(bed), ward=ward,
                source=str(path), source_sha256=file_sha256(path))


BED_COUNTS = (4, 8, 12, 20)


def demo_patient_specs(bed_count=20):
    """Deterministic eligible PSV selection; balance A/B where available.

    This only reads source data; no dataset, model or split is regenerated.
    Return fewer beds explicitly if the eligible source pool is insufficient.
    """
    from xgb_predictor import FEATURES
    if bed_count not in BED_COUNTS:
        raise ValueError('จำนวนเตียงต้องเป็น 4, 8, 12 หรือ 20')
    pools = {}
    for hospital in ('A', 'B'):
        eligible = []
        for path in sorted((ROOT / f'training_set{hospital}').glob('*.psv')):
            try:
                frame = pd.read_csv(path, sep='|', dtype=np.float64)
                if frame.empty or not set(FEATURES).issubset(frame.columns):
                    continue
                hours = [FrozenXGBEngine.validate_hour(v) for v in frame.ICULOS]
                if hours != sorted(set(hours)) or np.isinf(frame[FEATURES].to_numpy()).any():
                    continue
                eligible.append((hospital, path.stem))
            except (ValueError, OSError, XGBEngineError):
                continue
            if len(eligible) == bed_count:
                break
        pools[hospital] = eligible
    half = bed_count // 2
    chosen = pools['A'][:half] + pools['B'][:half]
    for candidate in pools['A'][half:] + pools['B'][half:]:
        if len(chosen) == bed_count:
            break
        chosen.append(candidate)
    if not chosen:
        raise ValueError('ไม่พบผู้ป่วยที่มีข้อมูลครบตามรูปแบบสำหรับจำลอง')
    return [patient_spec(hospital, pid, f'{i:02d}')
            for i, (hospital, pid) in enumerate(chosen, 1)]


class ReplaySimulator:
    def __init__(self, db_path, specs=None, *, initial_specs_factory=None, enable_news2=False,
                 enable_sirs=None, sirs_for_new_session=False):
        if type(sirs_for_new_session) is not bool:
            raise ValueError('sirs_for_new_session must be bool')
        if enable_sirs is not None and type(enable_sirs) is not bool:
            raise ValueError('enable_sirs must be bool or None')
        if type(enable_news2) is not bool:
            raise ValueError("enable_news2 must be an explicit bool")
        self.enable_news2 = enable_news2  # Opt-in research only; V1.0 defaults off.
        if enable_news2:
            import news2
            import news2_demo
            import news2_store
            self._news2, self._news2_demo, self._news2_store = news2, news2_demo, news2_store
        path=Path(db_path)
        if path.resolve() == Path(db.DEFAULT_DB).resolve():
            raise XGBEngineError('Replay must never use production sepsislens.db')
        path.parent.mkdir(parents=True, exist_ok=True)
        self.engine=FrozenXGBEngine(path)
        self.con=self.engine.con
        try:
            # Resolve/create the initial session under the same write lock,
            # so simultaneous constructors cannot create competing admissions.
            with db.transaction(self.con):
                if self.enable_news2:
                    self._news2_store.migrate(self.con)
                self.con.execute('''CREATE TABLE IF NOT EXISTS simulator_stays (
                    session_id TEXT NOT NULL, patient_id TEXT NOT NULL, admission_id TEXT NOT NULL,
                    ward TEXT NOT NULL, bed TEXT NOT NULL, admitted_clock INTEGER NOT NULL,
                    clock_offset INTEGER NOT NULL DEFAULT 0, discharged_clock INTEGER,
                    PRIMARY KEY(patient_id,admission_id),
                    FOREIGN KEY(patient_id,admission_id) REFERENCES xgb_admissions(patient_id,admission_id))''')
                self.con.execute('''CREATE UNIQUE INDEX IF NOT EXISTS simulator_occupied_bed
                    ON simulator_stays(session_id,ward,bed) WHERE discharged_clock IS NULL''')
                self.con.execute('''CREATE UNIQUE INDEX IF NOT EXISTS simulator_active_patient
                    ON simulator_stays(session_id,patient_id) WHERE discharged_clock IS NULL''')
                saved=db.get_setting(self.con,CONFIG_KEY)
                new_session = saved is None
                if saved is None:
                    if specs is None and initial_specs_factory is not None:
                        specs = initial_specs_factory()
                    if not specs:
                        raise ValueError('A new simulator requires patient specifications')
                    self._validate_specs(specs)
                    self.config=dict(admission_id=uuid.uuid4().hex, patients=specs,
                                     model_fingerprint=self.engine.fingerprint)
                    self._load_sources()
                    self._create_session()
                else:
                    if saved['model_fingerprint'] != self.engine.fingerprint:
                        raise ValueError('Simulator model fingerprint changed')
                    patients = [dict(spec) for spec in saved['patients']]
                    for spec in patients:
                        expected = ROOT / f"training_set{spec['hospital']}" / f"{spec['patient_id']}.psv"
                        previous = Path(spec['source'])
                        if previous.resolve() != expected.resolve():
                            if previous.name != expected.name or previous.parent.name != expected.parent.name:
                                raise ValueError('Replay source must match patient and hospital')
                            if file_sha256(expected) != spec['source_sha256']:
                                raise ValueError(f'Replay source changed: {expected}')
                            spec['source'] = str(expected.resolve())
                    self.config = dict(saved, patients=patients)
                    if specs is not None and specs not in (saved['patients'], patients):
                        raise ValueError('Existing simulator patient configuration differs; use a separate database')
                    self._validate_specs(patients)
                    self._load_sources()
                    if self.config != saved:
                        db.set_setting(self.con, CONFIG_KEY, self.config, actor='simulator-relocation')
                self._seed_stays()
                import sirs_store
                saved_sirs = db.get_setting(self.con, sirs_store.ENABLED_KEY)
                self.enable_sirs = (bool(saved_sirs) or (sirs_for_new_session and new_session)) if enable_sirs is None else enable_sirs
                if self.enable_sirs:
                    sirs_store.migrate(self.con)
                    if not saved_sirs:
                        db.set_setting(self.con, sirs_store.ENABLED_KEY, True, actor='sirs')
                    for spec in self.config['patients']:
                        sirs_store.backfill(self.con, spec['patient_id'], self._admission(spec),
                            self.state['current_hour']-spec.get('clock_offset', 0))
                if self.enable_news2:
                    for admission, cutoff in {(self._admission(s),self.state['current_hour']-s.get('clock_offset',0))
                                               for s in self.config['patients']}:
                        self._news2_store.backfill_revealed(self.con,admission,cutoff)
        except BaseException:
            self.engine.close()
            raise

    @staticmethod
    def _validate_specs(specs):
        ids=[s['patient_id'] for s in specs]
        beds=[(s['ward'],s['bed']) for s in specs]
        if len(set(ids)) != len(ids) or len(set(beds)) != len(beds):
            raise ValueError('Patient IDs and hospital/ward/bed assignments must be unique')
        for s in specs:
            if s['hospital'] not in ('A','B'):
                raise ValueError('Invalid replay hospital')
            expected=ROOT/f"training_set{s['hospital']}"/f"{s['patient_id']}.psv"
            if Path(s['source']).resolve()!=expected.resolve():
                raise ValueError('Replay source must match patient and hospital')

    def _load_sources(self):
        self.sources={}
        for spec in self.config['patients']:
            path=Path(spec['source'])
            if file_sha256(path)!=spec['source_sha256']:
                raise ValueError(f'Replay source changed: {path}')
            frame=pd.read_csv(path,sep='|',dtype=np.float64)
            if frame.empty:
                raise ValueError(f'Empty patient source: {path}')
            hours=[self.engine.validate_hour(v) for v in frame.ICULOS]
            if hours!=sorted(set(hours)):
                raise ValueError(f'Patient source has duplicate or unordered hours: {path}')
            missing=set(self.engine.pred.imputer['feature_columns'])-set(frame.columns)
            if missing:
                raise ValueError(f'Missing patient source features: {missing}')
            # Labels are ground truth and are never passed to the live engine/UI.
            self.sources[spec['patient_id']]=frame.drop(columns=['SepsisLabel'],errors='ignore')

    def _create_session(self):
        with db.transaction(self.con):
            for s in self.config['patients']:
                self.engine.admit_patient(s['patient_id'],s['hospital'],s['ward'],s['bed'],
                                           self.config['admission_id'], preserve_patient_record=True)
            db.set_setting(self.con,CONFIG_KEY,self.config,actor='xgb_simulator')
            db.set_setting(self.con,STATE_KEY,dict(status='ready',current_hour=0),actor='xgb_simulator')
            self._seed_stays()

    def _admission(self, spec):
        return spec.get('admission_id',self.config['admission_id'])

    def _seed_stays(self):
        for s in self.config['patients']:
            self.con.execute('''INSERT OR IGNORE INTO simulator_stays
                (session_id,patient_id,admission_id,ward,bed,admitted_clock,clock_offset)
                VALUES (?,?,?,?,?,?,?)''',(self.config['admission_id'],s['patient_id'],self._admission(s),
                    s['ward'],s['bed'],s.get('admitted_clock',0),s.get('clock_offset',0)))

    def _refresh(self):
        saved=db.get_setting(self.con,CONFIG_KEY)
        changed=saved['patients']!=self.config['patients']
        self.config=saved
        if changed:
            self._load_sources()

    def discharge(self, patient_id, *, admission_id, session_id, actor='simulator-dashboard'):
        """Close exactly the displayed stay, without deleting evidence or moving time."""
        with db.transaction(self.con):
            self._refresh()
            if self.config['admission_id']!=session_id:
                raise ValueError('Session changed; reload before discharge')
            spec=next((s for s in self.config['patients'] if s['patient_id']==patient_id
                       and self._admission(s)==admission_id),None)
            if spec is None:
                raise ValueError('Admission is no longer occupying this bed')
            self.con.execute('''UPDATE simulator_stays SET discharged_clock=?
                WHERE patient_id=? AND admission_id=? AND discharged_clock IS NULL''',
                (self.state['current_hour'],patient_id,admission_id))
            config=dict(self.config,patients=[s for s in self.config['patients'] if s is not spec])
            db.audit(self.con,actor,'simulator_discharge',patient_id,{
                'admission_id':admission_id,'session_id':session_id,'bed':spec['bed'],
                'clock':self.state['current_hour']})
            db.set_setting(self.con,CONFIG_KEY,config,actor=actor)
        self._refresh()

    def admit_to_bed(self, hospital, patient_id, bed, *, session_id, ward='ICU-1'):
        """New UUID and causal replay origin; first source row arrives next tick."""
        with db.transaction(self.con):
            self._refresh()
            if self.config['admission_id']!=session_id:
                raise ValueError('Session changed; reload before admission')
            vacant=self._vacant_beds()
            if not any(s['bed']==str(bed) and s['ward']==ward for s in vacant):
                raise ValueError('Bed is occupied or does not belong to this session')
            if any(s['patient_id']==patient_id for s in self.config['patients']):
                raise ValueError('Patient already occupies a bed')
            spec=patient_spec(hospital,patient_id,str(bed),ward)
            frame=pd.read_csv(spec['source'],sep='|',dtype=np.float64)
            if frame.empty or not set(self.engine.pred.imputer['feature_columns']).issubset(frame):
                raise ValueError('Patient source is not eligible')
            hours=[self.engine.validate_hour(v) for v in frame.ICULOS]
            if hours!=sorted(set(hours)) or np.isinf(frame[self.engine.pred.imputer['feature_columns']].to_numpy()).any():
                raise ValueError('Patient source has invalid measurements/hours')
            clock=self.state['current_hour']
            admission=uuid.uuid4().hex
            spec.update(admission_id=admission,admitted_clock=clock,clock_offset=clock+1-hours[0])
            self.engine.admit_patient(patient_id,hospital,ward,str(bed),admission,preserve_patient_record=True)
            self.con.execute('''INSERT INTO simulator_stays
                (session_id,patient_id,admission_id,ward,bed,admitted_clock,clock_offset)
                VALUES (?,?,?,?,?,?,?)''',(session_id,patient_id,admission,ward,str(bed),clock,spec['clock_offset']))
            db.set_setting(self.con,CONFIG_KEY,dict(self.config,patients=self.config['patients']+[spec]),actor='simulator')
            db.audit(self.con,'simulator','simulator_readmit',patient_id,{
                'admission_id':admission,'session_id':session_id,'bed':str(bed),'clock':clock})
            if self.state['status']=='completed':
                self._set_state(dict(status='paused',current_hour=clock))
        self._refresh()
        return admission

    def _vacant_beds(self):
        vacant=[dict(r) for r in self.con.execute('''SELECT DISTINCT ward,bed FROM simulator_stays
            WHERE session_id=? AND NOT EXISTS (SELECT 1 FROM simulator_stays active
                WHERE active.session_id=simulator_stays.session_id AND active.ward=simulator_stays.ward
                AND active.bed=simulator_stays.bed AND active.discharged_clock IS NULL)
            ORDER BY ward,bed''',(self.config['admission_id'],))]
        occupied={(s['ward'],s['bed']) for s in self.config['patients']}
        for slot in self.config.get('bed_slots',[]):
            if (slot['ward'],slot['bed']) not in occupied and slot not in vacant:
                vacant.append(slot)
        return vacant

    @property
    def state(self):
        return db.get_setting(self.con,STATE_KEY)

    def _set_state(self,state):
        with db.transaction(self.con):
            db.set_setting(self.con,STATE_KEY,state,actor='xgb_simulator')

    def _transition(self, allowed, target):
        with db.transaction(self.con):
            state=self.state
            if state['status'] not in allowed:
                raise ValueError(f"Cannot transition {state['status']} to {target}")
            self._set_state(dict(state,status=target))

    def start(self):
        self._transition(('ready','paused'),'running')

    def pause(self):
        self._transition(('running',),'paused')

    def resume(self):
        self._transition(('paused',),'running')

    def reset(self):
        # Preserve old admissions and audit chain; never delete their evidence.
        previous=self.config
        try:
            with db.transaction(self.con):
                saved=db.get_setting(self.con,CONFIG_KEY)
                slots=saved.get('bed_slots') or [dict(r) for r in self.con.execute(
                    'SELECT DISTINCT ward,bed FROM simulator_stays WHERE session_id=?',(saved['admission_id'],))]
                self.config=dict(saved,admission_id=uuid.uuid4().hex,patients=[
                    {k:v for k,v in s.items() if k not in ('admission_id','admitted_clock','clock_offset')}
                    for s in saved['patients']])
                self._create_session()
                # Vacant physical slots survive reset as vacant stays in the old
                # session; store capacity explicitly for the new session.
                self.config['bed_slots']=slots
                db.set_setting(self.con,CONFIG_KEY,self.config,actor='xgb_simulator')
                self._load_sources()
        except BaseException:
            self.config=previous
            raise

    def step(self):
        # Hold one write lock across all beds and the revealed cursor. Each
        # engine hour remains an atomic savepoint; a failed tick rolls back all
        # beds and the cursor. External pause/reset cannot race its completion.
        with db.transaction(self.con):
            return self._step_locked()

    def _step_locked(self):
        self._refresh()
        state=self.state
        if state['status']!='running':
            raise ValueError('Simulation is not running')
        future=[int(h)+s.get('clock_offset',0) for s in self.config['patients']
                for h in self.sources[s['patient_id']].ICULOS
                if int(h)+s.get('clock_offset',0)>state['current_hour']]
        if not future:
            self._set_state(dict(state,status='completed'))
            return []
        hour=min(future)
        results=[]
        demo_config=self._news2_store.demo_config(self.con,self.config['admission_id']) if self.enable_news2 else None
        for spec in self.config['patients']:
            pid=spec['patient_id']
            admission=self._admission(spec)
            patient_hour=hour-spec.get('clock_offset',0)
            observation=self.sources[pid].loc[lambda f:f.ICULOS.eq(patient_hour)]
            if observation.empty:
                continue
            # A tick may have stopped after committing another bed. Resume that
            # exact tick without duplicate writes; UI is bounded by committed time.
            existing=self.con.execute('''SELECT score_raw FROM scores
                WHERE patient_id=? AND admission_id=? AND arm=? AND iculos=?''',
                (pid,admission,MODEL_ARM,patient_hour)).fetchone()
            if existing is None:
                results.append(self.engine.process_hour(pid,observation,admission))
            if self.enable_sirs:
                import sirs_store
                sirs_store.record(self.con,pid,admission,patient_hour)
            if self.enable_news2:
                if self.con.execute("SELECT 1 FROM news2_assessments WHERE patient_id=? AND admission_id=? AND lane='physionet' AND iculos=?",
                                    (pid,admission,patient_hour)).fetchone() is None:
                    self._news2_store.record_physionet(self.con,pid,admission,patient_hour,observation.iloc[0].to_dict())
                self._news2_store.record_configured_demo(self.con,pid,admission,patient_hour,observation.iloc[0].to_dict(),demo_config)
        remaining=any((self.sources[s['patient_id']].ICULOS+s.get('clock_offset',0)>hour).any()
                      for s in self.config['patients'])
        self._set_state(dict(current_hour=hour,status='running' if remaining else 'completed'))
        return results

    def snapshot(self):
        # Admission and cursor are read from one consistent SQLite snapshot.
        with db.transaction(self.con):
            self._refresh()
            return self._snapshot_locked()

    def _snapshot_locked(self):
        """Dashboard projection; only scores/alerts at committed replay time."""
        state=self.state
        hour=state['current_hour']
        session=self.config['admission_id']
        beds=[]
        for spec in self.config['patients']:
            pid=spec['patient_id']
            admission=self._admission(spec)
            cutoff=hour-spec.get('clock_offset',0)
            scores=pd.read_sql_query('''SELECT iculos,score_raw,calibration_status,
                model_fingerprint FROM scores WHERE patient_id=? AND admission_id=?
                AND arm=? AND iculos<=? ORDER BY iculos''',self.con,
                params=[pid,admission,MODEL_ARM,cutoff])
            alert=self.con.execute('''SELECT * FROM alerts WHERE patient_id=?
                AND admission_id=? AND arm=? AND raised_iculos<=?''',
                (pid,admission,MODEL_ARM,cutoff)).fetchone()
            beds.append(dict(patient_id=pid,hospital=spec['hospital'],ward=spec['ward'],
                             admission_id=admission,revealed_icu_hour=cutoff,
                             bed=spec['bed'],current_icu_hour=None if scores.empty else int(scores.iculos.iloc[-1]),
                             latest_score=None if scores.empty else float(scores.score_raw.iloc[-1]),
                             threshold=THRESHOLD,alert_status=alert['state'] if alert else 'no alert',
                             first_alert_hour=alert['raised_iculos'] if alert else None,
                             alert_id=alert['id'] if alert else None,
                             model_fingerprint=self.engine.fingerprint,
                             calibration_status='uncalibrated',trend=scores.to_dict('records'),
                             sirs=self._sirs_view(pid,admission,cutoff),
                             news2=self._news2_store.view(self.con,pid,admission,cutoff) if self.enable_news2 else None,
                             news2_demo=self._news2_store.view(self.con,pid,admission,cutoff,'synthetic_demo') if self.enable_news2 else None))
        vacant=self._vacant_beds()
        occupied={(b['ward'],b['bed']) for b in beds}
        for slot in self.config.get('bed_slots',[]):
            if (slot['ward'],slot['bed']) not in occupied and slot not in vacant:
                vacant.append(slot)
        return dict(state=state,admission_id=session,beds=beds,vacant_beds=vacant,
                    news2_enabled=self.enable_news2,
                    news2_config=self._news2_store.demo_config(self.con,session) if self.enable_news2 else None)

    def _sirs_view(self, patient_id, admission_id, cutoff):
        if not self.enable_sirs:
            return None
        import sirs_store
        return sirs_store.view(self.con,patient_id,admission_id,cutoff)

    def acknowledge_sirs(self, alert_id, patient_id, admission_id, actor):
        if not self.enable_sirs:
            raise ValueError('SIRS comparison is not enabled')
        import sirs_store
        with db.transaction(self.con):
            bed=next((b for b in self.snapshot()['beds'] if b['patient_id']==patient_id
                      and b['admission_id']==admission_id),None)
            if bed is None:
                raise ValueError('SIRS admission changed')
            sirs_store.acknowledge(self.con,alert_id,patient_id,admission_id,
                                   bed['revealed_icu_hour'],actor)

    def _require_news2_research(self):
        if not self.enable_news2:
            raise ValueError('NEWS2 is deferred; disabled in the V1.0 XGBoost workflow')

    def admission_history(self, patient_id):
        """Recorded stays only; no unrevealed source observations or predictions."""
        with db.transaction(self.con):
            self._refresh()
            if patient_id not in {s['patient_id'] for s in self.config['patients']}:
                raise ValueError('Patient is not in the current simulator session')
            return pd.read_sql_query('''SELECT patient_id,admission_id,session_id,ward,bed,
                admitted_clock,discharged_clock,clock_offset FROM simulator_stays
                WHERE patient_id=? ORDER BY rowid''', self.con, params=[patient_id])

    def configure_news2_demo(self,config,*,admission_id):
        self._require_news2_research()
        with db.transaction(self.con):
            snapshot=self.snapshot()
            if snapshot['admission_id']!=admission_id:
                raise ValueError('NEWS2 admission changed; reload before changing mode')
            cfg=self._news2_store.save_demo_config(self.con,admission_id,config)
            # Only observations at the current visible clock, never old patient
            # hours after discharge or any future rows from the PSV sources.
            hour=snapshot['state']['current_hour']
            for bed in snapshot['beds']:
                patient_hour=bed['revealed_icu_hour']
                if hour>0 and bed['current_icu_hour']==patient_hour:
                    row=self.con.execute('SELECT * FROM observations WHERE patient_id=? AND admission_id=? AND hour_idx=?',
                                         (bed['patient_id'],bed['admission_id'],patient_hour)).fetchone()
                    self._news2_store.record_configured_demo(self.con,bed['patient_id'],bed['admission_id'],patient_hour,dict(row),cfg)
            return cfg

    def record_news2_demo(self,patient_id,inputs,*,admission_id,iculos):
        """Explicit complete or partial synthetic NEWS2-only observations."""
        self._require_news2_research()
        hour=self.engine.validate_hour(iculos)
        with db.transaction(self.con):
            snapshot=self.snapshot()
            bed=next((b for b in snapshot['beds'] if b['patient_id']==patient_id),None)
            if bed is None or bed['admission_id']!=admission_id:
                raise ValueError('NEWS2 admission changed; reload the current patient')
            if bed['current_icu_hour']!=hour or hour>bed['revealed_icu_hour']:
                raise ValueError('Synthetic NEWS2 requires the latest revealed patient hour; reload the view')
            result=self._news2.score_news2(**inputs)
            return self._news2_store.record(self.con,patient_id,admission_id,hour,result,
                                      lane='synthetic_demo',provenance=self._news2_demo.manual_provenance(result))

    def acknowledge_news2(self,alert_id,patient_id,admission_id,actor):
        self._require_news2_research()
        with db.transaction(self.con):
            snapshot=self.snapshot()
            bed=next((b for b in snapshot['beds'] if b['patient_id']==patient_id and b['admission_id']==admission_id),None)
            if bed is None:
                raise ValueError('NEWS2 acknowledgment belongs to another admission/patient')
            return self._news2_store.acknowledge(self.con,alert_id,patient_id,admission_id,
                                          bed['revealed_icu_hour'],actor)

    def alert_history(self, patient_id, *, admission_id=None, upto=None):
        """Only the active admission's alerts at the revealed simulation time."""
        with db.transaction(self.con):
            config = db.get_setting(self.con, CONFIG_KEY)
            if str(patient_id) not in {s['patient_id'] for s in config['patients']}:
                raise ValueError('Patient is not in the current simulator session')
            spec=next(s for s in config['patients'] if s['patient_id']==str(patient_id))
            current_admission=spec.get('admission_id',config['admission_id'])
            selected_admission = admission_id or current_admission
            limit = self.state['current_hour']-spec.get('clock_offset',0)
            if upto is not None:
                requested = 0 if upto == 0 and not isinstance(upto, bool) else self.engine.validate_hour(upto)
                limit = min(limit, requested)
            if selected_admission != current_admission:
                # An admission changed after a view was captured. Never attach
                # the new admission's alerts to that previous patient's view.
                return pd.DataFrame(columns=['raised_iculos','prob','state','ack_at','ack_by'])
            return pd.read_sql_query("""SELECT raised_iculos,prob,state,ack_at,ack_by
                FROM alerts WHERE patient_id=? AND admission_id=? AND arm=?
                AND raised_iculos<=? ORDER BY raised_iculos,id""", self.con,
                params=[str(patient_id), selected_admission, MODEL_ARM, limit])

    def explain(self,patient_id,*,admission_id=None):
        snapshot=self.snapshot()
        bed=next(b for b in snapshot['beds'] if b['patient_id']==patient_id)
        if admission_id is not None and bed['admission_id']!=admission_id:
            raise ValueError('Admission changed; reload before explaining')
        if bed['current_icu_hour'] is None:
            raise ValueError('No revealed score to explain')
        history=self.engine.history(patient_id,bed['admission_id'],bed['current_icu_hour'])
        return explain_patient(self.engine.pred,history)

    def close(self):
        self.engine.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,default=DEFAULT_SIM_DB)
    parser.add_argument('--patient',action='append',help='HOSPITAL:PATIENT_ID:BED (repeatable)')
    parser.add_argument('--beds',type=int,choices=BED_COUNTS,default=20,
                        help='จำนวนเตียงสำหรับ demo ใหม่ หากไม่ได้ระบุ --patient')
    parser.add_argument('--interval',type=float,default=1.0,help='Seconds per simulated ICU hour')
    parser.add_argument('--command',choices=['run','start','pause','resume','reset','status'],default='run')
    args=parser.parse_args()
    if not np.isfinite(args.interval) or args.interval<0:
        parser.error('Interval must be a finite nonnegative number')
    specs=[patient_spec(*item.split(':')) for item in args.patient] if args.patient else None
    sim=ReplaySimulator(args.db,specs,initial_specs_factory=lambda:demo_patient_specs(args.beds))
    try:
        if args.command=='run':
            if sim.state['status'] in ('ready','paused'): sim.start()
            try:
                while sim.state['status']=='running':
                    for result in sim.step(): print(json.dumps(result),flush=True)
                    if sim.state['status']=='running': time.sleep(args.interval)
            except KeyboardInterrupt:
                if sim.state['status']=='running': sim.pause()
                print('Simulation paused; run again to resume.')
        elif args.command!='status':
            getattr(sim,args.command)()
        print(json.dumps(sim.snapshot(),indent=2))
        if not db.verify_audit(sim.con)['ok']:
            raise RuntimeError('Simulator audit chain failed verification')
    finally:
        sim.close()


if __name__=='__main__':
    main()
