"""Additive NEWS2 storage and independent episode/ack policy.

RCP defines escalation, not software notification deduplication. Local policy:
a complete non-low assessment opens an episode. Same category across hours
updates that episode (including after acknowledgment). A category change closes
it and opens a new episode; LOW closes it; INCOMPLETE never clears it. Synthetic
and PhysioNet lanes never interact. No one-alert-per-admission restriction.
"""
import json
import sqlite3
import db
import news2
import news2_demo
from xgb_engine import FrozenXGBEngine

POLICY = 'news2-category-episode-v1'
LANES = ('physionet','synthetic_demo')


def migrate(con):
    with db.transaction(con):
        con.execute('''CREATE TABLE IF NOT EXISTS news2_schema (version INTEGER PRIMARY KEY CHECK(version=1))''')
        con.execute('''CREATE TABLE IF NOT EXISTS news2_assessments (
            id INTEGER PRIMARY KEY, patient_id TEXT NOT NULL, admission_id TEXT NOT NULL,
            iculos INTEGER NOT NULL CHECK(iculos>0), lane TEXT NOT NULL CHECK(lane IN ('physionet','synthetic_demo')),
            inputs_json TEXT NOT NULL, components_json TEXT NOT NULL, total INTEGER,
            risk_category TEXT NOT NULL, completeness TEXT NOT NULL,
            missing_json TEXT NOT NULL, result_json TEXT NOT NULL, provenance_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(patient_id,admission_id,lane,iculos),
            CHECK((completeness='INCOMPLETE' AND total IS NULL AND risk_category='INCOMPLETE') OR
                  (completeness='COMPLETE' AND total IS NOT NULL AND total>=0)),
            FOREIGN KEY(patient_id,admission_id) REFERENCES xgb_admissions(patient_id,admission_id))''')
        con.execute('''CREATE TABLE IF NOT EXISTS news2_alerts (
            id INTEGER PRIMARY KEY, patient_id TEXT NOT NULL, admission_id TEXT NOT NULL, lane TEXT NOT NULL,
            assessment_id INTEGER NOT NULL REFERENCES news2_assessments(id),
            raised_iculos INTEGER NOT NULL, last_seen_iculos INTEGER NOT NULL,
            risk_category TEXT NOT NULL, state TEXT NOT NULL CHECK(state IN ('active','acknowledged','resolved')),
            resolved_iculos INTEGER, ack_iculos INTEGER, ack_by TEXT, ack_at TEXT, policy TEXT NOT NULL,
            FOREIGN KEY(patient_id,admission_id) REFERENCES xgb_admissions(patient_id,admission_id))''')
        con.execute('''CREATE UNIQUE INDEX IF NOT EXISTS news2_open_episode ON news2_alerts
            (patient_id,admission_id,lane) WHERE state IN ('active','acknowledged')''')
        if con.execute('SELECT 1 FROM news2_schema WHERE version=1').fetchone() is None:
            con.execute('INSERT INTO news2_schema VALUES (1)')
            db.audit(con,'news2','news2_migration',detail={'version':1})


def dumps(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)


def record(con,patient_id,admission_id,hour,result,*,lane,provenance):
    hour=FrozenXGBEngine.validate_hour(hour)
    if lane not in LANES or not isinstance(provenance,dict) or not provenance:
        raise ValueError('NEWS2 requires a separate lane and explicit provenance')
    # Never trust a caller-supplied total/category; reconstruct from saved inputs.
    checked=news2.score_news2(**result['inputs'],scale2_authorized=result['scale2_authorized'])
    if any(result[k]!=checked[k] for k in ('components','total','risk_category','completeness','missing_fields')):
        raise ValueError('NEWS2 result disagrees with scoring inputs')
    with db.transaction(con):
        if con.execute('SELECT 1 FROM xgb_admissions WHERE patient_id=? AND admission_id=?',
                       (patient_id,admission_id)).fetchone() is None:
            raise ValueError('NEWS2 patient admission does not exist')
        if con.execute('SELECT 1 FROM observations WHERE patient_id=? AND admission_id=? AND hour_idx=?',
                       (patient_id,admission_id,hour)).fetchone() is None:
            raise ValueError('NEWS2 requires an existing revealed observation')
        latest=con.execute('SELECT MAX(iculos) FROM news2_assessments WHERE patient_id=? AND admission_id=? AND lane=?',
                           (patient_id,admission_id,lane)).fetchone()[0]
        if latest is not None and hour<=latest:
            raise ValueError('Duplicate or out-of-order NEWS2 patient-hour')
        args=(patient_id,admission_id,hour,lane,dumps(result['inputs']),dumps(result['components']),
              result['total'],result['risk_category'],result['completeness'],dumps(result['missing_fields']),
              dumps(result),dumps(provenance),db.now_iso())
        assessment=con.execute('''INSERT INTO news2_assessments
            (patient_id,admission_id,iculos,lane,inputs_json,components_json,total,risk_category,completeness,
             missing_json,result_json,provenance_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)''',args).lastrowid
        _alert_update(con,patient_id,admission_id,hour,lane,assessment,result)
        db.audit(con,'news2','news2_assessment',target=str(assessment),detail={
            'patient_id':patient_id,'admission_id':admission_id,'iculos':hour,'lane':lane,
            'total':result['total'],'completeness':result['completeness']})
        return assessment


def _alert_update(con,pid,admission,hour,lane,assessment,result):
    if result['completeness']!='COMPLETE': return
    old=con.execute("""SELECT * FROM news2_alerts WHERE patient_id=? AND admission_id=? AND lane=?
        AND state IN ('active','acknowledged')""",(pid,admission,lane)).fetchone()
    category=result['risk_category']
    if old is not None and old['risk_category']==category:
        con.execute('UPDATE news2_alerts SET last_seen_iculos=? WHERE id=?',(hour,old['id']))
        return
    if old is not None:
        con.execute("UPDATE news2_alerts SET state='resolved',resolved_iculos=? WHERE id=?",(hour,old['id']))
        db.audit(con,'news2','news2_resolved',target=str(old['id']),detail={'iculos':hour})
    if category!='LOW':
        aid=con.execute('''INSERT INTO news2_alerts
            (patient_id,admission_id,lane,assessment_id,raised_iculos,last_seen_iculos,risk_category,state,policy)
            VALUES (?,?,?,?,?,?,?,'active',?)''',(pid,admission,lane,assessment,hour,hour,category,POLICY)).lastrowid
        db.audit(con,'news2','news2_alert',target=str(aid),detail={'category':category,'lane':lane,'iculos':hour})


def record_physionet(con,pid,admission,hour,row):
    return record(con,pid,admission,hour,news2.physionet_assessment(row),lane='physionet',
                  provenance={'dataset':'PhysioNet Challenge 2019','kind':'original_observation',
                              'field_map':news2.PHYSIONET_FIELDS,'imputation':'none',
                              'unavailable':['consciousness','supplemental_oxygen','spo2_scale'],
                              'inputs':news2_demo.field_provenance(news2.physionet_assessment(row))})


DEMO_CONFIG_KEY = 'news2_demo_mode_v2:'


def demo_config(con,admission):
    return news2_demo.validate_config(db.get_setting(con,DEMO_CONFIG_KEY+admission,news2_demo.default_config()))


def save_demo_config(con,admission,config):
    cfg=news2_demo.validate_config(config)
    db.set_setting(con,DEMO_CONFIG_KEY+admission,cfg,actor='news2-demo')
    return cfg


def record_configured_demo(con,pid,admission,hour,row,config):
    if config['mode']!='Synthetic Demo' or config['profile']=='manual':return None
    # Immutable per-hour assessments: configuration changes never rewrite an
    # earlier score/episode, including manually entered legacy demo values.
    if con.execute("SELECT 1 FROM news2_assessments WHERE patient_id=? AND admission_id=? AND lane='synthetic_demo' AND iculos=?",(pid,admission,hour)).fetchone():
        return None
    result,provenance=news2_demo.build_assessment(row,config)
    return record(con,pid,admission,hour,result,lane='synthetic_demo',provenance=provenance)


def backfill_revealed(con,admission,cursor):
    rows=con.execute('''SELECT o.* FROM observations o WHERE o.admission_id=? AND o.hour_idx<=?
        AND NOT EXISTS (SELECT 1 FROM news2_assessments n WHERE n.patient_id=o.patient_id
            AND n.admission_id=o.admission_id AND n.iculos=o.hour_idx AND n.lane='physionet')
        ORDER BY o.hour_idx,o.patient_id''',(admission,cursor)).fetchall()
    for row in rows:
        record_physionet(con,row['patient_id'],admission,row['hour_idx'],dict(row))


def view(con,pid,admission,cursor,lane='physionet'):
    row=con.execute('''SELECT * FROM news2_assessments WHERE patient_id=? AND admission_id=?
        AND lane=? AND iculos<=? ORDER BY iculos DESC LIMIT 1''',(pid,admission,lane,cursor)).fetchone()
    if row is None:
        if lane=='synthetic_demo': return None
        return dict(news2.score_news2(),iculos=None,lane=lane,provenance={'kind':'no_revealed_observation'},
                    alert_state='none',alert_id=None,alert_history=[])
    result=json.loads(row['result_json'])
    alerts=con.execute('''SELECT * FROM news2_alerts WHERE patient_id=? AND admission_id=? AND lane=?
        AND raised_iculos<=? ORDER BY raised_iculos,id''',(pid,admission,lane,cursor)).fetchall()
    history=[]
    for alert in alerts:
        a=dict(alert)
        # Historical projections never expose a later ack or resolution.
        resolved=a['resolved_iculos'] is not None and a['resolved_iculos']<=cursor
        acked=a['ack_iculos'] is not None and a['ack_iculos']<=cursor
        a['state']='resolved' if resolved else 'acknowledged' if acked else 'active'
        if not resolved: a['resolved_iculos']=None
        if not acked:
            for key in ('ack_iculos','ack_by','ack_at'): a[key]=None
        # Use an actual assessment hour, never invent an observation at cursor
        # when the next repeated assessment was recorded after that cursor.
        end=min(cursor,(alert['resolved_iculos']-1) if alert['resolved_iculos'] is not None else cursor)
        visible_last=con.execute('''SELECT MAX(iculos) FROM news2_assessments
            WHERE patient_id=? AND admission_id=? AND lane=? AND completeness='COMPLETE'
            AND risk_category=? AND iculos>=? AND iculos<=?''',
            (pid,admission,lane,a['risk_category'],a['raised_iculos'],end)).fetchone()[0]
        a['last_seen_iculos']=visible_last if visible_last is not None else a['raised_iculos']
        history.append(a)
    current=next((a for a in reversed(history) if a['state']!='resolved'),None)
    trend = [dict(iculos=r['iculos'],total=r['total'],risk_category=r['risk_category'],
                  completeness=r['completeness'],provenance=json.loads(r['provenance_json']))
             for r in con.execute('''SELECT iculos,total,risk_category,completeness,provenance_json
                 FROM news2_assessments WHERE patient_id=? AND admission_id=? AND lane=?
                 AND iculos<=? ORDER BY iculos''',(pid,admission,lane,cursor))]
    return dict(result,iculos=row['iculos'],lane=lane,provenance=json.loads(row['provenance_json']),trend=trend,
                alert_state=current['state'] if current else 'none',alert_id=current['id'] if current else None,
                alert_history=history)


def acknowledge(con,alert_id,pid,admission,cursor,actor):
    if not actor or not isinstance(actor,str): raise ValueError('NEWS2 acknowledgment requires actor')
    with db.transaction(con):
        row=con.execute('''SELECT * FROM news2_alerts WHERE id=? AND patient_id=? AND admission_id=?
            AND raised_iculos<=?''',(alert_id,pid,admission,cursor)).fetchone()
        if row is None: raise ValueError('NEWS2 alert not visible in this patient/admission')
        if row['state']!='active': return False
        con.execute("UPDATE news2_alerts SET state='acknowledged',ack_iculos=?,ack_by=?,ack_at=? WHERE id=?",
                    (cursor,actor,db.now_iso(),alert_id))
        db.audit(con,actor,'news2_acknowledged',target=str(alert_id),detail={'iculos':cursor})
        return True
