"""Independent SIRS records, first-alert events and acknowledgment per admission."""
import json
import db
import sirs

ENABLED_KEY = 'sirs_comparison_enabled_v1'


def migrate(con):
    # execute(), not executescript(): DDL must participate in the caller's transaction.
    con.execute('''CREATE TABLE IF NOT EXISTS sirs_assessments (
        patient_id TEXT NOT NULL, admission_id TEXT NOT NULL, iculos INTEGER NOT NULL,
        policy TEXT NOT NULL, assessment_json TEXT NOT NULL,
        PRIMARY KEY(patient_id,admission_id,iculos),
        FOREIGN KEY(patient_id,admission_id) REFERENCES xgb_admissions(patient_id,admission_id))''')
    con.execute('''CREATE TABLE IF NOT EXISTS sirs_alerts (
        id INTEGER PRIMARY KEY, patient_id TEXT NOT NULL, admission_id TEXT NOT NULL,
        raised_iculos INTEGER NOT NULL, state TEXT NOT NULL DEFAULT 'active',
        ack_by TEXT, ack_at TEXT, policy TEXT NOT NULL,
        UNIQUE(patient_id,admission_id),
        FOREIGN KEY(patient_id,admission_id,raised_iculos)
            REFERENCES sirs_assessments(patient_id,admission_id,iculos))''')


def record(con, patient_id, admission_id, hour):
    """Only score an immutable, already-ingested original observation."""
    existing = con.execute('''SELECT assessment_json FROM sirs_assessments
        WHERE patient_id=? AND admission_id=? AND iculos=?''',
        (patient_id, admission_id, hour)).fetchone()
    if existing:
        return json.loads(existing[0])
    latest = con.execute('''SELECT MAX(iculos) FROM sirs_assessments
        WHERE patient_id=? AND admission_id=?''', (patient_id, admission_id)).fetchone()[0]
    if latest is not None and hour <= latest:
        raise ValueError('SIRS observations must be chronological')
    raw = con.execute('''SELECT * FROM observations
        WHERE patient_id=? AND admission_id=? AND hour_idx=?''',
        (patient_id, admission_id, hour)).fetchone()
    if raw is None:
        raise ValueError('SIRS requires a persisted observation from this admission')
    result = sirs.evaluate(dict(raw))
    con.execute('INSERT INTO sirs_assessments VALUES (?,?,?,?,?)',
                (patient_id, admission_id, hour, sirs.POLICY,
                 json.dumps(result, allow_nan=False, sort_keys=True)))
    db.audit(con, 'sirs', 'sirs_assessment', patient_id,
             dict(admission_id=admission_id, iculos=hour, policy=sirs.POLICY,
                  decision=result['decision'], score_lower=result['score_lower'],
                  score_upper=result['score_upper']))
    if result['decision'] == 'MET':
        exists = con.execute('''SELECT id FROM sirs_alerts
            WHERE patient_id=? AND admission_id=?''', (patient_id, admission_id)).fetchone()
        if not exists:
            cur = con.execute('''INSERT INTO sirs_alerts
                (patient_id,admission_id,raised_iculos,policy) VALUES (?,?,?,?)''',
                (patient_id, admission_id, hour, sirs.POLICY))
            db.audit(con, 'sirs', 'sirs_alert', patient_id,
                     dict(admission_id=admission_id, iculos=hour, alert_id=cur.lastrowid))
    return result


def backfill(con, patient_id, admission_id, cutoff):
    # A session enabled mid-replay only uses its committed revealed history.
    hours = con.execute('''SELECT hour_idx FROM observations o
        WHERE patient_id=? AND admission_id=? AND hour_idx<=?
        AND NOT EXISTS (SELECT 1 FROM sirs_assessments s WHERE s.patient_id=o.patient_id
            AND s.admission_id=o.admission_id AND s.iculos=o.hour_idx)
        ORDER BY hour_idx''', (patient_id, admission_id, cutoff)).fetchall()
    for row in hours:
        record(con, patient_id, admission_id, row[0])


def view(con, patient_id, admission_id, cutoff):
    rows = con.execute('''SELECT iculos,assessment_json FROM sirs_assessments
        WHERE patient_id=? AND admission_id=? AND iculos<=? ORDER BY iculos''',
        (patient_id, admission_id, cutoff)).fetchall()
    history = [dict(iculos=r[0], **json.loads(r[1])) for r in rows]
    alert = con.execute('''SELECT * FROM sirs_alerts WHERE patient_id=?
        AND admission_id=? AND raised_iculos<=?''', (patient_id, admission_id, cutoff)).fetchone()
    return dict(latest=history[-1] if history else None, history=history,
                alert=dict(alert) if alert else None)


def acknowledge(con, alert_id, patient_id, admission_id, cutoff, actor):
    if not isinstance(actor, str) or not actor.strip():
        raise ValueError('SIRS acknowledgment requires an actor')
    row = con.execute('''SELECT * FROM sirs_alerts WHERE id=? AND patient_id=?
        AND admission_id=? AND raised_iculos<=?''',
        (alert_id, patient_id, admission_id, cutoff)).fetchone()
    if row is None:
        raise ValueError('SIRS alert does not belong to this revealed admission')
    if row['state'] == 'active':
        con.execute("UPDATE sirs_alerts SET state='acknowledged',ack_by=?,ack_at=? WHERE id=?",
                    (actor, db.now_iso(), alert_id))
        db.audit(con, 'sirs', 'sirs_acknowledge', patient_id,
                 dict(admission_id=admission_id, alert_id=alert_id, actor=actor))
