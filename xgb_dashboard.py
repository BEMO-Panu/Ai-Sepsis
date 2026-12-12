"""ภาพรวม ICU ภาษาไทยจากข้อมูลที่เปิดเผยแล้วของ frozen XGBoost."""
from pathlib import Path
import base64
import uuid
import time
from contextlib import closing

import pandas as pd
import plotly.express as px
import streamlit as st

from xgb_simulator import ReplaySimulator, DEFAULT_SIM_DB, demo_patient_specs, BED_COUNTS
from xgb_explain import XGBExplanationError
import db

BRAND_LOGO = Path(__file__).resolve().parent / 'assets' / 'branding' / 'sepsislens-logo-v1.png'

STATUS = {'no alert':'ยังไม่แจ้งเตือน','active':'กำลังแจ้งเตือน',
          'acknowledged':'รับทราบแล้ว','resolved':'ปิดการแจ้งเตือนแล้ว'}
SIM_STATUS = {'ready':'พร้อมเริ่ม','running':'กำลังจำลอง','paused':'หยุดชั่วคราว','completed':'จำลองเสร็จแล้ว'}


FEATURE_THAI = {
    'HR':'อัตราการเต้นหัวใจ', 'O2Sat':'ความอิ่มตัวของออกซิเจน',
    'Temp':'อุณหภูมิร่างกาย', 'SBP':'ความดันซิสโตลิก', 'MAP':'ความดันเฉลี่ย',
    'DBP':'ความดันไดแอสโตลิก', 'Resp':'อัตราการหายใจ',
    'Lactate':'แลคเตท', 'WBC':'จำนวนเม็ดเลือดขาว', 'Platelets':'จำนวนเกล็ดเลือด',
    'Creatinine':'ครีอะตินิน', 'Age':'อายุ', 'ICULOS':'ชั่วโมงที่อยู่ ICU',
}

FEATURE_ENGLISH = {
    'HR': 'Heart rate', 'O2Sat': 'Pulse oximetry oxygen saturation',
    'Temp': 'Body temperature', 'SBP': 'Systolic blood pressure',
    'MAP': 'Mean arterial pressure', 'DBP': 'Diastolic blood pressure',
    'Resp': 'Respiratory rate', 'EtCO2': 'End-tidal carbon dioxide',
    'BaseExcess': 'Base excess', 'HCO3': 'Bicarbonate',
    'FiO2': 'Fraction of inspired oxygen', 'pH': 'Blood pH',
    'PaCO2': 'Arterial partial pressure of carbon dioxide',
    'SaO2': 'Arterial oxygen saturation', 'AST': 'Aspartate aminotransferase',
    'BUN': 'Blood urea nitrogen', 'Alkalinephos': 'Alkaline phosphatase',
    'Calcium': 'Calcium', 'Chloride': 'Chloride', 'Creatinine': 'Creatinine',
    'Bilirubin_direct': 'Direct bilirubin', 'Glucose': 'Glucose',
    'Lactate': 'Lactate', 'Magnesium': 'Magnesium', 'Phosphate': 'Phosphate',
    'Potassium': 'Potassium', 'Bilirubin_total': 'Total bilirubin',
    'TroponinI': 'Troponin I', 'Hct': 'Hematocrit', 'Hgb': 'Hemoglobin',
    'PTT': 'Partial thromboplastin time', 'WBC': 'White blood cell count',
    'Fibrinogen': 'Fibrinogen', 'Platelets': 'Platelet count',
    'Age': 'Age', 'Gender': 'Recorded gender indicator',
    'Unit1': 'MICU admission indicator', 'Unit2': 'SICU admission indicator',
    'HospAdmTime': 'Hospital admission time relative to ICU admission (hours)',
    'ICULOS': 'ICU length of stay (hours)',
}


def filtered_ward(snapshot, search='', hospital='ทั้งหมด', alert='ทั้งหมด', descending=True):
    frame = ward_overview(snapshot)
    if frame.empty:
        return frame.reindex(columns=['เตียง','รหัสผู้ป่วย','โรงพยาบาล','ชั่วโมง ICU ปัจจุบัน',
            'คะแนนความเสี่ยง XGBoost','สถานะแจ้งเตือน','ชั่วโมงแจ้งเตือนครั้งแรก','เทียบเกณฑ์ปัจจุบัน'])
    frame = frame[frame['รหัสผู้ป่วย'].str.contains(search.strip(), case=False, regex=False)]
    if hospital != 'ทั้งหมด':
        frame = frame[frame['โรงพยาบาล'] == hospital]
    if alert != 'ทั้งหมด':
        frame = frame[frame['สถานะแจ้งเตือน'] == alert]
    if descending is None:
        return frame.sort_values('เตียง', kind='stable')
    return frame.sort_values('คะแนนความเสี่ยง XGBoost', ascending=not descending,
                             na_position='last', kind='stable')


def presentation():
    st.markdown("""<style>
    .stApp {background:#F8FAFC;color:#334155;}
    [data-testid="stAppDeployButton"], [data-testid="stMainMenu"] {display:none;}
    [data-testid="stHeaderLogo"] {visibility:hidden;}
    .sepsis-header-logo {position:fixed;top:0.35rem;left:1rem;z-index:1000001;
        width:105px;height:32px;display:flex;align-items:center;pointer-events:none;}
    .sepsis-header-logo img {display:block;width:100%;height:100%;object-fit:contain;}
    .sepsis-header-logo span {color:#0F172A;font-weight:700;font-size:1rem;}
    body:has([data-testid="stSidebar"][aria-expanded="true"]) .sepsis-header-logo {display:none;}
    .st-key-simulation-toolbar {position:fixed;top:0.35rem;left:180px;width:calc(100vw - 196px)!important;z-index:1000000;}
    body:has([data-testid="stSidebar"][aria-expanded="true"]) .st-key-simulation-toolbar {position:static;width:100%!important;}
    .block-container {padding-top:1.7rem;padding-bottom:2rem;max-width:1500px;}
    h1,h2,h3 {color:#0F172A;letter-spacing:-.025em;}
    [data-testid="stSidebar"] {background:#EEF2F8;}
    [data-testid="stSidebarLogo"] {width:200px;height:auto;max-width:100%;max-height:72px;object-fit:contain;}
    .st-key-xgb-brand-header {background:white;border:1px solid #E2E8F0;
        border-radius:16px;padding:12px 20px;margin-bottom:12px;}
    .st-key-xgb-brand-header [data-testid="stImage"] {width:320px;max-width:100%;}
    .st-key-xgb-brand-header [data-testid="stImage"] img {width:100%;max-width:100%;height:auto;}
    .brand-meta {text-align:right;}
    .brand-meta p {color:#475569;margin:8px 0 0;font-size:.85rem;}
    .research {display:inline-block;color:#92400E;background:#FFFBEB;
        border:1px solid #FDE68A;border-radius:6px;padding:6px 10px;font-size:.8rem;}
    .ward-summary {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:12px 0 20px;}
    .ward-card {background:white;border:1px solid #E2E8F0;border-top:3px solid #2563EB;border-radius:12px;padding:14px 18px;}
    .ward-card span {font-size:.85rem;color:#475569;}
    .ward-card strong {display:block;color:#0F172A;font-size:1.8rem;}
    .ward-card.alert {border-top-color:#DC2626;}
    .ward-card.alert strong {color:#DC2626;}
    [data-testid="stMetric"] {background:white;border:1px solid #E2E8F0;border-radius:10px;padding:12px;}
    [data-testid="stMetricValue"] {font-size:clamp(1rem,1.35vw,1.4rem);white-space:normal;overflow-wrap:anywhere;}
    .st-key-xgb-toast-stack {position:fixed;top:4rem;right:1.25rem;width:360px;
        max-width:calc(100vw - 2rem);z-index:9999;pointer-events:none;}
    .st-key-xgb-toast-stack [class*="st-key-xgb-toast-card-"] {
        background:white;border:1px solid #FECACA;border-left:4px solid #DC2626;
        border-radius:12px;padding:12px;box-shadow:0 8px 28px #0F172A26;pointer-events:auto;}
    .st-key-xgb-toast-stack button {text-align:left;white-space:normal;}
    .st-key-xgb-toast-stack [data-testid="stCaptionContainer"] {color:#475569;}
    @media(max-width:750px) {
        .ward-summary {grid-template-columns:repeat(2,minmax(0,1fr));}
        .block-container {padding:1rem;}
        .st-key-xgb-brand-header {padding:12px 16px 24px;}
        .brand-meta {text-align:left;}
    }
    </style>""", unsafe_allow_html=True)
    st.markdown("""<style>
    /* Presentation only: no fixed body height or clipping of clinical content. */
    .block-container {padding:3.5rem 1rem 0.5rem;max-width:1800px;}
    [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] {margin-bottom:0!important;}
    [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {gap:0.25rem;}
    h3 {font-size:1.05rem!important;line-height:1.25!important;margin:0!important;padding:0.15rem 0!important;}
    .st-key-xgb-brand-header {padding:5px 12px;margin-bottom:0;border-radius:8px;}
    .st-key-xgb-brand-header [data-testid="stImage"] {width:120px;}
    .st-key-xgb-brand-header [data-testid="stImage"] img {max-height:34px;object-fit:contain;}
    .brand-meta p {display:none;}
    .research {padding:3px 7px;font-size:0.72rem;}
    .ward-summary {gap:8px;margin:2px 0;}
    .ward-card {padding:3px 9px;border-radius:6px;border-top-width:2px;display:flex;align-items:center;justify-content:space-between;gap:8px;}
    .ward-card span {font-size:0.72rem;}
    .ward-card strong {font-size:1.05rem;}
    [data-testid="stMetric"] {padding:5px 7px;border-radius:6px;}
    [data-testid="stMetricLabel"] p {font-size:0.69rem;}
    [data-testid="stMetricValue"] {font-size:0.9rem;line-height:1.3;}
    [data-testid="stCaptionContainer"] p {font-size:0.73rem;line-height:1.35;margin-bottom:0;}
    [data-testid="stWidgetLabel"] p {font-size:0.76rem;}
    .stButton button, [data-testid="stPopover"] button {min-height:2rem;padding:0.25rem 0.55rem;}
    .stButton button p, [data-testid="stPopover"] button p {font-size:0.76rem;}
    .st-key-cockpit-patient [data-testid="stMarkdownContainer"] p {font-size:0.8rem;margin-bottom:0;}
    .st-key-cockpit-patient [data-testid="stCaptionContainer"] p {font-size:0.8rem;line-height:1.25;}
    .st-key-patient-summary-card {background:#EFF6FF;border:1px solid #93C5FD!important;
        border-left:4px solid #2563EB!important;border-radius:10px;padding:10px 12px!important;}
    .st-key-patient-summary-card [data-testid="stMarkdownContainer"] p {
        font-size:0.92rem;line-height:1.4;color:#0F172A;overflow-wrap:anywhere;}
    .st-key-patient-summary-card [data-testid="stCaptionContainer"] p {
        font-size:0.8rem;line-height:1.35;color:#334155;}
    .st-key-xgb-toast-stack {top:0.2rem;right:8rem;width:min(760px,calc(100vw - 300px));max-width:none;}
    .st-key-xgb-toast-stack [class*="st-key-xgb-toast-card-"] {padding:3px 5px;border-radius:6px;box-shadow:none;}
    .st-key-xgb-toast-stack button {min-height:1.7rem;padding:2px 4px;}
    .st-key-xgb-toast-stack button p {font-size:0.7rem;}
    @media(max-width:900px) {
      .st-key-simulation-toolbar {position:static;width:100%!important;}
      .block-container {padding:4rem 0.7rem 0.7rem;}
      .ward-card {display:block;}
      .research {font-size:0.68rem;}
    }
    </style>""",unsafe_allow_html=True)


def render_branding():
    """Static branding only: no simulator access or clock changes."""
    if BRAND_LOGO.is_file():
        st.logo(str(BRAND_LOGO), size='large')
        encoded = base64.b64encode(BRAND_LOGO.read_bytes()).decode('ascii')
        logo = f'<img src="data:image/png;base64,{encoded}" alt="SepsisLens">'
    else:
        logo = '<span>SepsisLens</span>'
    st.markdown(f'<div class="sepsis-header-logo">{logo}</div>', unsafe_allow_html=True)


def summary_cards(snapshot):
    beds = snapshot['beds']
    values = [('เตียง ICU ทั้งหมด',len(beds)+len(snapshot.get('vacant_beds',[]))),('ผู้ป่วยที่เฝ้าระวัง',len(beds)),
              ('AI ค้างรับทราบ',sum(b['alert_status']=='active' for b in beds)),
              ('ชั่วโมงจำลอง ICU',snapshot['state']['current_hour'])]
    cards = ''.join(f'<div class="ward-card {"alert" if i==2 else ""}"><span>{label}</span><strong>{value}</strong></div>'
                    for i,(label,value) in enumerate(values))
    st.markdown(f'<div class="ward-summary">{cards}</div>',unsafe_allow_html=True)


def notification_scope(database, snapshot):
    return (str(Path(database).resolve()), snapshot['admission_id'])


def _remember_widget(key):
    # Non-widget storage survives a control fragment requesting an app rerun.
    st.session_state[f'xgb-saved:{key}'] = st.session_state[key]


def _open_notification(scope, patient_id):
    st.session_state['xgb-notification-target'] = (scope, patient_id)


def _select_ward_patient(patient_key, patient_ids):
    rows = st.session_state.get('xgb-ward-overview', {}).get('selection', {}).get('rows', [])
    if len(rows) == 1 and 0 <= rows[0] < len(patient_ids) and patient_ids[rows[0]] != '—':
        st.session_state[patient_key] = patient_ids[rows[0]]
        _remember_widget(patient_key)


def _stable_ward_order(frame, previous, running):
    """Keep row identities stationary during replay while values update."""
    counts={}
    current=[]
    for pid in frame['รหัสผู้ป่วย']:
        ordinal=counts.get(pid,0)
        counts[pid]=ordinal+1
        current.append((pid,ordinal))
    if running and previous:
        available=set(current)
        order=[pid for pid in previous if pid in available]
        included=set(order)
        order.extend(pid for pid in current if pid not in included)
        positions={key:index for index,key in enumerate(current)}
        frame=frame.iloc[[positions[key] for key in order]].reset_index(drop=True)
        return frame,order
    return frame,current


TOAST_SECONDS = 8
TOAST_LIMIT = 3


def active_alert_beds(snapshot):
    return [b for b in snapshot['beds']
            if b['alert_status'] == 'active' and b['alert_id'] is not None
            and b['first_alert_hour'] is not None
            and b['first_alert_hour'] <= b.get('revealed_icu_hour',snapshot['state']['current_hour'])]


def update_toasts(previous, scope, active, now):
    """UI-only, session-scoped expiry/deduplication. Never writes alert state."""
    if previous is None or previous['scope'] != scope:
        previous = dict(scope=scope,seen=set(),cards=[])
    ids = {b['alert_id'] for b in active}
    seen = set(previous['seen'])
    cards = [c.copy() for c in previous['cards'] if c['id'] in ids and c['expires'] > now]
    new_ids = [b['alert_id'] for b in active if b['alert_id'] not in seen]
    # Show at most three cards. Extra alerts remain in the bell inbox.
    cards.extend(dict(id=aid,expires=now+TOAST_SECONDS) for aid in new_ids)
    return dict(scope=scope,seen=seen|set(new_ids),cards=cards[-TOAST_LIMIT:])


def _dismiss_toast(scope, alert_id):
    state = st.session_state.get('xgb-toast-state')
    if state is not None and state['scope'] == scope:
        st.session_state['xgb-toast-state'] = dict(state,cards=[c for c in state['cards'] if c['id']!=alert_id])


def _open_toast(scope, bed):
    _dismiss_toast(scope,bed['alert_id'])
    _open_notification(scope,bed['patient_id'])


def _toast_now():
    return time.monotonic()


def render_toasts(database, snapshot):
    scope = notification_scope(database,snapshot)
    active = active_alert_beds(snapshot)
    state = update_toasts(st.session_state.get('xgb-toast-state'),scope,active,_toast_now())
    st.session_state['xgb-toast-state'] = state
    by_id = {b['alert_id']:b for b in active}
    if not state['cards']:
        return
    with st.container(key='xgb-toast-stack',gap='small'):
        columns=st.columns(len(state['cards']),gap='small')
        for column,card in zip(columns,reversed(state['cards'])):
            bed = by_id[card['id']]
            with column, st.container(key=f"xgb-toast-card-{card['id']}"):
                main,close = st.columns([8,1],vertical_alignment='center')
                if main.button(f"เตียง {bed['bed']} · {bed['patient_id']} · ICU {bed['first_alert_hour']}",
                               key=f"toast-open-{scope}-{card['id']}",width='stretch',
                               on_click=_open_toast,args=(scope,bed),help='เปิดข้อมูลเตียงนี้'):
                    st.rerun()  # Intentional navigation only, never a timed refresh.
                close.button('✕',key=f"toast-close-{scope}-{card['id']}",
                             help=f"ปิดแจ้งเตือนเตียง {bed['bed']} (ไม่ใช่รับทราบ alert)",
                             on_click=_dismiss_toast,args=(scope,card['id']))


def render_notifications(database, snapshot):
    """Compact non-modal inbox; never interrupts a bed selection."""
    scope = notification_scope(database, snapshot)
    active = active_alert_beds(snapshot)
    with st.popover(f"🔔 AI แจ้งเตือน ({len(active)})",width='stretch'):
        st.caption('คะแนนโมเดลถึงเกณฑ์ ไม่ใช่การยืนยันการวินิจฉัย sepsis')
        if not active:
            st.caption('ไม่มีการแจ้งเตือนที่รอรับทราบใน admission นี้')
        for bed in active:
            if st.button(f"เปิดเตียง {bed['bed']} · {bed['patient_id']} · ICU {bed['first_alert_hour']}",
                      key=f"notification-list-{scope}-{bed['alert_id']}",on_click=_open_notification,
                      args=(scope,bed['patient_id']),width='stretch'):
                st.rerun()


def default_patient_specs(bed_count=20):
    return demo_patient_specs(bed_count)


def initialize_dashboard(database, bed_count=20):
    # Defaults are evaluated only for an absent session, under its write lock.
    return ReplaySimulator(database, initial_specs_factory=lambda: default_patient_specs(bed_count),
                           sirs_for_new_session=True)


def threshold_status(bed):
    score = bed['latest_score']
    return 'รอข้อมูล' if score is None else 'ถึงหรือเกินเกณฑ์' if score >= bed['threshold'] else 'ต่ำกว่าเกณฑ์'


def ward_overview(snapshot):
    rows=[{
        'เตียง':b['bed'],'รหัสผู้ป่วย':b['patient_id'],'โรงพยาบาล':b['hospital'],
        'ชั่วโมง ICU ปัจจุบัน':b['current_icu_hour'],'คะแนนความเสี่ยง XGBoost':b['latest_score'],
        'สถานะแจ้งเตือน':STATUS[b['alert_status']],'ชั่วโมงแจ้งเตือนครั้งแรก':b['first_alert_hour'],
        'เทียบเกณฑ์ปัจจุบัน':threshold_status(b),
    } for b in snapshot['beds']]
    rows.extend({'เตียง':slot['bed'],'รหัสผู้ป่วย':'—','โรงพยาบาล':'—',
                 'ชั่วโมง ICU ปัจจุบัน':None,'คะแนนความเสี่ยง XGBoost':None,
                 'สถานะแจ้งเตือน':'เตียงว่าง','ชั่วโมงแจ้งเตือนครั้งแรก':None,
                 'เทียบเกณฑ์ปัจจุบัน':'รอผู้ป่วย'} for slot in snapshot.get('vacant_beds',[]))
    return pd.DataFrame(rows)


def create_demo_session(database, bed_count):
    """Explicit new DB; never change/reset the old session's records."""
    path = Path(database)
    target = path.with_name(f'{path.stem}-demo-{bed_count}-{uuid.uuid4().hex}.db')
    sim = initialize_dashboard(target, bed_count)
    sim.close()
    return target


def _new_demo(database, bed_count):
    try:
        target = create_demo_session(database, bed_count)
        st.session_state['xgb-db-path'] = str(target)
        st.session_state['xgb-demo-error'] = None
    except Exception as exc:
        st.session_state['xgb-demo-error'] = str(exc)


def _acknowledge(database, scope, alert_id):
    with closing(ReplaySimulator(database)) as sim:
        snapshot = sim.snapshot()
        if notification_scope(database,snapshot) != scope:
            return
        if not any(b['alert_id'] == alert_id and b['alert_status'] == 'active'
                   for b in snapshot['beds']):
            return
        sim.engine.acknowledge(alert_id,'simulator-dashboard','รับทราบในระบบจำลอง')


def reset_admission(database,scope):
    """Explicit reset, scoped to the admission shown on screen."""
    with closing(ReplaySimulator(database)) as sim:
        with db.transaction(sim.con):
            if notification_scope(database,sim.snapshot())!=scope:
                raise ValueError('admission เปลี่ยนแล้ว กรุณาโหลดหน้าจอใหม่')
            sim.reset()


def render_bed_management(database,snapshot):
    with st.expander('จัดการเตียง — จำหน่าย / รับผู้ป่วยใหม่'):
        st.caption('ไม่เปลี่ยนชั่วโมงจำลอง • เก็บประวัติเดิม • ผู้ป่วยใหม่เปิดเผยข้อมูลแถวแรกใน tick ถัดไป โดยมี admission ใหม่')
        with st.form(f"discharge-{snapshot['admission_id']}"):
            choices={b['patient_id']:b for b in snapshot['beds']}
            selected=st.selectbox('ผู้ป่วยที่จะจำหน่าย',list(choices),
                format_func=lambda p:f"เตียง {choices[p]['bed']} · {p}",disabled=not choices)
            confirm=st.checkbox('ยืนยันจำหน่ายผู้ป่วยที่เลือก โดยเก็บประวัติเดิม')
            submit=st.form_submit_button('จำหน่ายผู้ป่วย',disabled=not choices)
        if submit:
            if not confirm:
                st.warning('กรุณายืนยันก่อนจำหน่ายผู้ป่วย')
            else:
                try:
                    with closing(ReplaySimulator(database)) as sim:
                        sim.discharge(selected,admission_id=choices[selected]['admission_id'],
                                      session_id=snapshot['admission_id'])
                    st.rerun()
                except ValueError as exc:
                    st.warning(str(exc))
        vacant=snapshot.get('vacant_beds',[])
        if vacant:
            st.info('เตียงว่าง: '+', '.join(s['bed'] for s in vacant))
            with st.form(f"readmit-{snapshot['admission_id']}"):
                slot=st.selectbox('เตียงว่างสำหรับ admission ใหม่',vacant,format_func=lambda s:f"{s['ward']} · เตียง {s['bed']}")
                hospital=st.selectbox('โรงพยาบาลต้นทางผู้ป่วยใหม่',['A','B'])
                pid=st.text_input('Patient ID สำหรับ admission ใหม่',value='p000001')
                admit=st.form_submit_button('รับผู้ป่วยเข้าเตียง')
            if admit:
                try:
                    with closing(ReplaySimulator(database)) as sim:
                        sim.admit_to_bed(hospital,pid.strip(),slot['bed'],ward=slot['ward'],session_id=snapshot['admission_id'])
                    st.rerun()
                except (ValueError,FileNotFoundError) as exc:
                    st.warning(f'รับเข้าไม่สำเร็จ: {exc}')


def render(*, session_database=None):
    st.set_page_config(page_title='SepsisLens V1.0 — ภาพรวม ICU',layout='wide',initial_sidebar_state='collapsed')
    presentation()
    render_branding()
    st.sidebar.caption('XGBoost รุ่นที่ตรึงไว้ • แจ้งเตือนเมื่อถึงเกณฑ์ครั้งแรก • ไม่เกินหนึ่งครั้งต่อผู้ป่วยต่อ admission')
    st.sidebar.caption('Raw Model Score ไม่ใช่ความน่าจะเป็นทางคลินิกที่ปรับเทียบแล้ว การแจ้งเตือนไม่ยืนยัน Sepsis')
    st.sidebar.caption('V1.0 Research Demo: Frozen XGBoost • Legacy Ensemble: OUT OF SCOPE (เก็บไฟล์เดิมไว้)')
    if session_database is None:
        database = Path(st.sidebar.text_input('ฐานข้อมูลจำลองแยก',str(DEFAULT_SIM_DB),key='xgb-db-path')).expanduser()
    else:
        database = Path(st.session_state.setdefault('xgb-db-path', str(session_database)))
        if database.parent.resolve() != Path(session_database).parent.resolve():
            raise ValueError('ฐานข้อมูลเดโมต้องอยู่ใน session ของผู้เข้าชม')
        st.sidebar.caption('การจำลองส่วนตัวสำหรับผู้เข้าชมคนนี้')
    bed_count = st.sidebar.selectbox('จำนวนเตียงสำหรับ session ใหม่',BED_COUNTS,index=3,key='xgb-new-bed-count')
    st.sidebar.button('สร้าง session สาธิตใหม่',on_click=_new_demo,args=(str(database),bed_count))
    st.sidebar.caption('จำนวนเตียงใช้กับ session ใหม่เท่านั้น ปุ่มสร้าง session ใช้ฐานข้อมูลแยก '
                       'ส่วนเริ่มต้นตามปกติจะรักษา session และข้อมูลผู้ป่วยเดิม')
    if st.session_state.get('xgb-demo-error'):
        st.error(f"สร้าง session ไม่สำเร็จ: {st.session_state['xgb-demo-error']}")
    interval = st.sidebar.number_input('วินาทีต่อชั่วโมง ICU',min_value=0.5,max_value=60.0,value=1.0,step=0.5)
    automatic = st.sidebar.checkbox('เดินเวลาอัตโนมัติขณะจำลอง',value=True)
    from patient_summary import render_connection_settings
    render_connection_settings()
    st.sidebar.caption('ใช้ตัวควบคุมจำลองหนึ่งตัวต่อฐานข้อมูล การเดินเวลาอัตโนมัติทำงานเมื่อเปิดหน้านี้')
    try:
        setup = initialize_dashboard(database,bed_count)
        setup.close()
    except Exception as exc:
        st.error(f'เปิดระบบจำลองไม่สำเร็จ: {exc}')
        return


    with closing(ReplaySimulator(database)) as initial_sim:
        initial = initial_sim.snapshot()
        if not initial_sim.enable_sirs:
            st.sidebar.caption('session เดิมยังคง XGBoost-only เปิด SIRS ได้โดยไม่ reset หรือเปลี่ยนคะแนนเดิม')
            if st.sidebar.button('เปิดการเปรียบเทียบ SIRS ใน session นี้'):
                with closing(ReplaySimulator(database,enable_sirs=True)):
                    pass
                st.rerun()
    scope = notification_scope(database,initial)
    beds = initial['beds']
    initial_capacity=len(beds)+len(initial.get('vacant_beds',[]))
    st.sidebar.caption(f"โหลดผู้ป่วย {len(beds)} ราย • แสดง {initial_capacity} เตียง • Raw Model Score")
    if initial_capacity != bed_count:
        st.sidebar.info(f'จำนวนจริงใน session นี้คือ {initial_capacity} เตียง การเลือก {bed_count} เตียงจะใช้กับ session ใหม่เท่านั้น')
    by_id = {b['patient_id']:b for b in beds}
    patient_key = f"xgb-patient-{initial['admission_id']}"
    if st.session_state.get('xgb-selection-scope') != scope:
        st.session_state['xgb-selection-scope'] = scope
        st.session_state[patient_key] = next(iter(by_id),None)
    for key in [patient_key,'ward-search','ward-hospital','ward-alert']:
        saved = f'xgb-saved:{key}'
        if saved in st.session_state:
            st.session_state[key] = st.session_state[saved]
    if st.session_state.get(patient_key) not in by_id:
        st.session_state[patient_key]=next(iter(by_id),None)
    target = st.session_state.pop('xgb-notification-target',None)
    if target is not None and target[0] == scope and target[1] in by_id:
        st.session_state[patient_key] = target[1]
        _remember_widget(patient_key)

    with st.sidebar:
        render_bed_management(database,initial)

    # Only this widget-free fragment may advance replay. Its first invocation
    # during a full app/UI run is inert. Scheduled ticks never rerun the app.
    initial_invocation = True
    @st.fragment(run_every=f'{interval}s')
    def timer_tick():
        nonlocal initial_invocation
        if initial_invocation:
            initial_invocation = False
            return
        with closing(ReplaySimulator(database)) as timer_sim:
            if automatic and timer_sim.state['status'] == 'running':
                try:
                    timer_sim.step()
                except Exception as exc:
                    if timer_sim.state['status'] == 'running':
                        timer_sim.pause()
                    st.error(f'ตัวจับเวลาจำลองหยุดทำงาน: {exc}')
    timer_tick()

    @st.fragment(run_every=f'{interval}s')
    def simulation_controls():
        with closing(ReplaySimulator(database)) as sim:
            state = sim.state
            columns = st.columns([1,1,1,1.5,1,2.3,2],vertical_alignment='center')
            columns[5].caption(f"สถานะ: {SIM_STATUS[state['status']]} · ชั่วโมงที่เปิดเผย {state['current_hour']}")
            columns[6].markdown('<div class="brand-meta" role="note" aria-label="SepsisLens — Research Prototype">'
                                '<span class="research">Research Prototype — Not for Clinical Use</span></div>',
                                unsafe_allow_html=True)
            for col,label,method,enabled in [
                (columns[0],'เริ่มจำลอง','start',state['status']=='ready'),
                (columns[1],'หยุดชั่วคราว','pause',state['status']=='running'),
                (columns[2],'จำลองต่อ','resume',state['status']=='paused'),
                (columns[3],'เริ่ม admission ใหม่','reset',True),
                (columns[4],'ชั่วโมงถัดไป','step',state['status']=='running')]:
                if col.button(label,disabled=not enabled,key=f'xgb-{method}'):
                    if method=='reset':
                        try:
                            reset_admission(database,scope)
                        except ValueError as exc:
                            st.warning(str(exc))
                            return
                    else:
                        getattr(sim,method)()
                    st.rerun()  # Explicit control action, never a timer event.
    with st.container(key='simulation-toolbar'):
        simulation_controls()
    # Navigation and filters are outside every scheduled fragment, so an open
    # dropdown and in-progress search keep focus while the ward is updating.
    navigation = st.columns([1.5,1.8,1,1.3],vertical_alignment='bottom')
    with navigation[0]:
        @st.fragment(run_every='1s')
        def notification_panel():
            # A toast callback may remove its own button before it is drawn.
            # Consume navigation on the app run even when that card is gone.
            target = st.session_state.get('xgb-notification-target')
            if target is not None and target[0] == scope:
                st.rerun()
            with closing(ReplaySimulator(database)) as sim:
                snapshot = sim.snapshot()
                if notification_scope(database,snapshot) == scope:
                    render_notifications(database,snapshot)
                    render_toasts(database,snapshot)
        notification_panel()
    filters = navigation[1:]
    search = filters[0].text_input('ค้นหารหัสผู้ป่วย',placeholder='เช่น p000001',key='ward-search',on_change=_remember_widget,args=('ward-search',))
    hospital = filters[1].selectbox('โรงพยาบาล',['ทั้งหมด']+sorted({b['hospital'] for b in beds}),key='ward-hospital',on_change=_remember_widget,args=('ward-hospital',))
    alert_filter = filters[2].selectbox('สถานะแจ้งเตือน',['ทั้งหมด']+list(STATUS.values()),key='ward-alert',on_change=_remember_widget,args=('ward-alert',))
    if session_database is None:
        st.sidebar.caption(f'ฐานข้อมูล: {database}')

    @st.fragment(run_every=f'{interval}s')
    def live_view():
        with closing(ReplaySimulator(database)) as sim:
            snapshot = sim.snapshot()
            if notification_scope(database,snapshot) != scope:
                st.info('admission เปลี่ยนแล้ว กรุณาเลือกฐานข้อมูลอีกครั้งเพื่อโหลด session ปัจจุบัน')
                return
            current_beds = snapshot['beds']
            capacity=len(current_beds)+len(snapshot.get('vacant_beds',[]))
            visible = filtered_ward(snapshot,search,hospital,alert_filter,None)
            import sirs_dashboard
            sirs_by_id={b['patient_id']:b.get('sirs') for b in current_beds}
            visible['SIRS ≥2']=visible['รหัสผู้ป่วย'].map(lambda pid:{
                'เข้าเกณฑ์ ≥2 ข้อ':'เข้า ≥2','ไม่เข้าเกณฑ์ ≥2 ข้อ':'ไม่เข้า ≥2',
                'ข้อมูลไม่พอตัดสิน':'ไม่ครบ'}.get(sirs_dashboard.assessment_label(sirs_by_id.get(pid)),
                                                sirs_dashboard.assessment_label(sirs_by_id.get(pid))))
            visible['SIRS alert']=visible['รหัสผู้ป่วย'].map(lambda pid:
                'ยังไม่มี' if not sirs_by_id.get(pid) or not sirs_by_id[pid]['alert']
                else {'active':'เตือน','acknowledged':'รับทราบ'}[sirs_by_id[pid]['alert']['state']])
            ward, detail = st.columns([1,1.1],gap='medium')
            with ward:
                summary_cards(snapshot)
                st.subheader('ภาพรวมผู้ป่วย ICU', help='กดวงกลมหน้าแถวเพื่อเลือกผู้ป่วย เมื่อเรียงตามคะแนน แถวอาจเปลี่ยนตำแหน่งขณะจำลอง กรุณาตรวจรหัสผู้ป่วยในรายละเอียด')
                styled=visible.style.map(lambda value:
                    'background-color:#FEF2F2;color:#B91C1C;font-weight:600'
                    if value in ('กำลังแจ้งเตือน','เตือน') else '',
                    subset=['สถานะแจ้งเตือน','SIRS alert'])
                st.dataframe(styled,hide_index=True,width='stretch',height=42+19*max(1,len(visible)),row_height=19,key='xgb-ward-overview',
                    on_select=lambda: _select_ward_patient(patient_key,visible['รหัสผู้ป่วย'].tolist()),
                    selection_mode='single-row',
                    column_order=['เตียง','รหัสผู้ป่วย','โรงพยาบาล','ชั่วโมง ICU ปัจจุบัน','คะแนนความเสี่ยง XGBoost',
                                  'สถานะแจ้งเตือน','ชั่วโมงแจ้งเตือนครั้งแรก','SIRS ≥2','SIRS alert'],
                    column_config={
                        'เตียง':st.column_config.TextColumn('เตียง',width=36),
                        'รหัสผู้ป่วย':st.column_config.TextColumn('ผู้ป่วย',width=85),
                        'โรงพยาบาล':st.column_config.TextColumn('รพ.',width=34),
                        'ชั่วโมง ICU ปัจจุบัน':st.column_config.NumberColumn('ICU h',format='%.0f',width=42),
                        'คะแนนความเสี่ยง XGBoost':st.column_config.NumberColumn('AI raw',format='%.6f',width=80,help='คะแนนดิบที่ยังไม่ปรับเทียบ'),
                        'สถานะแจ้งเตือน':st.column_config.TextColumn('AI alert',width=95),
                        'ชั่วโมงแจ้งเตือนครั้งแรก':st.column_config.NumberColumn('AI ครั้งแรก',format='%.0f',width=60),
                        'SIRS ≥2':st.column_config.TextColumn('SIRS ≥2',width=80,help='ไม่ครบ = ข้อมูลไม่พอตัดสิน ไม่ใช่ผลปกติ'),
                        'SIRS alert':st.column_config.TextColumn('SIRS alert',width=70)})
                if visible.empty:
                    st.info('ไม่พบผู้ป่วยตามตัวกรอง ลองเปลี่ยนคำค้นหรือเลือกทั้งหมด')
            selected = st.session_state.get(patient_key)
            with detail, st.container(key='cockpit-patient'):
                bed = next((b for b in current_beds if b['patient_id'] == selected),None)
                if bed is None:
                    st.info('ไม่มีผู้ป่วยที่เลือกอยู่ในเตียง กรุณารับผู้ป่วยใหม่หรือโหลดหน้าจอเพื่อเลือกผู้ป่วยอีกครั้ง')
                    return
                st.subheader(f"รายละเอียดผู้ป่วย {selected} · เตียง {bed['bed']} · โรงพยาบาล {bed['hospital']}")
                from patient_summary import render_summary
                with ward:
                    render_summary(database,bed)
                with st.container():
                    metrics = st.columns([0.8,1.1,1.5,1])
                    metrics[0].metric('ชั่วโมง ICU ปัจจุบัน',bed['current_icu_hour'] if bed['current_icu_hour'] is not None else 'รอข้อมูล')
                    metrics[1].metric('คะแนน XGBoost ล่าสุด',f"{bed['latest_score']:.6f}" if bed['latest_score'] is not None else 'รอข้อมูล',help='Raw Model Score ยังไม่ปรับเทียบเป็นความน่าจะเป็นทางคลินิก')
                    metrics[2].metric('เกณฑ์แจ้งเตือนที่ตรึงไว้',f"{bed['threshold']:.12f}",help='แจ้งเตือน AI ครั้งแรกเมื่อคะแนนถึงหรือเกินเกณฑ์นี้ ค่าคงที่ 0.629168272018')
                    metrics[3].metric('ชั่วโมงแจ้งเตือนครั้งแรก',bed['first_alert_hour'] if bed['first_alert_hour'] is not None else 'ยังไม่แจ้งเตือน')
                    status = f"สถานะแจ้งเตือน: {STATUS[bed['alert_status']]}"
                    ai_status, ai_action = st.columns([1.5,1])
                    ai_status.markdown(f'**{status}**')
                    if bed['alert_status']=='active':
                        ai_action.button('รับทราบการแจ้งเตือน',key=f"ack-{bed['alert_id']}",
                                         on_click=_acknowledge,args=(database,scope,bed['alert_id']))
                    st.caption(f"AI: {threshold_status(bed)} · Raw Model Score ยังไม่ปรับเทียบ · ไม่ยืนยัน Sepsis")
                sirs_dashboard.render_patient(database,bed)
                ai_chart, sirs_chart = st.columns(2, gap='small')
                with ai_chart:
                    if bed['trend']:
                        fig = px.line(pd.DataFrame(bed['trend']),x='iculos',y='score_raw',markers=True,
                                      labels={'iculos':'ชั่วโมง ICU ที่เปิดเผยแล้ว','score_raw':'คะแนนดิบ XGBoost'},range_y=[0,1])
                        fig.add_hline(y=bed['threshold'],line_dash='dash',annotation_text='เกณฑ์ AI')
                        fig.update_traces(line_color='#2563EB',line_width=3)
                        if bed['first_alert_hour'] is not None:
                            fig.add_vline(x=bed['first_alert_hour'],line_color='#DC2626',line_dash='dot',annotation_text='AI ครั้งแรก')
                        fig.update_layout(uirevision=f'{scope}-{selected}',height=210,margin=dict(l=8,r=8,t=16,b=8),paper_bgcolor='white',
                                          plot_bgcolor='white',font=dict(color='#334155'),showlegend=False)
                        st.plotly_chart(fig,width='stretch',key=f'trend-{selected}')
                    if not bed['trend']:
                        st.info('รอข้อมูลชั่วโมงแรก เริ่มจำลองเพื่อดูแนวโน้มคะแนนของผู้ป่วย')
                with sirs_chart:
                    sirs_dashboard.render_trend(bed)
                history_button, shap_button=st.columns([1,1])
                with history_button, st.popover('ประวัติ',width='stretch'):
                    st.subheader('ประวัติ admission ของผู้ป่วย')
                    st.dataframe(sim.admission_history(selected),hide_index=True,width='stretch',key='xgb-admission-history')
                    st.subheader('ประวัติการแจ้งเตือนของ admission ปัจจุบัน')
                    alerts = sim.alert_history(selected, admission_id=bed['admission_id'],
                                               upto=max(0,bed['revealed_icu_hour']))
                    if alerts.empty:
                        st.caption('ยังไม่มีการแจ้งเตือนในชั่วโมงที่เปิดเผยแล้ว')
                    else:
                        alerts = alerts.rename(columns={'raised_iculos':'ชั่วโมงแจ้งเตือน','prob':'คะแนนดิบ XGBoost',
                                                      'state':'สถานะ','ack_at':'เวลารับทราบ','ack_by':'ผู้รับทราบ'})
                        alerts['สถานะ'] = alerts['สถานะ'].map(STATUS)
                        st.dataframe(alerts,hide_index=True,width='stretch',key='xgb-alert-history')
                with shap_button, st.popover('SHAP',width='stretch'):
                    if bed['trend']:
                        st.caption('SHAP แสดงการมีส่วนร่วมของฟีเจอร์ต่อผลโมเดลในหน่วย log-odds '
                                   'ไม่ได้ยืนยันเหตุและผลทางคลินิก และไม่ได้ทำให้คะแนนเป็นความน่าจะเป็นที่ปรับเทียบแล้ว')
                        try:
                            explanation = sim.explain(selected,admission_id=bed['admission_id'])
                            if explanation['iculos'] > bed['current_icu_hour']:
                                raise XGBExplanationError('ข้อมูลกำลังอัปเดต กรุณาลองอีกครั้ง')
                            contributions = pd.DataFrame(explanation['attributions']).sort_values('contribution',key=lambda c:c.abs(),ascending=False)
                            contributions = contributions.head(5).copy()
                            contributions['คำอธิบายฟีเจอร์'] = (
                                contributions['feature'].map(FEATURE_THAI)
                                .fillna(contributions['feature'].map(FEATURE_ENGLISH))
                                .fillna(contributions['feature'])
                            )
                            st.caption('SHAP describes model behavior, not clinical causation. • 5 ฟีเจอร์ที่มีขนาด attribution สูงสุด')
                            contributions = contributions.rename(columns={'feature':'ฟีเจอร์','value':'ค่าที่ใช้','contribution':'การมีส่วนร่วมต่อโมเดล'})
                            st.dataframe(contributions,width='stretch',hide_index=True,key='xgb-shap')
                            st.caption(f"อธิบายโมเดลที่ตรึงไว้ ณ ชั่วโมง ICU {explanation['iculos']} เท่านั้น")
                        except (XGBExplanationError,ValueError) as exc:
                            st.warning(f'ไม่สามารถแสดงคำอธิบายโมเดล: {exc}')
                    else:
                        st.info('รอข้อมูลผู้ป่วยชั่วโมงแรกเพื่อแสดงคำอธิบาย SHAP')

                st.caption('ข้อมูลถึงชั่วโมงที่เปิดเผยเท่านั้น · AI / SIRS แยกการแจ้งเตือน')
    live_view()


if __name__=='__main__':
    render()
