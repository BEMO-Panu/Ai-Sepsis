"""Strict NEWS2 (RCP 2017 Chart 1), separate from legacy research proxies.

Official source: https://www.rcp.ac.uk/media/a4ibkkbf/news2-final-report_0_0.pdf
Charts 1, 2 and 4; © Royal College of Physicians 2017.
Measurements must be recorded at chart resolution: integer rates/pressure/SpO2,
0.1°C temperature. Unsupported precision is rejected, never rounded silently.
Software input bounds (not RCP score thresholds): rates/pressure 0..1000,
SpO2 0..100, temperature 0..60. ACVPU A explicitly means alert/no new confusion.
Scale choice is required; Scale 2 additionally requires explicit authorisation.
"""
from decimal import Decimal, InvalidOperation
from numbers import Real
import math

SOURCE_URL = 'https://www.rcp.ac.uk/media/a4ibkkbf/news2-final-report_0_0.pdf'
FIELDS = ('respiratory_rate','spo2','systolic_bp','heart_rate','temperature',
          'consciousness','supplemental_oxygen','spo2_scale')
PHYSIONET_FIELDS = {'respiratory_rate':'Resp','spo2':'O2Sat','systolic_bp':'SBP',
                    'heart_rate':'HR','temperature':'Temp'}
RANK = {'LOW':0,'SPECIAL_ESCALATION':1,'MEDIUM':2,'HIGH':3}


class News2InputError(ValueError):
    def __init__(self, field, reason):
        self.field, self.reason = field, reason
        super().__init__(f'{field}: {reason}')


def missing(value):
    return value is None or (isinstance(value,Real) and not isinstance(value,bool) and math.isnan(value))


def number(field, value, maximum, precision=0):
    if isinstance(value,bool) or not isinstance(value,(Real,Decimal)):
        raise News2InputError(field,'requires a numeric measurement, not bool/text')
    try:
        d = Decimal(str(value))
        if not d.is_finite() or not 0 <= d <= maximum:
            raise News2InputError(field,f'must be finite in 0..{maximum}')
        if d != d.quantize(Decimal(1).scaleb(-precision)):
            raise News2InputError(field,f'record at {precision} decimal places; no automatic rounding')
        return float(d) if precision else int(d)
    except InvalidOperation as exc:
        raise News2InputError(field,'invalid numeric value') from exc


def guidance(total, category):
    if category=='INCOMPLETE':
        return dict(monitoring='UNKNOWN',response='Complete missing observations; clinical concern requires review regardless of score.')
    if category=='HIGH':
        return dict(monitoring='continuous',response='Emergency assessment by a team with critical-care skills; consider higher-dependency care.')
    if category=='MEDIUM':
        return dict(monitoring='at least hourly',response='Urgent assessment by a clinician/team competent in acute illness; consider critical-care escalation.')
    if category=='SPECIAL_ESCALATION':
        return dict(monitoring='at least hourly',response='Urgent ward clinician review for the single red parameter; determine further monitoring/escalation.')
    return dict(monitoring='at least 12-hourly' if total==0 else 'at least every 4–6 hours',
                response='Routine monitoring' if total==0 else 'Registered nurse assessment; decide monitoring frequency and escalation.')


def score_news2(*, respiratory_rate=None, spo2=None, systolic_bp=None, heart_rate=None,
               temperature=None, consciousness=None, supplemental_oxygen=None,
               spo2_scale=None, scale2_authorized=False):
    values = dict(respiratory_rate=respiratory_rate,spo2=spo2,systolic_bp=systolic_bp,
                  heart_rate=heart_rate,temperature=temperature,consciousness=consciousness,
                  supplemental_oxygen=supplemental_oxygen,spo2_scale=spo2_scale)
    absent = [k for k,v in values.items() if missing(v)]
    for key in absent: values[key]=None
    for key in ('respiratory_rate','spo2','systolic_bp','heart_rate','temperature'):
        if key not in absent:
            values[key]=number(key,values[key],100 if key=='spo2' else 60 if key=='temperature' else 1000,
                               1 if key=='temperature' else 0)
    if values['consciousness'] is not None and consciousness not in ('A','C','V','P','U'):
        raise News2InputError('consciousness','use A (alert/no new confusion), C (new confusion), V, P or U')
    if values['supplemental_oxygen'] is not None and type(supplemental_oxygen) is not bool:
        raise News2InputError('supplemental_oxygen','requires explicit True/False')
    if values['spo2_scale'] is not None and (type(spo2_scale) is not int or spo2_scale not in (1,2)):
        raise News2InputError('spo2_scale','requires explicitly selected integer 1 or 2')
    if type(scale2_authorized) is not bool:
        raise News2InputError('scale2_authorized','requires bool')
    if spo2_scale==2 and not scale2_authorized:
        raise News2InputError('scale2_authorized','Scale 2 requires a qualified clinician decision (explicit simulated decision in synthetic demos)')
    c={k:None for k in FIELDS if k!='spo2_scale'}
    r,s,b,h,t = [values[k] for k in ('respiratory_rate','spo2','systolic_bp','heart_rate','temperature')]
    if r is not None: c['respiratory_rate']=3 if r<=8 or r>=25 else 1 if r<=11 else 0 if r<=20 else 2
    if b is not None: c['systolic_bp']=3 if b<=90 or b>=220 else 2 if b<=100 else 1 if b<=110 else 0
    if h is not None: c['heart_rate']=3 if h<=40 or h>=131 else 1 if h<=50 or h<=110 and h>=91 else 0 if h<=90 else 2
    if t is not None: c['temperature']=3 if t<=35 else 1 if t<=36 or 38<t<=39 else 0 if t<=38 else 2
    if values['consciousness'] is not None: c['consciousness']=0 if consciousness=='A' else 3
    if values['supplemental_oxygen'] is not None: c['supplemental_oxygen']=2 if supplemental_oxygen else 0
    if s is not None and values['spo2_scale'] is not None:
        if spo2_scale==1:
            c['spo2']=3 if s<=91 else 2 if s<=93 else 1 if s<=95 else 0
        elif s<=92:
            c['spo2']=3 if s<=83 else 2 if s<=85 else 1 if s<=87 else 0
        elif values['supplemental_oxygen'] is not None:
            c['spo2']=0 if not supplemental_oxygen else 1 if s<=94 else 2 if s<=96 else 3
    total=None if absent else sum(c.values())
    red=[k for k,v in c.items() if v==3]
    category='INCOMPLETE' if total is None else 'HIGH' if total>=7 else 'MEDIUM' if total>=5 else 'SPECIAL_ESCALATION' if red else 'LOW'
    return dict(inputs=values,scale2_authorized=scale2_authorized,components=c,total=total,
                risk_category=category,completeness='INCOMPLETE' if absent else 'COMPLETE',
                missing_fields=absent,single_component_3=red,guidance=guidance(total,category),
                source_url=SOURCE_URL,invalid_fields={})


def physionet_assessment(row):
    """Contemporaneous available values only. No ffill, FiO2 proxy or scale guess."""
    inputs={k:row.get(column) for k,column in PHYSIONET_FIELDS.items()}
    invalid={}
    while True:
        try:
            result=score_news2(**inputs)
            result['invalid_fields']=invalid
            return result
        except News2InputError as exc:
            invalid[exc.field]=exc.reason
            inputs[exc.field]=None  # explicitly invalid/missing, never a normal value
