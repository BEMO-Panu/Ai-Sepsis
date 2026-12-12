import math
from decimal import Decimal
import pytest
from news2 import score_news2,News2InputError,physionet_assessment,FIELDS

BASE=dict(respiratory_rate=16,spo2=97,systolic_bp=120,heart_rate=80,temperature=37.0,
          consciousness='A',supplemental_oxygen=False,spo2_scale=1)


@pytest.mark.parametrize('field,cases',[
 ('respiratory_rate',[(0,3),(8,3),(9,1),(11,1),(12,0),(20,0),(21,2),(24,2),(25,3),(60,3)]),
 ('spo2',[(0,3),(91,3),(92,2),(93,2),(94,1),(95,1),(96,0),(100,0)]),
 ('systolic_bp',[(0,3),(90,3),(91,2),(100,2),(101,1),(110,1),(111,0),(219,0),(220,3),(300,3)]),
 ('heart_rate',[(0,3),(40,3),(41,1),(50,1),(51,0),(90,0),(91,1),(110,1),(111,2),(130,2),(131,3),(200,3)]),
 ('temperature',[(34.9,3),(35,3),(35.1,1),(36,1),(36.1,0),(38,0),(38.1,1),(39,1),(39.1,2),(42,2)])])
def test_official_chart_1_boundaries(field,cases):
    for value,expected in cases:
        result=score_news2(**dict(BASE,**{field:value}))
        assert result['components'][field]==expected,(field,value)
        assert result['completeness']=='COMPLETE'
        assert result['total']==expected


@pytest.mark.parametrize('oxygen',[False,True])
@pytest.mark.parametrize('value,low,high',[(0,3,3),(83,3,3),(84,2,2),(85,2,2),(86,1,1),(87,1,1),
                                        (88,0,0),(92,0,0),(93,0,1),(94,0,1),(95,0,2),(96,0,2),(97,0,3),(100,0,3)])
def test_official_scale2_air_and_oxygen(value,low,high,oxygen):
    r=score_news2(**dict(BASE,spo2_scale=2,scale2_authorized=True,spo2=value,supplemental_oxygen=oxygen))
    assert r['components']['spo2']==(high if oxygen else low)
    assert r['components']['supplemental_oxygen']==(2 if oxygen else 0)


@pytest.mark.parametrize('state,expected',[('A',0),('C',3),('V',3),('P',3),('U',3)])
def test_consciousness_new_confusion(state,expected):
    r=score_news2(**dict(BASE,consciousness=state))
    assert r['components']['consciousness']==expected


@pytest.mark.parametrize('changes,total,category,monitoring',[
 ({},0,'LOW','at least 12-hourly'),({'respiratory_rate':21},2,'LOW','at least every 4–6 hours'),
 ({'respiratory_rate':25},3,'SPECIAL_ESCALATION','at least hourly'),
 ({'respiratory_rate':25,'heart_rate':45},4,'SPECIAL_ESCALATION','at least hourly'),
 ({'respiratory_rate':21,'heart_rate':115},4,'LOW','at least every 4–6 hours'),
 ({'respiratory_rate':25,'supplemental_oxygen':True},5,'MEDIUM','at least hourly'),
 ({'respiratory_rate':25,'heart_rate':35},6,'MEDIUM','at least hourly'),
 ({'respiratory_rate':25,'heart_rate':35,'temperature':39},7,'HIGH','continuous')])
def test_risk_priority_and_official_response(changes,total,category,monitoring):
    r=score_news2(**dict(BASE,**changes))
    assert (r['total'],r['risk_category'],r['guidance']['monitoring'])==(total,category,monitoring)


@pytest.mark.parametrize('field',FIELDS)
@pytest.mark.parametrize('value',[None,float('nan')])
def test_missing_never_normal_or_complete(field,value):
    r=score_news2(**dict(BASE,**{field:value}))
    assert r['total'] is None
    assert r['risk_category']==r['completeness']=='INCOMPLETE'
    assert r['missing_fields']==[field]


@pytest.mark.parametrize('field,value',[
 ('respiratory_rate',True),('respiratory_rate','16'),('respiratory_rate',-1),('respiratory_rate',1001),
 ('respiratory_rate',8.5),('spo2',101),('spo2',95.5),('heart_rate',float('inf')),('systolic_bp',float('-inf')),
 ('temperature',Decimal('36.01')),('temperature',61),('consciousness','normal'),('consciousness',True),
 ('supplemental_oxygen',1),('supplemental_oxygen','False'),('spo2_scale',True),('spo2_scale',2.0),('spo2_scale',3)])
def test_invalid_inputs_rejected(field,value):
    with pytest.raises(News2InputError): score_news2(**dict(BASE,**{field:value}))


def test_scale_choice_and_authorization_are_explicit():
    r=score_news2(**dict(BASE,spo2_scale=None))
    assert r['total'] is None and 'spo2_scale' in r['missing_fields']
    with pytest.raises(News2InputError,match='qualified clinician'): score_news2(**dict(BASE,spo2_scale=2))
    r=score_news2(**dict(BASE,spo2_scale=2,scale2_authorized=True,supplemental_oxygen=None))
    assert r['components']['spo2'] is None
    assert r['total'] is None


def test_physionet_never_infers_oxygen_consciousness_or_scale_or_imputes():
    row=dict(Resp=16,O2Sat=97,SBP=120,HR=80,Temp=37,FiO2=1.0)
    r=physionet_assessment(row)
    assert r['missing_fields']==['consciousness','supplemental_oxygen','spo2_scale']
    assert r['total'] is None and r['components']['supplemental_oxygen'] is None
    row.update(Resp=8.5,HR=float('nan'))
    r=physionet_assessment(row)
    assert r['total'] is None and 'respiratory_rate' in r['invalid_fields']
    assert 'heart_rate' in r['missing_fields']
