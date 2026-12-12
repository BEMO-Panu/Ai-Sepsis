from copy import deepcopy
import random
import pytest
import news2
import news2_demo as demo

RAW=dict(HR=80,Resp=16,O2Sat=97,SBP=120,Temp=37.0,FiO2=1.0)


@pytest.mark.parametrize('scenario,total,category',[
 ('LOW',0,'LOW'),('SPECIAL_ESCALATION',3,'SPECIAL_ESCALATION'),('MEDIUM',5,'MEDIUM'),
 ('HIGH',8,'HIGH'),('INCOMPLETE',None,'INCOMPLETE')])
@pytest.mark.parametrize('seed',[demo.FIXED_SEED,0,42])
def test_reproducible_scenarios_demonstrate_rules(scenario,total,category,seed):
    cfg=dict(mode='Synthetic Demo',profile='scenario',scenario=scenario,seed=seed)
    before=random.getstate()
    result,prov=demo.build_assessment(RAW,cfg)
    again,again_prov=demo.build_assessment(dict(HR=1,Resp=1),cfg)
    assert random.getstate()==before
    assert result==again and prov==again_prov
    assert (result['total'],result['risk_category'])==(total,category)
    assert prov['label']==demo.LABEL and prov['seed']==seed
    assert all(prov['inputs'][k]['origin']=='synthetic' for k in news2.FIELDS)
    assert prov['original_observations_modified'] is False
    assert result['inputs']['spo2_scale']==1 and result['scale2_authorized'] is False


def test_hybrid_preserves_every_real_measurement_and_synthetic_context():
    original=deepcopy(RAW)
    result,prov=demo.build_assessment(RAW,dict(mode='Synthetic Demo'))
    assert result['total']==0
    assert RAW==original
    for field,column in news2.PHYSIONET_FIELDS.items():
        assert result['inputs'][field]==RAW[column]
        assert prov['inputs'][field]['origin']=='physionet'
        assert prov['inputs'][field]['column']==column
    for field in demo.CONTEXT_FIELDS:
        assert prov['inputs'][field]['origin']=='synthetic'
    assert result['inputs']['supplemental_oxygen'] is False  # FiO2=1.0 not consulted


@pytest.mark.parametrize('field,column',list(news2.PHYSIONET_FIELDS.items()))
@pytest.mark.parametrize('value',[None,float('nan')])
def test_hybrid_never_replaces_missing_original_physiology(field,column,value):
    raw=dict(RAW,**{column:value})
    result,prov=demo.build_assessment(raw,dict(mode='Synthetic Demo'))
    assert result['total'] is None and result['completeness']=='INCOMPLETE'
    assert field in result['missing_fields']
    assert result['inputs'][field] is None
    assert prov['inputs'][field]['origin']=='physionet'
    assert prov['inputs'][field]['status']=='missing'


def test_hybrid_marks_invalid_precision_without_normal_substitution():
    result,prov=demo.build_assessment(dict(RAW,Temp=37.23),dict(mode='Synthetic Demo'))
    assert result['total'] is None and 'temperature' in result['invalid_fields']
    assert prov['inputs']['temperature']['status']=='invalid'
    assert prov['inputs']['temperature']['recorded_value']=='37.23'


def test_scale2_requires_explicit_simulated_clinician_selection():
    ctx=dict(consciousness='A',supplemental_oxygen=True,spo2_scale=2,scale2_authorized=False)
    with pytest.raises(news2.News2InputError,match='qualified clinician'):
        demo.build_assessment(RAW,dict(mode='Synthetic Demo',context=ctx))
    ctx['scale2_authorized']=True
    result,prov=demo.build_assessment(RAW,dict(mode='Synthetic Demo',context=ctx))
    assert result['components']['spo2']==3 and result['total']==5
    assert prov['inputs']['spo2_scale']['origin']=='synthetic'
    assert prov['inputs']['scale2_authorized']['origin']=='simulated_clinician_selection'
    ctx['spo2_scale']=None
    result,_=demo.build_assessment(RAW,dict(mode='Synthetic Demo',context=ctx))
    assert result['total'] is None and 'spo2_scale' in result['missing_fields']


@pytest.mark.parametrize('bad',[dict(seed=True),dict(seed=-1),dict(seed=2**32),dict(profile='unknown'),
                               dict(scenario='confirmed sepsis'),dict(extra=True),dict(version='future'),
                               dict(context=dict(heart_rate=80))])
def test_configuration_cannot_hide_synthetic_measurement_overrides(bad):
    with pytest.raises(ValueError):demo.validate_config(dict(mode='Synthetic Demo',**bad))
