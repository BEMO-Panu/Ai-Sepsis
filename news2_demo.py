"""Reproducible NEWS2-only demonstrations. Never an XGBoost data provider."""
from copy import deepcopy
import random
import news2

LABEL = 'SYNTHETIC DEMO — NOT CLINICAL DATA'
VERSION = 'news2-synthetic-v2'
FIXED_SEED = 20261015
MODES = ('PhysioNet Only','Synthetic Demo')
SCENARIOS = ('LOW','SPECIAL_ESCALATION','MEDIUM','HIGH','INCOMPLETE')
CONTEXT_FIELDS = ('consciousness','supplemental_oxygen','spo2_scale')


def default_config():
    return dict(version=VERSION,mode=MODES[0],profile='hybrid',scenario='LOW',seed=FIXED_SEED,
                context=dict(consciousness='A',supplemental_oxygen=False,spo2_scale=1,scale2_authorized=False))


def validate_config(config):
    default=default_config()
    if not isinstance(config,dict) or set(config)-set(default):
        raise ValueError('Invalid NEWS2 demo configuration fields')
    cfg=dict(default,**deepcopy(config))
    if cfg['version']!=VERSION or cfg['mode'] not in MODES or cfg['profile'] not in ('hybrid','scenario','manual'):
        raise ValueError('Invalid NEWS2 demo mode/profile/version')
    if cfg['scenario'] not in SCENARIOS:
        raise ValueError('Unknown NEWS2 scenario')
    if type(cfg['seed']) is not int or not 0<=cfg['seed']<2**32:
        raise ValueError('NEWS2 demo seed must be an integer in 0..2**32-1')
    if not isinstance(cfg['context'],dict) or set(cfg['context']) != set(default['context']):
        raise ValueError('Synthetic context may contain only ACVPU, oxygen, scale and explicit simulated authorization')
    if cfg['mode']=='Synthetic Demo' and cfg['profile']=='hybrid':
        news2.score_news2(**cfg['context'])  # explicit Scale 2 decision required
    return cfg


def scenario_inputs(name,seed=FIXED_SEED):
    if name not in SCENARIOS or type(seed) is not int or not 0<=seed<2**32:
        raise ValueError('Invalid reproducible NEWS2 scenario/seed')
    # A local generator cannot perturb model/global RNG state. Every value,
    # including normal-range values, is explicitly synthetic in this profile.
    rng=random.Random(seed)
    values=dict(respiratory_rate=rng.randint(14,18),spo2=rng.randint(96,100),
                systolic_bp=rng.randint(115,130),heart_rate=rng.randint(65,85),
                temperature=rng.randint(365,375)/10,consciousness='A',
                supplemental_oxygen=False,spo2_scale=1,scale2_authorized=False)
    if name in ('SPECIAL_ESCALATION','MEDIUM','HIGH'):values['respiratory_rate']=25
    if name in ('MEDIUM','HIGH'):values['supplemental_oxygen']=True
    if name=='HIGH':values['heart_rate']=35
    if name=='INCOMPLETE':values['consciousness']=None
    return values


def field_provenance(result,*,synthetic=False):
    fields={}
    for field,value in result['inputs'].items():
        original=field in news2.PHYSIONET_FIELDS and not synthetic
        fields[field]=dict(value=value,origin='physionet' if original else 'synthetic' if synthetic else 'unavailable',
                           status='invalid' if field in result['invalid_fields'] else 'missing' if value is None else 'observed' if original else 'synthetic',
                           column=news2.PHYSIONET_FIELDS.get(field) if original else None)
    return fields


def manual_provenance(result):
    fields=field_provenance(result,synthetic=True)
    fields['scale2_authorized']=dict(value=result['scale2_authorized'],origin='simulated_clinician_selection',status='demonstration_only')
    return dict(kind='synthetic_demo',profile='manual',label=LABEL,version=VERSION,
                source='explicit NEWS2-only demonstration entry',inputs=fields,original_observations_modified=False)


def build_assessment(row,config):
    cfg=validate_config(config)
    if cfg['mode']!='Synthetic Demo' or cfg['profile']=='manual':
        raise ValueError('Automatic NEWS2 demo profile is not enabled')
    if cfg['profile']=='scenario':
        result=news2.score_news2(**scenario_inputs(cfg['scenario'],cfg['seed']))
        fields=field_provenance(result,synthetic=True)
    else:
        original=news2.physionet_assessment(row)
        result=news2.score_news2(**dict(original['inputs'],**cfg['context']))
        result['invalid_fields']=original['invalid_fields'].copy()
        fields=field_provenance(original)
        for field in news2.PHYSIONET_FIELDS:
            # Preserve invalid recorded precision/value as diagnostic metadata;
            # never round it or substitute a synthetic normal measurement.
            if field in original['invalid_fields']:
                fields[field]['recorded_value']=repr(row.get(news2.PHYSIONET_FIELDS[field]))
                fields[field]['reason']=original['invalid_fields'][field]
        for field in CONTEXT_FIELDS:
            fields[field]=dict(value=result['inputs'][field],origin='synthetic',
                               status='missing' if result['inputs'][field] is None else 'synthetic')
    fields['scale2_authorized']=dict(value=result['scale2_authorized'],origin='simulated_clinician_selection',status='demonstration_only')
    provenance=dict(kind='synthetic_demo',label=LABEL,profile=cfg['profile'],version=VERSION,
                    scenario=cfg['scenario'] if cfg['profile']=='scenario' else None,
                    seed=cfg['seed'] if cfg['profile']=='scenario' else None,inputs=fields,
                    original_observations_modified=False,physiological_imputation='none')
    return result,provenance
