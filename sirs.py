"""Adult SIRS with three-valued logic; observed same-hour data only.

Bone et al. Chest 1992, doi:10.1378/chest.101.6.1644.
SIRS is inflammation screening, not a sepsis diagnosis. WBC unit: 10^3/uL.
Missing OR alternatives cannot establish a negative component. In particular,
normal WBC with unmeasured bands is UNKNOWN, not zero.
"""
import math
from numbers import Real

POLICY = 'SIRS_SAME_HOUR_UNCERTAINTY_V1'
FIELDS = ('Temp', 'HR', 'Resp', 'PaCO2', 'WBC', 'Bands')


def evaluate(observation):
    values, invalid = {}, []
    for name in FIELDS:
        value = observation.get(name)
        if value is None or (isinstance(value, Real) and math.isnan(float(value))):
            values[name] = None
            continue
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f'{name} must be numeric or missing')
        value = float(value)
        if not math.isfinite(value) or value < 0 or (name == 'Bands' and value > 100):
            invalid.append(name)
            values[name] = None
        else:
            values[name] = value

    def check(name, rule):
        return None if values[name] is None else int(rule(values[name]))

    def either(*parts):
        if 1 in parts:
            return 1
        return None if None in parts else 0

    components = {
        'temperature': check('Temp', lambda v: v > 38 or v < 36),
        'heart_rate': check('HR', lambda v: v > 90),
        'respiration': either(check('Resp', lambda v: v > 20),
                              check('PaCO2', lambda v: v < 32)),
        'leukocytes': either(check('WBC', lambda v: v > 12 or v < 4),
                            check('Bands', lambda v: v > 10)),
    }
    lower = sum(v for v in components.values() if v is not None)
    unknown = [k for k, v in components.items() if v is None]
    upper = lower + len(unknown)
    decision = 'MET' if lower >= 2 else 'NOT_MET' if upper < 2 else 'UNKNOWN'
    return dict(policy=POLICY, values=values, components=components,
                score_lower=lower, score_upper=upper,
                total=lower if not unknown else None, decision=decision,
                completeness='INCOMPLETE' if unknown else 'COMPLETE',
                missing_fields=[k for k, v in values.items() if v is None],
                invalid_fields=invalid, unresolved_components=unknown,
                provenance='original_same_hour_no_imputation',
                wbc_unit='10^3/uL', bands_available=values['Bands'] is not None)
