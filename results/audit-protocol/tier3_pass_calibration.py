"""C2-PASS score calibration with the original per-deployment audit allocation.

Only the threshold population/tail conversion changes. FLAG lottery, source
orientation, action adapter and hard quota remain unchanged.
"""
import copy
import numpy as np
from tier3_policy_adapter import calibrate,usable


def calibrate_pass(policy,clean_events,budget):
    result=calibrate(policy,clean_events,budget)
    valid=[e for e in clean_events if usable(e,policy.signals)]
    passed=[e for e in valid if e['verdict']=='PASS']
    fraction=len(passed)/len(clean_events)
    per_event=result['score_tail_per_signal']
    tail=min(1.,per_event/fraction) if fraction else None
    result.update(calibration_condition='valid_C2_PASS_only',
        calibration_PASS_programs=[str(e['problem_id']) for e in passed],
        calibration_PASS_count=len(passed),calibration_PASS_fraction=fraction,
        per_event_score_budget_per_signal=per_event,conditional_score_tail_per_signal=tail,
        calibration_status='no_score_channel' if not policy.signals else 'disabled_no_calibration_PASS' if not passed else 'calibrated',
        tail_rule='min(1,per_event_score_budget_per_signal/usable_PASS_fraction); denominator includes every scheduled calibration program')
    for signal in policy.signals:
        if not passed:threshold=float('inf')
        elif tail==1.:threshold=float('-inf')
        else:threshold=float(np.quantile([e['scores'][signal] for e in passed],1-tail,method='linear'))
        result['thresholds'][signal]=threshold
    return result


def encode_calibration(result):
    encoded=copy.deepcopy(result);special={}
    for name,value in encoded['thresholds'].items():
        if np.isposinf(value):special[name]='positive_infinity';encoded['thresholds'][name]=None
        elif np.isneginf(value):special[name]='negative_infinity';encoded['thresholds'][name]=None
        elif not np.isfinite(value):raise ValueError('Unexpected nonfinite calibration threshold')
    encoded['threshold_special_values']=special
    return encoded


def runtime_calibration(encoded):
    result=copy.deepcopy(encoded)
    for name,value in result['thresholds'].items():
        if value is None:
            mode=result['threshold_special_values'].get(name)
            if mode not in {'positive_infinity','negative_infinity'}:raise ValueError('Unspecified threshold sentinel')
            result['thresholds'][name]=float('inf') if mode=='positive_infinity' else float('-inf')
    return result


def runtime_tree(calibration):
    return {role:{name:runtime_calibration(c) for name,c in policies.items()} for role,policies in calibration.items()}
