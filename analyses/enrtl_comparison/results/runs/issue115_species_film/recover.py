"""Re-evaluate a saved solver endpoint against its original column equations."""
import hashlib
import numpy as np
from mea_absorption_column import column
from mea_absorption_column.config.column import resolve_column_config
from mea_absorption_column.Thermodynamics.enrtl import wheel_identity

def certify(source, record, request, *, allow_unlabelled_recertification=False):
    cp = record['failure']['last_checkpoint']
    result = cp['result']
    cfg = resolve_column_config(request)
    prep = column._prepare_conserved_column_in_process(cfg)
    current_wheel = wheel_identity()
    recorded_wheel = cp.get('enrtl_wheel_sha256') or record.get('enrtl_wheel_sha256')
    if recorded_wheel is not None and recorded_wheel != current_wheel:
        raise ValueError(f"Saved endpoint eNRTL wheel identity differs: {recorded_wheel} != {current_wheel}")
    if recorded_wheel is None and not allow_unlabelled_recertification:
        raise ValueError("Saved endpoint lacks enrtl_wheel_sha256; pass allow_unlabelled_recertification=True to recertify against full discrete equations")
    if not (result['accepted'] and prep['engine']['actual_sha256']==cp['engine']['actual_sha256']
            and column._safe(prep['resolved_inputs']['parameters'])==cp['resolved_inputs']['parameters']
            and cfg.as_dict()['model']==record['config']['model']
            and cfg.as_dict()['dependencies']==record['config']['dependencies']):
        raise ValueError('Saved endpoint identity differs')
    policy = column._conserved_execution_policy(cfg)
    scale = cp['scaling'].copy()
    for k in ('boundary_scale','balance_scale','algebraic_scale'):
        scale[k] = np.array(scale[k])
    cert = column._equilibrium_physical_certification(result,prep['assembly'],
        cp['resolved_inputs']['parameters'][0],*column._conserved_state_bounds(policy),scale,
        policy['physical_residual_tolerance'],dict(cfg.numerics.settings)['quadrature_points'])
    if not cert['accepted']:
        raise ValueError(f"Saved endpoint verification: {cert['scaled_residual_inf']}")
    return column._safe({**record,'failure':None,'result':result,'recovered_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'execution':{**record['execution'],'status':'completed'},'scaling':scale,
        'initialization':cp['initialization'],'resolved_inputs':cp['resolved_inputs'],
        'engine':cp['engine'],'enrtl_wheel_sha256':current_wheel,
        'enrtl_wheel_recertified_from_unlabelled':recorded_wheel is None,
        'physical_certification':cert,
        'physical_acceptance':'accepted','numerical_acceptance':'accepted',
        'native_profile':{'available':True,'grid':result['grid'],'state_matrix':result['profile']}})
