"""Episode-seeded independent target and relative gripper-start sampling."""
import numpy as np
from omi_shapeforge.sim.initial_pose import validate_initial_pose
from omi_shapeforge.sim.socket_pose import SocketPoseRange

VERSION='socket-and-relative-gripper-v1'
FIELDS={'socket_pose':('dx_mm','dy_mm','yaw_deg'),
        'initial_pose':('gap_mm','lateral_mm','vertical_mm','pitch_deg','yaw_deg')}


def validate_reset_distribution(spec):
    if not isinstance(spec,dict) or set(spec)!={'version','salt','socket_pose','initial_pose'} or spec['version']!=VERSION:
        raise ValueError('unknown reset distribution contract')
    if type(spec['salt']) is not int or not 0<=spec['salt']<2**32:raise ValueError('reset sampling salt must be uint32')
    result={'version':VERSION,'salt':spec['salt']}
    for group,fields in FIELDS.items():
        if not isinstance(spec[group],dict) or set(spec[group])!=set(fields):raise ValueError('invalid reset distribution fields')
        result[group]={}
        for name in fields:
            bounds=np.asarray(spec[group][name],dtype=float)
            if bounds.shape!=(2,) or not np.isfinite(bounds).all() or bounds[0]>bounds[1]:raise ValueError('finite ordered reset bounds required')
            result[group][name]=bounds.tolist()
    for endpoint in (0,1):
        SocketPoseRange(5.,2.).resolve(0,{k:v[endpoint] for k,v in result['socket_pose'].items()})
        validate_initial_pose({k:v[endpoint] for k,v in result['initial_pose'].items()})
    return result


def sample_reset(seed,spec):
    """No global RNG use: pairing does not depend on policy actions or BC sampling."""
    rng=np.random.default_rng(int(seed)^spec['salt'])
    return {group:{name:float(rng.uniform(*spec[group][name])) for name in fields} for group,fields in FIELDS.items()}
