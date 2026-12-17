"""Frame-explicit state construction and strict observation checks; no hardware."""
import numpy as np
from attention_insertion.geometry.se3 import inverse, se3_log, as_transform, sdk_xyzabc_to_transform
from attention_insertion.geometry.action import a_action_to_receiver_command
from .config import STATE_FIELDS, STATE_DIM


def pack_state(fields):
    values=np.zeros(STATE_DIM,np.float32);mask=np.zeros(STATE_DIM,bool);offset=0
    unknown=set(fields)-{n for n,_,_ in STATE_FIELDS}
    if unknown:raise ValueError('unknown state fields '+str(unknown))
    for name,dim,_ in STATE_FIELDS:
        if name in fields and fields[name] is not None:
            x=np.asarray(fields[name],np.float32).reshape(-1)
            if x.shape!=(dim,) or not np.isfinite(x).all():raise ValueError('invalid '+name)
            values[offset:offset+dim]=x;mask[offset:offset+dim]=True
        offset+=dim
    return values,mask


def geometric_state(T_B_A,T_B_A_ref,T_B_A0,q_deg,qd_deg_s,*,T_B_socket=None,gravity_base=None):
    """Reference/start/socket errors in current A; raw joints become radians."""
    A=inverse(T_B_A)
    out=dict(tracking_error_a=se3_log(A@T_B_A_ref),
             start_error_a=se3_log(A@T_B_A0),
             q=np.radians(q_deg),qd=np.radians(qd_deg_s))
    if T_B_socket is not None:out['socket_error_a']=se3_log(A@T_B_socket)
    if gravity_base is not None:out['gravity_a']=A[:3,:3]@np.asarray(gravity_base)
    return out


class ActionCodec:
    def __init__(self,config):
        self.scale=np.r_[np.full(3,config.action_translation_m),np.full(3,config.action_rotation_rad)]

    def physical(self,action):
        a=np.asarray(action,float)
        if a.shape!=(6,) or not np.isfinite(a).all() or np.max(abs(a))>1+1e-6:raise ValueError('invalid normalized action')
        return np.clip(a,-1,1)*self.scale

    def normalized(self,physical):
        a=np.asarray(physical,float)/self.scale
        if a.shape!=(6,) or not np.isfinite(a).all() or np.max(abs(a))>1+1e-6:
            raise ValueError('executed action outside contract; never silently clip expert labels')
        return a.astype(np.float32)

    def command(self,action,T_B_E_ref,T_E_A):
        return a_action_to_receiver_command(T_B_E_ref,T_E_A,self.physical(action))

    def from_receiver_command(self,command,T_B_E_ref,T_E_A):
        """Accepted BASE mm/ABC intent -> equivalent nominal-period A action.
        This is not measured displacement. Store actual hold dt separately.
        """
        return self.normalized(self.physical_from_receiver_command(command,T_B_E_ref,T_E_A))

    def physical_from_receiver_command(self,command,T_B_E_ref,T_E_A):
        """Unclipped physical intent, including expert actions beyond draft policy limits."""
        wire=np.asarray(command,float)
        if wire.shape!=(6,) or not np.isfinite(wire).all():raise ValueError('invalid receiver intent')
        E0=as_transform(T_B_E_ref);EA=as_transform(T_E_A)
        E1=E0.copy();E1[:3,3]+=wire[:3]/1000
        delta=sdk_xyzabc_to_transform(np.r_[np.zeros(3),wire[3:]])
        E1[:3,:3]=delta[:3,:3]@E0[:3,:3]
        return se3_log(inverse(E0@EA)@(E1@EA))


def validate_observation(obs,cfg):
    shapes={'rgb':(3,3,cfg.image_size,cfg.image_size),'state':(cfg.history,cfg.state_dim),
            'state_mask':(cfg.history,cfg.state_dim),'tactile':(2,cfg.tactile_channels,*cfg.tactile_hw),
            'tactile_mask':(2,cfg.tactile_channels)}
    for key,shape in shapes.items():
        if key not in obs or np.asarray(obs[key]).shape!=shape:raise ValueError('invalid observation '+key)
    if obs['rgb'].dtype!=np.uint8:raise ValueError('RGB must be uint8, RGB channel order')
    if obs['state'].dtype!=np.float32 or obs['tactile'].dtype!=np.float32:raise ValueError('state/tactile must be float32')
    for key in ['state_mask','tactile_mask']:
        if obs[key].dtype!=np.bool_:raise ValueError('mask must be boolean')
    if not np.isfinite(obs['state'][obs['state_mask']]).all():raise ValueError('nonfinite valid state')
    expanded=np.broadcast_to(obs['tactile_mask'][:,:,None,None],obs['tactile'].shape)
    if not np.isfinite(obs['tactile'][expanded]).all():raise ValueError('nonfinite valid tactile')
