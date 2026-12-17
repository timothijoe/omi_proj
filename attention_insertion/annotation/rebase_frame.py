"""Re-express a frozen profile at another object-fixed origin; no device I/O.

offset is the new origin in the source A axes (metres). Physical geometry,
camera mappings and grasp are preserved; source snapshots are never edited.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from ..geometry.se3 import as_transform, inverse
from ..interfaces.sdk_feedback import load_contact_frame


def rebase_profile(source, output, offset, *, frame_id, description, contact_frame=None):
    source=Path(source).resolve();output=Path(output).resolve()
    profile=json.loads(source.read_text());files={}
    for name,entry in profile['files'].items():
        path=source.parent/entry['path']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
            raise ValueError('source profile snapshot hash mismatch: '+name)
        files[name]=json.loads(path.read_text())
    old_contact=load_contact_frame(contact_frame or source.parent/profile['files']['contact_frame.json']['path'])
    if old_contact['tcp']!=files['contact_frame.json']['tcp']:raise ValueError('grasp TCP differs from profile')
    S=np.eye(4);S[:3,3]=np.asarray(offset,float)
    if not np.isfinite(S).all():raise ValueError('finite origin offset required')
    old_from_new=S;new_from_old=inverse(S)
    contact=dict(schema='attention-contact-frame-v1',T_E_A=(old_contact['T_E_A']@S).tolist(),tcp=old_contact['tcp'],
                 source='algebraic origin change; no pose fit',a_frame_id=frame_id,
                 provenance=dict(source_profile=str(source),source_contact_frame=str(contact_frame) if contact_frame else None,T_old_A_new_A=S.tolist()))
    old_marker=files['module_marker.json']
    marker={k:old_marker[k] for k in ['schema','dictionary','id','side_mm']}
    marker.update(T_A_M=(new_from_old@as_transform(old_marker['T_A_M'])).tolist(),a_frame_id=frame_id,
                  source='algebraic origin change of fixed marker installation; no refit')
    if 'T_E_A_at_calibration' in old_marker:
        marker['T_E_A_at_calibration']=(as_transform(old_marker['T_E_A_at_calibration'])@S).tolist()
    outline=files['outline.json']
    for path in outline['paths']:
        p=np.asarray(path['points_mm'],float)/1000
        path['points_mm']=((p@new_from_old[:3,:3].T+new_from_old[:3,3])*1000).tolist()
    outline['note']='Same physical 3D paths, algebraically re-expressed at '+frame_id+'; no segmentation or fitting.'
    profile.update(a_frame=dict(id=frame_id,description=description),
                   T_geometry_A=(as_transform(profile.get('T_geometry_A',np.eye(4)))@old_from_new).tolist(),
                   origin_change=dict(source_profile=str(source),T_old_A_new_A=S.tolist(),physical_geometry_changed=False),
                   status='user_accepted_current_grasp_with_user_defined_A_origin',
                   grasp_scope='Current 2026-11-11 regrasp; use explicit re-estimation after slip/regrasp.',
                   validation='Current Home visually accepted; residual black-tail discrepancy documented. Origin change is algebraic, not a new calibration.')
    # The original review concerns the old origin/grasp and remains in provenance.
    profile['source_user_acceptance']=profile.pop('user_acceptance',None)
    files.update({'contact_frame.json':contact,'module_marker.json':marker,'outline.json':outline})
    output.mkdir(parents=True,exist_ok=False)
    for name,data in files.items():
        path=output/name;path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        profile['files'][name]=dict(path=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    target=output/'profile.json';target.write_text(json.dumps(profile,ensure_ascii=False,indent=2)+'\n')
    return target
