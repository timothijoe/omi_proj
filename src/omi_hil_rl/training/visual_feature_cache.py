"""Train the unfitted visual projections/fusion while caching frozen CNN maps.

Only image-derived maps and the existing masked, normalized padding channels
are cached. No socket pose, task phase, reward, action, or simulator state is
an input to the policy. The phase labels are used only by the sampler.
"""
import torch


def configure_visual_bc(actor):
    if actor.encoder.recipe['encoder'] != 'current9stack' or actor.encoder.use_wrench:
        raise ValueError('visual cache requires current9stack without wrench history')
    actor.encoder.requires_grad_(False)
    for module in (actor.encoder.model.current_projection,actor.encoder.model.history_projection,
                   actor.encoder.model.head,actor.head):
        module.requires_grad_(True)
    actor.eval()
    return [p for p in actor.parameters() if p.requires_grad]


@torch.no_grad()
def frozen_parts(actor, observation):
    encoder=actor.encoder;model=encoder.model
    for module in (model.backbone,model.history_stem,model.touch):
        if any(p.requires_grad for p in module.parameters()):
            raise ValueError('cannot cache trainable backbone/history/tactile features')
    mask=observation['history_mask'].bool()
    if mask.ndim!=2 or mask.shape[1]!=10 or not mask[:,-1].all():
        raise ValueError('ten-slot history with valid current frame required')
    camera=observation['camera_mask'].float()*mask[:,:,None]
    batch=len(mask);maps=[];valid=[]
    for view,key in enumerate(('rgb','wrist_rgb')):
        rgb=observation[key].float()/255.
        now=camera[:,-1,view].bool();past=camera[:,:-1,view].bool()
        current=torch.zeros((batch,512,4,4),device=rgb.device)
        history=torch.zeros_like(current)
        ids=torch.nonzero(now,as_tuple=True)[0]
        if len(ids):current[ids]=model.backbone(rgb[ids,-1])
        ids=torch.nonzero(past.any(1),as_tuple=True)[0]
        if len(ids):history[ids]=model.history_features(rgb[ids,:-1],past[ids])
        maps.extend((current,history));valid.extend((now,past.any(1)))
    tactile=(observation['tactile'].float()-encoder.tactile_mean)/encoder.tactile_std
    touch=torch.zeros((batch,10,96),device=tactile.device)
    touch[mask]=model.touch(tactile[mask])
    state=(observation['state'].float()-encoder.state_mean)/encoder.state_std
    state=torch.cat((torch.zeros_like(state[...,:7]),state[...,7:],torch.zeros_like(state[...,:1])),dim=-1)
    state=torch.where(mask[:,:,None],state,0.)
    auxiliary=torch.cat((touch.flatten(1),state.flatten(1),mask.float(),camera.flatten(1)),dim=1)
    return dict(maps=torch.stack(maps,dim=1),valid=torch.stack(valid,dim=1),auxiliary=auxiliary)


def project_cached(actor, cached):
    model=actor.encoder.model;features=[]
    for i in range(4):
        projection=model.current_projection[i//2] if i%2==0 else model.history_projection[i//2]
        features.append(projection(cached['maps'][:,i])*cached['valid'][:,i,None])
    return model.head(torch.cat((*features,cached['auxiliary']),dim=1))
