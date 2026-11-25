"""Small supervised visual System1 baseline with explicit geometric decoding."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .reference import pose

S1_VERSION='hierarchical-system1-dualrgb-relative-socket-v1'


def image_input(images):
    return np.concatenate([images['rgb'][-1],images['wrist_rgb'][-1]],axis=0).astype(np.uint8)


def pose_label(current, socket):
    rel=np.linalg.inv(current)@socket
    return np.r_[rel[:3,3],rel[:3,:3][:2].flatten()].astype(np.float32)


def decode_pose(value):
    value=np.asarray(value,float)
    if value.shape!=(9,) or not np.isfinite(value).all(): raise ValueError('invalid System1 prediction')
    a,b=value[3:6],value[6:9]
    if np.linalg.norm(a)<1e-8: raise ValueError('degenerate rotation prediction')
    a=a/np.linalg.norm(a);b=b-(a@b)*a
    if np.linalg.norm(b)<1e-8: raise ValueError('degenerate rotation prediction')
    b=b/np.linalg.norm(b)
    return pose(value[:3],np.stack([a,b,np.cross(a,b)]))


class PoseNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(6,16,5,2,2),nn.ReLU(),nn.Conv2d(16,32,3,2,1),nn.ReLU(),
            nn.Conv2d(32,64,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(1024,128),nn.ReLU(),nn.Linear(128,9))
        self.register_buffer('target_mean',torch.zeros(9))
        self.register_buffer('target_scale',torch.ones(9))

    def forward(self,images):
        return self.head(self.encoder(images.float()/255.))

    def predict(self,images):
        return self(images)*self.target_scale+self.target_mean


class VisualPredictor:
    def __init__(self, checkpoint, expected_transfer_sha256, device='cpu'):
        self.checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state['version']!=S1_VERSION or state['transfer_sha256']!=expected_transfer_sha256:
            raise ValueError('System1 checkpoint version/asset mismatch')
        self.used_seeds=state['training_seeds']+state['validation_seeds']
        self.model=PoseNetwork().to(device).eval();self.model.load_state_dict(state['model'])
        self.device=device

    @torch.inference_mode()
    def __call__(self,images,current):
        x=torch.as_tensor(image_input(images),device=self.device)[None]
        return current@decode_pose(self.model.predict(x)[0].cpu().numpy())


def train_system1(dataset, output, *, epochs=20, batch_size=32, seed=7, device='cpu'):
    import json
    from .reference import log_rotation
    dataset,output=Path(dataset),Path(output)
    if epochs<1 or batch_size<1: raise ValueError('positive training counts required')
    meta=json.loads((dataset/'dataset.json').read_text())
    records=[]
    for row in meta['episodes']:
        file=dataset/row['file']
        if hashlib.sha256(file.read_bytes()).hexdigest()!=row['sha256']: raise ValueError('dataset changed')
        with np.load(file,allow_pickle=False) as f:
            records.append((row, f['images'].copy(),f['labels'].copy()))
    train=[x for x in records if x[0]['split']=='train'];val=[x for x in records if x[0]['split']=='val']
    if not train or not val: raise ValueError('train and validation episodes required')
    if {x[0]['seed'] for x in train}&{x[0]['seed'] for x in val}: raise ValueError('split leakage')
    output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    model=PoseNetwork().to(device)
    x=np.concatenate([r[1] for r in train]);y=np.concatenate([r[2] for r in train])
    vx=np.concatenate([r[1] for r in val]);vy=np.concatenate([r[2] for r in val])
    mean=y.mean(0);scale=np.maximum(y.std(0),np.array([.005]*3+[.05]*6))
    model.target_mean.copy_(torch.tensor(mean,device=device));model.target_scale.copy_(torch.tensor(scale,device=device))
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    best=float('inf');history=[]
    for epoch in range(epochs):
        model.train();losses=[]
        order=rng.permutation(len(x))
        for start in range(0,len(order),batch_size):
            ids=order[start:start+batch_size]
            target=(torch.as_tensor(y[ids],device=device)-model.target_mean)/model.target_scale
            loss=(model(torch.as_tensor(x[ids],device=device))-target).square().mean()
            optimizer.zero_grad();loss.backward();optimizer.step();losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            predicted=torch.cat([model.predict(torch.as_tensor(vx[i:i+batch_size],device=device)).cpu() for i in range(0,len(vx),batch_size)]).numpy()
        score=float(np.mean(((predicted-vy)/scale)**2))
        metrics=dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_loss=score,
            translation_mean_mm=float(np.linalg.norm(predicted[:,:3]-vy[:,:3],axis=1).mean()*1000))
        history.append(metrics)
        if score<best:
            best=score
            torch.save(dict(version=S1_VERSION,model=model.state_dict(),transfer_sha256=meta['schema']['transfer_sha256'],
                training_seeds=[r[0]['seed'] for r in train],validation_seeds=[r[0]['seed'] for r in val],
                dataset_sha256=hashlib.sha256((dataset/'dataset.json').read_bytes()).hexdigest(),selected_epoch=epoch+1),output/'system1.pt')
        print(json.dumps(metrics),flush=True)
    state=torch.load(output/'system1.pt',map_location=device,weights_only=True);model.load_state_dict(state['model'])
    with torch.inference_mode():
        pred=torch.cat([model.predict(torch.as_tensor(vx[i:i+batch_size],device=device)).cpu() for i in range(0,len(vx),batch_size)]).numpy()
    angular=[];invalid=0
    for p,t in zip(pred,vy):
        try:angular.append(float(np.rad2deg(np.linalg.norm(log_rotation(decode_pose(p)[:3,:3].T@decode_pose(t)[:3,:3])))))
        except ValueError:invalid+=1
    report=dict(history=history,selected_epoch=state['selected_epoch'],validation_frames=len(vy),invalid_rotations=invalid,
        validation_translation_mean_mm=float(np.linalg.norm(pred[:,:3]-vy[:,:3],axis=1).mean()*1000),
        validation_rotation_mean_deg=float(np.mean(angular)) if angular else None,
        scope='supervised validation only; no claim of insertion success or sim2real')
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
