
"""Fit a pose readout on the existing successful-video latent cache."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import torch
import yaml
from torch.nn import functional as F

from wan_video_action.latent_joint_readout import JOINT_NAMES, LANDMARKS, LatentJointReadout


def axis_rotation(axis, angle):
    x,y,z=np.asarray(axis,dtype=float)
    skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    value=np.asarray(angle,dtype=float)[...,None,None]
    return np.eye(3)+np.sin(value)*skew+(1-np.cos(value))*(skew@skew)


def quat_matrix(quaternion):
    w,x,y,z=quaternion/np.linalg.norm(quaternion)
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])


class Projection:
    def __init__(self, assets):
        self.joints = {j.get('name'):j for j in ET.parse(assets/'arx5_description_isaac.urdf').findall('joint')}
        config = yaml.safe_load((assets/'config.yml').read_text())
        pose = np.asarray(config['robot_pose'][0],float)
        self.base = pose[:3]
        self.base_R = quat_matrix(pose[3:])
        self.gripper_scale = config['gripper_scale']
        tri = np.dtype([('normal','<f4',3),('vertices','<f4',(3,3)),('attribute','<u2')])
        self.tip={}
        for i in (7,8):
            vertices=np.fromfile(assets/f'link{i}.STL',dtype=tri,offset=84)['vertices'].reshape(-1,3)
            self.tip[i]=vertices[vertices[:,0]>=np.quantile(vertices[:,0],.9)].mean(0)

    def origin(self, name):
        el=self.joints[name].find('origin')
        roll,pitch,yaw=np.fromstring(el.get('rpy'),sep=' ')
        rx=axis_rotation((1,0,0),roll); ry=axis_rotation((0,1,0),pitch); rz=axis_rotation((0,0,1),yaw)
        return np.fromstring(el.get('xyz'),sep=' '),rz@ry@rx

    def arm(self, side, q, opening):
        n=len(q)
        x,r=self.origin(f'{side}_base_joint')
        p=np.tile(self.base_R@x+self.base,(n,1))
        R=np.tile(self.base_R@r,(n,1,1))
        joints, directions=[],[]
        for i in range(1,7):
            name=f'{side}_joint{i}'
            x,r=self.origin(name)
            axis=np.fromstring(self.joints[name].find('axis').get('xyz'),sep=' ')
            p=p+R@x
            R=R@r@axis_rotation(axis,q[:,i-1])
            joints.append(p)
            directions.append(p+R@(np.eye(3)[np.argmin(np.abs(axis))]*.035))
        lo,hi=self.gripper_scale
        for i in (7,8):
            name=f'{side}_joint{i}';x,r=self.origin(name)
            joint=self.joints[name];lim=joint.find('limit')
            axis=np.fromstring(joint.find('axis').get('xyz'),sep=' ')
            shift=np.clip(lo+opening*(hi-lo),float(lim.get('lower')),float(lim.get('upper')))
            local=x+shift[:,None]*axis+r@self.tip[i]
            joints.append(p+np.einsum('nij,nj->ni',R,local))
        return np.stack(joints,1),np.stack(directions,1)

    @staticmethod
    def camera(world,K,E):
        xyz=np.einsum('tij,tnj->tni',E[:,:,:3],world)+E[:,:,3][:,None,:]
        pixel=np.einsum('tij,tnj->tni',K,xyz)
        xy=np.divide(pixel[:,:,:2],pixel[:,:,2:3],out=np.zeros_like(pixel[:,:,:2]),where=xyz[:,:,2:3]>.02)
        valid=(xyz[:,:,2]>.02)&(xy[:,:,0]>=0)&(xy[:,:,0]<320)&(xy[:,:,1]>=0)&(xy[:,:,1]<240)
        return xy.astype(np.float32),valid

    def episode(self, h5):
        groups=[]; directions=[]; wrists=[]
        with h5py.File(h5) as raw:
            for arm,side in (('left','fl'),('right','fr')):
                joints,axes=self.arm(side,raw[f'joint_action/{arm}_arm'][:],raw[f'joint_action/{arm}_gripper'][:])
                groups.append(joints);directions.append(axes)
                wrists.append(raw[f'endpose/{arm}_endpose'][:,:3])
            K=raw['observation/head_camera/intrinsic_cv'][:]
            E=raw['observation/head_camera/extrinsic_cv'][:]
        xy,in_frame=self.camera(np.concatenate(groups+directions,axis=1),K,E)
        real,real_valid=self.camera(np.stack(wrists,axis=1),K,E)
        return xy,in_frame,real,real_valid


def prepare(args):
    proj=Projection(args.assets)
    rows={}
    rng=np.random.default_rng(1721)
    val_videos=set()
    train_meta=args.dataset/'metadata_train.jsonl'
    train=list(map(json.loads,train_meta.read_text().splitlines()))
    train=[row for row in train if row['trajectory_kind']=='clean']
    for task in sorted({row['task'] for row in train}):
        ids=sorted({row['video'] for row in train if row['task']==task})
        val_videos.update(rng.choice(ids,size=4,replace=False))
    train_videos={row['video'] for row in train}-val_videos
    for split in ('train','test'):
        meta=args.dataset/f'metadata_{split}.jsonl'
        leaves=args.cache/f'metadata_{split}'
        index=json.loads((leaves/'manifest.json').read_text())
        assert index['metadata_sha256']==hashlib.sha256(meta.read_bytes()).hexdigest()
        for i,row in enumerate(map(json.loads,meta.read_text().splitlines())):
            if row['trajectory_kind']!='clean':continue
            section='test' if split=='test' else 'validation' if row['video'] in val_videos else 'train'
            rows.setdefault(section,[]).append((row,leaves/f'{i:06d}.pt'))
    assert not train_videos&val_videos
    episodes={}
    result={}
    for name,items in rows.items():
        windows=[]; xy=[]; targets=[]; real=[]; real_valid=[]; records=[]
        for row,cache in items:
            vid=row['video']
            if vid not in episodes:
                tag=json.loads((args.dataset/row['annotation']).read_text())
                episodes[vid]=proj.episode(tag['source']['native_camera_hdf5'])
            rawx,valid,wrist,wrist_valid=episodes[vid]
            data=torch.load(cache,map_location='cpu',mmap=True,weights_only=True)
            frames=np.asarray(data['frame_indices'],dtype=int)
            assert len(frames)==81
            indices=frames[9:].reshape(18,4)
            x=data['input_latents']
            assert x.shape==(1,48,21,15,20),x.shape
            windows.append(x[0])
            xy.append(rawx[indices])
            targets.append(valid[indices])
            real.append(wrist[indices])
            real_valid.append(wrist_valid[indices])
            records.append(dict(video=vid,task=row['task'],episode=row['source_episode_index'],
                                frame_indices=frames.tolist(),cache=str(cache),action=row['action']))
        result[name]=dict(x=torch.stack(windows),xy=torch.tensor(np.asarray(xy)),present=torch.tensor(np.asarray(targets)),
                          wrist=torch.tensor(np.asarray(real)),wrist_present=torch.tensor(np.asarray(real_valid)),rows=records)
        print(name,len(items),'windows',len({r['video'] for r in records}),'episodes',flush=True)
    return result


def metrics(xy,present,target,valid):
    error=(xy-target).norm(dim=-1)
    active=present.sigmoid()>=.5
    def bucket(e,a,v):
        hits=(a & v)
        return dict(visible=int(v.sum()),detected=int(hits.sum()),
                    false_positive=int((a & ~v).sum()),outside=int((~v).sum()),
                    median_px=float(e[hits].median()) if hits.any() else None,
                    pck3=float(((e<=3)&hits).sum()/v.sum()) if v.any() else None,
                    pck5=float(((e<=5)&hits).sum()/v.sum()) if v.any() else None,
                    pck10=float(((e<=10)&hits).sum()/v.sum()) if v.any() else None)
    return dict(joints=bucket(error[...,:16],active[...,:16],valid[...,:16]),
                direction=bucket(error[...,16:],active[...,16:],valid[...,16:]),
                per_joint={k:bucket(error[...,i],active[...,i],valid[...,i]) for i,k in enumerate(JOINT_NAMES)})


def evaluate(model,data,device,batch_size):
    preds=[]; raw=[]
    model.eval()
    with torch.inference_mode():
        for x in data['x'].split(batch_size):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                xy,p,_=model(x.to(device))
            preds.append(xy[:,3:].cpu())
            raw.append(p[:,3:].cpu())
    xy,p=torch.cat(preds),torch.cat(raw)
    result=metrics(xy,p,data['xy'],data['present'])
    result['actual_wrist']=metrics_for_wrists(xy,p,data['wrist'],data['wrist_present'])
    return result


def metrics_for_wrists(xy,p,target,valid):
    joints=xy[...,[5,13],:]
    active=(p[...,[5,13]].sigmoid()>=.5)&valid
    error=(joints-target).norm(dim=-1)
    return {'count':int(valid.sum()),'detected':int(active.sum()),
            'median_px':float(error[active].median()) if active.any() else None,
            'pck5':float(((error<=5)&active).sum()/valid.sum()) if valid.any() else None}


def main():
    ap=argparse.ArgumentParser()
    for name in ('dataset','cache','assets','output'):
        ap.add_argument(name,type=Path)
    ap.add_argument('--epochs',type=int,default=20)
    ap.add_argument('--initialize',type=Path)
    ap.add_argument('--learning-rate',type=float,default=5e-4)
    ap.add_argument('--batch-size',type=int,default=8)
    args=ap.parse_args()
    torch.manual_seed(1721)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=True
    data=prepare(args)
    train=data['train']
    model=LatentJointReadout().cuda()
    probe=train['x'][:32].float()
    model.mean.copy_(probe.mean((0,2,3,4))[None,:,None,None,None])
    model.std.copy_(probe.std((0,2,3,4)).clamp_min(.05)[None,:,None,None,None])
    if args.initialize:
        initial=torch.load(args.initialize,weights_only=True,map_location='cpu')
        model.load_state_dict(initial['state_dict'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=.01,fused=True)
    best=-1
    out=args.output
    torch.save({'test_rows':data['test']['rows'],'landmarks':LANDMARKS},out/'heldout_windows.pt')
    for epoch in range(1,args.epochs+1):
        model.train(); totals=[]
        for indices in torch.randperm(len(train['x'])).split(args.batch_size):
            x=train['x'][indices].cuda()
            y=train['xy'][indices].cuda()
            v=train['present'][indices].cuda()
            # Move visual evidence and labels together, with a quiet filled border.
            dx,dy=torch.randint(-1,2,(2,)).tolist()
            x=torch.roll(x,(dy,dx),(-2,-1))
            if dx:x[...,0 if dx>0 else -1]=0
            if dy:x[...,(0 if dy>0 else -1),:]=0
            y=y+y.new_tensor((16*dx,16*dy))
            v=v&(y[...,0]>=0)&(y[...,0]<320)&(y[...,1]>=0)&(y[...,1]<240)
            x=x+torch.randn_like(x)*.07
            with torch.autocast('cuda',dtype=torch.bfloat16):
                xy,p,heat=model(x)
            xy,p,heat=xy[:,3:],p[:,3:],heat[:,3:]
            delta=(model.pixel_grid-y[...,None,:]).square().sum(-1)
            soft_target=(-delta/(2*10**2)).softmax(-1)
            heat_loss=-(soft_target*heat.log_softmax(-1)).sum(-1)
            ref=(F.smooth_l1_loss(xy,y,reduction='none',beta=8).sum(-1)/16)
            point_loss=(v*(heat_loss+ref)).sum()/v.sum().clamp_min(1)
            loss=point_loss+F.binary_cross_entropy_with_logits(p,v.float())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals.append(loss.detach())
        val=evaluate(model,data['validation'],'cuda',args.batch_size)
        v=val['joints']
        score=(v['pck5'] or 0)-.25*v['false_positive']/max(1,v['outside'])
        line=dict(epoch=epoch,loss=float(torch.stack(totals).mean()),**v)
        print(json.dumps(line),flush=True)
        if score>best:
            best=score
            torch.save({'state_dict':model.state_dict(),'model_kwargs':{'channels':80},
                        'landmarks':LANDMARKS,'selected_epoch':epoch,'visibility_threshold':.5,
                        'future_history_groups':3},out/'joint_readout.pt')
            (out/'validation.json').write_text(json.dumps(val,indent=2)+'\n')
    selected=torch.load(out/'joint_readout.pt',weights_only=True,map_location='cpu')
    model.load_state_dict(selected['state_dict'])
    result=evaluate(model,data['test'],'cuda',args.batch_size)
    (out/'heldout_gt_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print('TEST',json.dumps(result['joints']),flush=True)
    print('ACTUAL_WRISTS',json.dumps(result['actual_wrist']),flush=True)


if __name__=='__main__':
    main()
