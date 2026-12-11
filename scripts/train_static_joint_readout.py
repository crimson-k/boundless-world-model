
"""Train a static joint readout on one clean-latent group at a time."""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from scripts.train_latent_joint_readout import Projection,axis_rotation,quat_matrix,metrics_for_wrists
from wan_video_action.latent_joint_readout import LatentJointReadout,JOINT_NAMES,LANDMARKS

ARCHIVE=Path('/data1/common_data/RoboTwin2.0/dataset')

def nominal(task,episode):
    return ARCHIVE/task/'aloha-agilex_clean_50/data'/f'episode{episode}.hdf5'

def chain(proj,side):
    x,r=proj.origin(f'{side}_base_joint')
    links=[]
    for i in range(1,7):
        name=f'{side}_joint{i}'
        joint=proj.joints[name]
        p,R=proj.origin(name)
        a=np.fromstring(joint.find('axis').get('xyz'),sep=' ')
        limits=joint.find('limit')
        links.append((p,R,a,float(limits.get('lower')),float(limits.get('upper'))))
    return proj.base_R@x+proj.base,proj.base_R@r,links

def fk(q,model):
    p,R,links=model
    p=np.repeat(p[None],len(q),axis=0)
    R=np.repeat(R[None],len(q),axis=0)
    pivots=[];axes=[]
    for i,(origin,rot,a,*_) in enumerate(links):
        p=p+R@origin;R=R@rot
        pivots.append(p);axes.append(R@a)
        R=R@axis_rotation(a,q[:,i])
    a=np.stack(axes,1)
    J=np.concatenate([np.cross(a,p[:,None,:]-np.stack(pivots,1)),a*.12],axis=-1).transpose(0,2,1)
    return p,R,J

def fit(q,model,position,rotation):
    lo=np.asarray([x[-2] for x in model[2]])
    hi=np.asarray([x[-1] for x in model[2]])
    q=np.clip(q,lo,hi);prior=q.copy();eye=np.eye(6)
    for _ in range(55):
        p,R,J=fk(q,model)
        w=.5*np.cross(R.transpose(0,2,1),rotation.transpose(0,2,1)).sum(1)
        error=np.concatenate((position-p,w*.12),axis=1)
        jt=J.transpose(0,2,1)
        delta=np.linalg.solve(jt@J+.000035*eye,
            (np.einsum('nij,nj->ni',jt,error)+.000002*(prior-q))[...,None])[...,0]
        q=np.clip(q+np.clip(delta,-.15,.15),lo,hi)
    p,R,_=fk(q,model)
    dr=rotation@R.transpose(0,2,1)
    angle=np.arccos(np.clip((np.trace(dr,axis1=1,axis2=2)-1)*.5,-1,1))
    return q,np.linalg.norm(p-position,axis=1),angle

def failure(proj,dataset,row,parent):
    wrists=[];directions=[];joints=[];verified=[];residual=[]
    with np.load(dataset/row['reward']) as log,h5py.File(nominal(*parent)) as source:
        poses=log['wrist_pose'].astype(float)
        aperture=log['gripper_aperture'];n=len(poses)
        K=np.repeat(source['observation/head_camera/intrinsic_cv'][0][None],n,0)
        E=np.repeat(source['observation/head_camera/extrinsic_cv'][0][None],n,0)
        for k,(name,side) in enumerate((('left','fl'),('right','fr'))):
            seed=source[f'joint_action/{name}_arm'][:]
            actual=poses[:,k,:3]
            R=np.stack([quat_matrix(x[3:]) for x in poses[:,k]])@np.diag([1,-1,-1])
            q,error,angle=fit(seed[np.minimum(np.arange(n),len(seed)-1)],chain(proj,side),actual,R)
            p,a=proj.arm(side,q,aperture[:,k])
            p[:,5]=actual;a[:,5]=actual+R@np.array([0.,.035,0.])
            lo,hi=proj.gripper_scale
            for j in (7,8):
                key=f'{side}_joint{j}';offset,rot=proj.origin(key);spec=proj.joints[key]
                axis=np.fromstring(spec.find('axis').get('xyz'),sep=' ')
                lim=spec.find('limit')
                slide=np.clip(lo+aperture[:,k]*(hi-lo),float(lim.get('lower')),float(lim.get('upper')))
                local=offset+slide[:,None]*axis+rot@proj.tip[j]
                p[:,j-1]=actual+np.einsum('nij,nj->ni',R,local)
            joints.append(p);directions.append(a);wrists.append(actual)
            verified.append((error<=.006)&(angle<=np.deg2rad(6)));residual.append(error)
    x,v=proj.camera(np.concatenate(joints+directions,axis=1),K,E)
    w,wv=proj.camera(np.stack(wrists,axis=1),K,E)
    trusted=np.ones(v.shape,dtype=bool)
    for i in range(2):
        trusted[:,i*8:i*8+5]=verified[i][:,None]
        trusted[:,16+i*6:16+i*6+5]=verified[i][:,None]
    return x,v,w,wv,trusted,np.stack(residual,axis=1)

def prepare(args):
    proj=Projection(args.assets)
    rows={};parents={}
    for split in ('train','test'):
        meta=args.dataset/f'metadata_{split}.jsonl'
        idx=json.loads((args.cache/f'metadata_{split}'/'manifest.json').read_text())
        assert idx['metadata_sha256']==hashlib.sha256(meta.read_bytes()).hexdigest()
        rows[split]=list(map(json.loads,meta.read_text().splitlines()))
        for r in rows[split]:
            if r['video'] in parents:continue
            m=json.loads((args.dataset/r['annotation']).read_text())['source']
            value=m.get('source_episode',m.get('original_episode'))
            assert value is not None,r
            parents[r['video']]=(r['task'],int(value))
    held={parents[r['video']] for r in rows['test']}
    allowed={parents[r['video']] for r in rows['train']}-held
    val=set();rng=np.random.default_rng(5131)
    for task in sorted({x[0] for x in allowed}):
        g=sorted(n for n in allowed if n[0]==task)
        val.update(g[k] for k in rng.choice(len(g),size=max(2,len(g)//8),replace=False))
    episodes={};samples=defaultdict(list)
    for split,records in rows.items():
        for i,row in enumerate(records):
            vid=row['video'];p=parents[vid];kind=row['trajectory_kind']
            if split=='train' and p in held:continue
            section='test' if split=='test' else 'validation' if p in val else 'train'
            if vid not in episodes:
                if kind=='clean':
                    x,v,w,wv=proj.episode(nominal(*p));x[:,[5,13]]=w;v[:,[5,13]]=wv
                    episodes[vid]=x,v,w,wv,np.ones(v.shape,dtype=bool),None
                else:episodes[vid]=failure(proj,args.dataset,row,p)
            x,v,w,wv,u,_=episodes[vid]
            c=args.cache/f'metadata_{split}'/f'{i:06d}.pt'
            packet=torch.load(c,weights_only=True,map_location='cpu',mmap=True)
            ids=np.asarray(packet['frame_indices'][9:]).reshape(18,4)
            z=packet['input_latents'][0,:,3:].permute(1,0,2,3)
            assert z.shape==(18,48,15,20)
            samples[section,kind].append((z,x[ids],v[ids],w[ids],wv[ids],u[ids],vid))
    data={}
    for key,items in samples.items():
        x,y,v,w,wv,u,vid=zip(*items)
        data[key]=dict(x=torch.cat(x),xy=torch.from_numpy(np.concatenate(y)),
            present=torch.from_numpy(np.concatenate(v)),wrist=torch.from_numpy(np.concatenate(w)),
            wrist_present=torch.from_numpy(np.concatenate(wv)),usable=torch.from_numpy(np.concatenate(u)),episodes=len(set(vid)))
        print('data',key,len(x),'windows',len(set(vid)),'episodes',len(x)*18,'groups',flush=True)
    err=np.concatenate([v[-1].reshape(-1) for v in episodes.values() if v[-1] is not None])
    recon={'wrist_fit_mm_p50_p90_p95_p99':(np.quantile(err,[.5,.9,.95,.99])*1000).tolist(),
           'wrist_fit_within_6mm':float((err<=.006).mean())}
    (args.output/'reconstruction.json').write_text(json.dumps(recon,indent=2))
    print('reconstruction',json.dumps(recon),flush=True)
    return data

def evaluate(model,data,batch):
    model.eval();xs=[];ps=[]
    with torch.inference_mode():
        for x in data['x'].split(batch):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                a,b,_=model(x[:,:,None].cuda())
            xs.append(a[:,0].cpu());ps.append(b[:,0].cpu())
    x,p=torch.cat(xs),torch.cat(ps)
    v,u=data['present'],data['usable'];a=p.sigmoid()>=.5;e=(x-data['xy']).norm(dim=-1)
    def group(i):
        yes=v[...,i]&u[...,i];hit=yes&a[...,i];outside=(~v[...,i])&u[...,i]
        return dict(visible=int(yes.sum()),detected=int(hit.sum()),outside=int(outside.sum()),
                    false_positive=int((outside&a[...,i]).sum()),unusable=int((~u[...,i]).sum()),
                    median_px=float(e[...,i][hit].median()) if hit.any() else None,
                    **{f'pck{k}':float(((e[...,i]<=k)&hit).sum()/yes.sum()) if yes.any() else None for k in (3,5,10)})
    return dict(joints=group(slice(0,16)),direction=group(slice(16,None)),
                per_joint={k:group(i) for i,k in enumerate(JOINT_NAMES)},
                actual_wrist=metrics_for_wrists(x,p,data['wrist'],data['wrist_present']),episodes=data['episodes'])

def main():
    parser=argparse.ArgumentParser()
    for n in ('dataset','cache','assets','output'):parser.add_argument(n,type=Path)
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch',type=int,default=160)
    args=parser.parse_args()
    torch.manual_seed(7133);torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=True
    data=prepare(args);kinds=('clean','perturbed')
    training={k:torch.cat([data['train',kind][k] for kind in kinds]).cuda() for k in ('x','xy','present','usable')}
    sample=training['x'][::64].float()
    model=LatentJointReadout(temporal_context=False).cuda()
    model.mean.copy_(sample.mean((0,2,3))[None,:,None,None,None])
    model.std.copy_(sample.std((0,2,3)).clamp_min(.05)[None,:,None,None,None])
    opt=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=.01,fused=True)
    best=float('-inf')
    for epoch in range(1,args.epochs+1):
        model.train()
        for ids in torch.randperm(len(training['x']),device='cuda').split(args.batch):
            x=training['x'][ids];y=training['xy'][ids];v=training['present'][ids];u=training['usable'][ids]
            dx,dy=torch.randint(-1,2,(2,)).tolist()
            x=torch.roll(x,(dy,dx),(-2,-1))
            if dx:x[...,0 if dx>0 else -1]=0
            if dy:x[...,(0 if dy>0 else -1),:]=0
            y=y+y.new_tensor([16*dx,16*dy])
            v=v&(y[...,0]>=0)&(y[...,0]<320)&(y[...,1]>=0)&(y[...,1]<240)
            x=x+torch.randn_like(x)*.07
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred,presence,heat=model(x[:,:,None])
            pred,presence,heat=pred[:,0],presence[:,0],heat[:,0]
            sq=(model.pixel_grid-y[...,None,:]).square().sum(-1)
            soft=(-sq/(2*10**2)).softmax(-1)
            h=-(soft*heat.log_softmax(-1)).sum(-1)
            c=F.smooth_l1_loss(pred,y,reduction='none',beta=8).sum(-1)/16
            valid=v&u
            loss=(valid*(c+h)).sum()/valid.sum().clamp_min(1)
            loss+=(u*F.binary_cross_entropy_with_logits(presence,v.float(),reduction='none')).sum()/u.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if epoch%2 and epoch!=args.epochs:continue
        val={k:evaluate(model,data['validation',k],args.batch) for k in kinds}
        m=val['perturbed']['joints'];rate=m['pck5']-.25*m['false_positive']/max(1,m['outside'])
        print('epoch',epoch,{k:val[k]['joints']['pck5'] for k in kinds},flush=True)
        if rate>best:
            best=rate
            torch.save(dict(state_dict=model.state_dict(),model_kwargs=dict(channels=80,temporal_context=False),
                landmarks=LANDMARKS,selected_epoch=epoch,visibility_threshold=.5,future_history_groups=3),args.output/'joint_readout.pt')
            (args.output/'validation.json').write_text(json.dumps(val,indent=2))
    trained=torch.load(args.output/'joint_readout.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(trained['state_dict'])
    result={k:evaluate(model,data['test',k],args.batch) for k in kinds}
    (args.output/'heldout_gt_metrics.json').write_text(json.dumps(result,indent=2))
    print('TEST',json.dumps({k:result[k]['joints'] for k in kinds}),flush=True)
    print('ACTUAL_WRISTS',json.dumps({k:result[k]['actual_wrist'] for k in kinds}),flush=True)

if __name__=='__main__':
    main()
