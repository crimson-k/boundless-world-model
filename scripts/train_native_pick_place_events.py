"""Train a five-event reward readout on the 320 x 240 native RoboTwin clean latent cache."""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import train_pick_place_reward as tr
from wan_video_action.pick_place_event_reward_320 import RestReader, VolumeReader

DEVICE = 'cuda'



def metric(p,i,o,a):
    gt=p['y'][i].bool();m=p['present'][i,None,:,None]
    wrong=(((o>=.5)!=gt)&m).any(2);aw=((a>=.5)!=(p['ap'][i]>=.5)).any(-1)
    e=torch.stack((wrong[:,:,0],wrong[:,:,1],wrong[:,:,2:4].any(-1),wrong[:,:,4],aw),-1)
    res={}
    for k,s in [('all',torch.ones_like(p['failure'][i])),('failures',p['failure'][i]),('successes',~p['failure'][i])]:
        mask=p['unique'][i]&s[:,None]; errs=e[mask]
        res[k]=dict(n=len(errs),accuracy=(~errs).float().mean(0).tolist(),exact=float((~errs.any(1)).float().mean()))
    return res


@torch.no_grad()
def evaluate(m,p,ii):
    os=[];aps=[]
    for i in ii.split(16):
        o,a,_,_=m(p['x'][i]);os.append(o.sigmoid());aps.append(a.sigmoid())
    return torch.cat(os),torch.cat(aps)


def load_physics(p,split,data,cache):
    rows=list(map(json.loads,(data/f'metadata_{split}.jsonl').open()));bodies={};ret=[];hh=[]
    for i,r in enumerate(rows):
        if r['video'] not in bodies:
            with np.load(data/r['reward']) as z:
                slots=[tr.OBJECT_SLOTS.index(s.split('/')[0]) for s in z['target_ids'].tolist()]+[6,7]
                pose=np.concatenate([z['object_pose'],z['wrist_pose']],1)
                pos=pose[...,:3];q=pose[...,3:]
                # Quaternion sign is arbitrary; rotated basis vectors are continuous.
                basis=np.eye(3)[:2];vec=q[...,None,1:];qv=2*np.cross(vec,basis);axes=basis+q[...,None,:1]*qv+np.cross(vec,qv)
                n=len(z['event']);ix=np.arange(n);delta=pos[np.minimum(ix+2,n-1)]-pos[np.maximum(ix-2,0)]
                ph=np.zeros((n,8,18),np.float32);ph[:,slots,:3]=((pos-[0,0,.85])/.25).clip(-4,4);ph[:,slots,3:9]=axes.reshape(n,len(slots),6)
                ph[:,slots,9:12]=(delta/.025).clip(-2,2);ph[:,slots,12:15]=((pos-pos[:1])/.15).clip(-3,3)
                ph[:,slots[:-2],15]=z['table_support']|z['fixture_support']
                ph[:,slots[:-2],16:18]=z['gripper_contact_count']>0
                ph[:,6:,15]=z['gripper_aperture']
                bodies[r['video']]=ph
        idx=np.asarray(torch.load(cache/f'metadata_{split}'/f'{i:06d}.pt',weights_only=True)['frame_indices'])[::4]
        ret.append(bodies[r['video']][idx])
    p['physics']=torch.from_numpy(np.stack(ret)).cuda()


def frames(p,data,cache):
    rows=list(map(json.loads,(data/'metadata_train.jsonl').open()));episodes={}; ys=[]
    for i,r in enumerate(rows):
        if r['video'] not in episodes:
            ev,att,_,_,slots=tr.read_targets(data/r['reward']); all_y=np.zeros((len(ev),6,5),np.float32)
            all_y[:,slots]=np.concatenate((ev[:,:,:2],att,ev[:,:,2:3]),-1);episodes[r['video']]=all_y
        ix=np.array(torch.load(cache/'metadata_train'/f'{i:06d}.pt',weights_only=True)['frame_indices'])
        groups=np.concatenate((np.repeat(ix[:1],4).reshape(1,4),ix[1:].reshape(20,4)))
        ys.append(episodes[r['video']][groups].transpose(0,2,1,3))
    p['frames']=torch.from_numpy(np.stack(ys)).cuda()


def rest_truth(p,data,cache):
    rows=list(map(json.loads,(data/'metadata_train.jsonl').open()));episodes={};ys=[]
    for i,r in enumerate(rows):
        if r['video'] not in episodes:
            with np.load(data/r['reward']) as z:
                pose=z['object_pose'];n=len(pose);pos=pose[...,:3];quat=pose[...,3:]
                quat=quat/(np.linalg.norm(quat,axis=-1,keepdims=True)+1e-12)
                support=z['table_support']|z['fixture_support']
                if 'ground_support' in z:support|=z['ground_support']
                held=z['gripper_holds'].any(-1);features=[]
                for off in [-14,-7,0]:
                    idx=np.clip(np.arange(n)[:,None]+np.arange(15)[None,:]+off,0,n-1)
                    # Exact translational and angular diameters in a 15-frame neighborhood.
                    pts=pos[idx].transpose(0,2,1,3);q=quat[idx].transpose(0,2,1,3)
                    d=np.linalg.norm(pts[...,None,:]-pts[...,None,:,:],axis=-1).max(axis=(-1,-2))
                    dot=np.abs(q@q.swapaxes(-1,-2)).min(axis=(-1,-2)).clip(0,1);ang=2*np.arccos(dot)
                    features.extend([np.log1p(d/.002).clip(0,4)/2,np.log1p(ang/.05236).clip(0,4)/2,support[idx].mean(1),held[idx].mean(1)])
                features.extend([support.astype(float),held.astype(float)])
                slots=[tr.OBJECT_SLOTS.index(s.split('/')[0]) for s in z['target_ids'].tolist()]
                arr=np.zeros((n,6,14),np.float32);arr[:,slots]=np.stack(features,-1);episodes[r['video']]=arr
        ix=np.array(torch.load(cache/'metadata_train'/f'{i:06d}.pt',weights_only=True)['frame_indices'])[::4]
        ys.append(episodes[r['video']][ix])
    p['rest']=torch.from_numpy(np.stack(ys)).cuda()


def augment(x,xy):
    b,t,c,h,w=x.shape
    center=torch.rand(b,1,1,2,device=x.device)*2-1
    zoom=(torch.rand(b,1,1,1,device=x.device)-.5)*.13+1
    active=(torch.rand(b,1,1,1,device=x.device)>.28).float()
    center=center*active*.125;zoom=1+active*(zoom-1)
    affine=torch.zeros(b,2,3,device=x.device);affine[:,0,0]=zoom.flatten();affine[:,1,1]=zoom.flatten();affine[:,:,2]=center[:,0,0,:]
    grid=F.affine_grid(affine,(b,c,h,w),align_corners=False)
    y=F.grid_sample(x.reshape(b,t*c,h,w),grid,align_corners=False,padding_mode='border').reshape_as(x)
    return y,(xy-center)/zoom

def stratum_weights(data):
    rs=list(map(json.loads,(data/'metadata_train.jsonl').open())); lookup={}
    for r in rs:
        if r['video'] not in lookup:
            st=json.loads((data/r['annotation']).read_text()).get('branch','clean') if not r['task_success'] else 'clean'
            lookup[r['video']]=(r['task'],st,r['task_success'])
    freq=Counter(lookup.values()); weights=[.82 if r['task_success'] else min(3.,1.6*(12/freq[lookup[r['video']]])**.35) for r in rs]
    return torch.tensor(weights,device=DEVICE)


def fit_motion(p,ii,held,epochs,seed,reader_type):
    torch.manual_seed(seed); net=({'volume':VolumeReader,'rest':RestReader}[reader_type])().cuda(); opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.02)
    avg=torch.optim.swa_utils.AveragedModel(net,multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.975));top=-1;best=0
    for ep in range(1,epochs+1):
        net.train()
        if ep==24:
            for gp in opt.param_groups:gp['lr']*=.55
        if ep==40:
            for gp in opt.param_groups:gp['lr']*=.55
        for i in ii[torch.randperm(len(ii),device=DEVICE)].split(16):
            x=p['x'][i].float(); x=x*(1+.06*torch.randn_like(x[:,:1,:,:1,:1]))+.025*torch.randn_like(x[:,:1,:,:1,:1])
            x,xy=augment(x,p['xy'][i]);o,a,heat,aux=net(x);ph,fr=aux[:2];pres=p['present'][i,None,:].expand(-1,21,-1); mask=torch.cat((pres,torch.ones_like(pres[:,:,:2])),-1)
            w=p['stratum_weight'][i,None,None].expand_as(pres)[pres]
            y=p['y'][i][pres]; weights=torch.tensor([.8,1.,1.4,1.4,2.6],device=DEVICE)
            obj=(F.binary_cross_entropy_with_logits(o[pres],y,reduction='none')*weights*w[:,None]).mean()
            sub=(F.binary_cross_entropy_with_logits(fr[pres],p['frames'][i][pres],reduction='none')*weights*w[:,None,None]).mean()
            ap=F.binary_cross_entropy_with_logits(a,(p['ap'][i]>=.5).float())
            vis=mask&(xy.abs()<=1).all(-1)
            kernel=-((xy[...,None,:]-net.grid).square()*torch.tensor([100.,56.25],device=DEVICE)).sum(-1)
            loc=-(kernel.softmax(-1)[vis]*heat[vis].log_softmax(-1)).sum(-1).mean()
            v=p['physics'][i];phys=F.smooth_l1_loss(ph[mask][:,:15],v[mask][:,:15],beta=.1)
            phys+=F.binary_cross_entropy_with_logits(ph[:,:,:6,15:][pres],v[:,:,:6,15:][pres])
            evidence_loss=F.smooth_l1_loss(aux[2][pres],p['rest'][i][pres],beta=.10) if reader_type=='rest' else 0.
            loss=obj+.80*evidence_loss+.5*sub+.45*ap+.16*loc+.3*phys
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();avg.update_parameters(net)
        if held is not None:
            avg.eval();o,a=evaluate(avg,p,held); ac=metric(p,held,o,a)['failures']['accuracy']
            val=.7*min(ac)+.3*np.mean(ac)
            if val>top:top=val;best=ep
            if ep%5==0:print('internal',ep,ac,best,flush=True)
            if ep-best>=13:break
    return avg.module,best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=87220)
    parser.add_argument('--reader',choices=['volume','rest'],default='volume')
    parser.add_argument('--epochs',type=int,help='Refit all 400 videos for this many epochs; default selects using training scenes.')
    args=parser.parse_args()
    data,cache=args.dataset,args.cache
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32=True
    p,train_videos=tr.load_split(data,cache,'train')
    load_physics(p,'train',data,cache)
    frames(p,data,cache)
    if args.reader=='rest':rest_truth(p,data,cache)
    p['stratum_weight']=stratum_weights(data)
    rows=list(map(json.loads,(data/'metadata_train.jsonl').open()))
    by=defaultdict(set)
    for r in rows:by[r['task']].add(r['source_episode_index'])
    rng=random.Random(527)
    dev={(k,e) for k,orig in sorted(by.items()) for e in rng.sample(sorted(orig),8)}
    held=torch.tensor([(r['task'],r['source_episode_index']) in dev for r in rows],device=DEVICE)
    ii=torch.arange(len(rows),device=DEVICE)
    ep=args.epochs
    if ep is None:
        model,ep=fit_motion(p,ii[~held],ii[held],55,args.seed,args.reader)
        del model
    if ep<1:raise ValueError('epochs must be positive')
    model,_=fit_motion(p,ii,None,ep,args.seed,args.reader)
    del p
    model.eval()
    v,test_videos=tr.load_split(data,cache,'test')
    assert not train_videos.intersection(test_videos)
    ix=torch.arange(len(v['x']),device=DEVICE)
    o,a=evaluate(model,v,ix)
    results=metric(v,ix,o,a)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    temp=args.output.with_suffix('.partial')
    torch.save(dict(architecture='pick_place_five_event_320',reader_type=args.reader,state=model.cpu().state_dict(),seed=args.seed,epoch=ep,threshold=.5,spatial_shape=(15,20)),temp)
    temp.replace(args.output)
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
