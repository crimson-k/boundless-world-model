"""Train the frozen-latent five-event readout on verified RoboTwin windows."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wan_video_action.data.event_targets import project, read_targets
from wan_video_action.stage2_reward import LatentRewardModel, OBJECT_SLOTS

SEED = 87219
EVENTS = ('lift', 'transport', 'attached_left', 'attached_right', 'object_stability')
DEVICE = 'cuda'


def load_split(data, cache, split):
    name = 'metadata_' + split
    meta = data / (name + '.jsonl')
    folder = cache / name
    manifest = json.loads((folder / 'manifest.json').read_text())
    assert hashlib.sha256(meta.read_bytes()).hexdigest() == manifest['metadata_sha256']
    rows = list(map(json.loads, meta.open()))
    clips, seen = {}, set()
    out = {k: [] for k in ('x','y','ap','xy','present','unique','failure')}
    for i, row in enumerate(rows):
        video = row['video']
        if video not in clips:
            clips[video] = read_targets(data / row['reward'])
        ev, att, ap, xy, slots = clips[video]
        win = torch.load(folder / f'{i:06d}.pt', map_location='cpu', weights_only=True)
        x = win['input_latents'][0].transpose(0, 1).contiguous()
        indices = np.array(win['frame_indices'])
        groups = [indices[:1], *indices[1:].reshape(-1, 4)]
        ends = [g[-1] for g in groups]
        assert x.shape == (21,48,15,20) and len(groups)==len(x)
        y = np.zeros((len(groups),6,5), np.float32)
        pres = np.zeros(6, bool)
        pres[slots] = True
        flags = []
        for t,g in enumerate(groups):
            key = (video, tuple(g.tolist()))
            flags.append(key not in seen)
            seen.add(key)
            e = ev[g].any(0)
            y[t,slots] = np.column_stack((e[:,0], e[:,1], att[g[-1]], e[:,2]))
        out['x'].append(x)
        for k,v in [('y', y),('ap', ap[ends]),('xy',xy[ends]),('present',pres),('unique',flags),('failure', not row['task_success'])]:
            out[k].append(torch.as_tensor(v))
    assert len(clips)==(400 if split=='train' else 100)
    print(split, len(clips), len(rows), len(seen),flush=True)
    return {k:torch.stack(v).to(DEVICE) for k,v in out.items()},set(clips)


def loc_batch(net, part, w, t):
    x = part['x'][w,t].float()
    prev = part['x'][w,(t-1).clamp_min(0)].float()
    pred,logit = net(torch.cat((x,x-prev),1))
    truth = part['xy'][w,t]
    present = part['present'][w]
    visible = torch.cat((present,torch.ones_like(present[:,:2])),1) & (truth.abs() <= 1).all(-1)
    loc = F.smooth_l1_loss(pred[visible],truth[visible],beta=.07)
    return loc + .15 * F.binary_cross_entropy_with_logits(logit,present.float())


def train_locator(model,tr,va):
    net=model.locator
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    best=float('inf')
    for epoch in range(36):
        for _ in range(20):
            w=torch.randint(len(tr['x']),(96,),device=DEVICE)
            t=torch.randint(21,(96,),device=DEVICE)
            loss=loc_batch(net,tr,w,t)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():
            ws,ts=va['unique'].nonzero(as_tuple=True)
            ws,ts=ws[::4],ts[::4]
            val=np.mean([loc_batch(net,va,w,t).item() for w,t in zip(ws.split(128),ts.split(128))])
        if val<best:
            best=val;best_state=copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    net.requires_grad_(False)
    print('locator validation loss',best,flush=True)


@torch.no_grad()
def features(model,part):
    pieces={k:[] for k in ('context','local','anchor','wrist','presence')}
    def hook(k):
        def save(_,args):
            pieces[k].append(args[0].detach().half())
        return save
    def gate(_,args):
        pieces['local'].append(args[0].detach().half())
        pieces['anchor'].append(args[1].detach().half())
    def locate(_,args,result):
        pieces['presence'].append(result[1].sigmoid().detach())
    handles=[model.context_xy.register_forward_pre_hook(hook('context')),model.motion_gate.register_forward_pre_hook(gate),model.aperture.register_forward_pre_hook(hook('wrist')),model.locator.register_forward_hook(locate)]
    for batch in part['x'].split(12):
        model(batch.transpose(1,2))
    for h in handles:h.remove()
    n=len(part['x'])
    for k,shape in [('context',(6,21,1538)),('local',(6,21,768)),('anchor',(6,21,768)),('wrist',(21,2,48,7,7)),('presence',(21,6))]:
        part[k]=torch.cat(pieces[k]).reshape(n,*shape)


def predict(model,p,idx):
    ctx=p['context'][idx].flatten(0,1).float()
    c=model.context_xy(ctx)
    g=model.motion_gate(p['local'][idx].flatten(0,1).float(),p['anchor'][idx].flatten(0,1).float())
    obj=torch.stack((c[...,0],g[...,1],c[...,2],c[...,3],g[...,4]),-1)
    obj=obj.reshape(len(idx),6,21,5).transpose(1,2)*p['presence'][idx].unsqueeze(-1)
    ap=model.aperture(p['wrist'][idx].flatten(0,2).float()).sigmoid().reshape(len(idx),21,2)
    return obj,ap


@torch.no_grad()
def assess(model,p):
    idx=torch.arange(len(p['x']),device=DEVICE)
    pairs=[predict(model,p,i) for i in idx.split(24)]
    o,a=[torch.cat(z) for z in zip(*pairs)]
    reports={}
    for name,subset in [('all',torch.ones_like(p['failure'])),('failures',p['failure']),('successes',~p['failure'])]:
        groups=p['unique'] & subset[:,None]
        mask=groups[:,:,None] & p['present'][:,None,:]
        pred=o[mask]>=.5;truth=p['y'][mask].bool()
        pred_ap=a[groups]>=.5;truth_ap=p['ap'][groups]>=.5
        def score(pr,gt):
            tp=int((pr & gt).sum());fp=int((pr&~gt).sum());fn=int((~pr & gt).sum())
            return 2*tp/max(1,2*tp+fp+fn)
        raw=[score(pred[:,j],truth[:,j]) for j in range(5)]
        af=score(pred_ap,truth_ap)
        f1=dict(lift=raw[0],transport=raw[1],attachment=score(pred[:,2:4],truth[:,2:4]),object_stability=raw[4],aperture=af)
        obj_ok=((o>=.5)==p['y'].bool()).all(-1) | ~p['present'][:,None,:]
        all_ok=obj_ok.all(-1)&((a>=.5)==(p['ap']>=.5)).all(-1)
        reports[name]=dict(groups=int(groups.sum()),f1=f1,macro_f1=float(np.mean(list(f1.values()))),group_exact=float(all_ok[groups].float().mean()))
    return reports


def main(args):
    torch.manual_seed(SEED);torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    tr,tv=load_split(args.data,args.cache,'train');va,vv=load_split(args.data,args.cache,'test')
    assert not tv&vv
    model=LatentRewardModel((15,20)).to(DEVICE)
    train_locator(model,tr,va)
    features(model,tr);features(model,va)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0006,weight_decay=.01)
    best=-1;history=[]
    for epoch in range(1,81):
        model.train()
        for i in torch.randperm(len(tr['x']),device=DEVICE).split(24):
            o,a=predict(model,tr,i)
            mask=tr['present'][i,None,:].expand(-1,21,-1)
            loss=F.binary_cross_entropy(o[mask].clamp(1e-6,1-1e-6),tr['y'][i][mask])+F.mse_loss(a,tr['ap'][i].float())
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        model.eval()
        report=assess(model,va);value=report['all']['macro_f1']
        history.append(dict(epoch=epoch,macro_f1=value))
        if value>best:
            best=value;best_epoch=epoch;best_report=report
            state=copy.deepcopy(model.state_dict())
        if epoch%5==0:print(epoch,value,best,flush=True)
        if epoch-best_epoch>=12:break
    model.load_state_dict(state);model.eval()
    bundle={k:getattr(model,k).cpu().state_dict() for k in ('locator','context_xy','motion_gate','aperture')}
    bundle.update(spatial_shape=[15,20],event_names=list(EVENTS),aperture_targets=['left','right'],seed=SEED)
    args.output.mkdir(exist_ok=True,parents=True)
    tmp=args.output/'reward_model_v1.pending.pt'
    torch.save(bundle,tmp)
    test=LatentRewardModel.from_bundle(tmp).cuda();example=va['x'][0:1].transpose(1,2).float().detach().requires_grad_(True)
    got=test(example);assert got.shape==(1,21,32)
    grad=torch.autograd.grad(got[:,3:].sum(),example)[0]
    assert torch.isfinite(grad).all() and grad.abs().sum()>0
    idx=torch.tensor([0],device=DEVICE);obj,ap=predict(test,va,idx)
    ref=torch.cat((obj.flatten(2),ap),-1);assert (ref-got).abs().max()<.006
    summary=dict(dataset=str(args.data),cache=str(args.cache),seed=SEED,train_videos=400,validation_videos=100,event_names=list(EVENTS),aperture_targets=['left','right'],best_epoch=best_epoch,threshold=.5,validation=best_report,history=history)
    (args.output/'validation.json').write_text(json.dumps(summary,indent=2))
    tmp.replace(args.output/'reward_model_v1.pt')
    print(json.dumps(best_report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('data','cache','output'):parser.add_argument('--'+key,required=True,type=Path)
    main(parser.parse_args())
