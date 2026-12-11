"""Causal six-object position and appearance readout for clean Wan latents."""
import torch
from torch import nn
from torch.nn import functional as F

class TrajectoryReadout(nn.Module):
    def __init__(self, bundle):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(48,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU(),
                                  nn.Conv2d(64,48,3,padding=1),nn.GroupNorm(8,48),nn.GELU())
        self.maps = nn.Conv2d(48,6,1)
        self.load_state_dict(bundle["localizer"])
        spec = bundle["classifier"]
        self.register_buffer("mean",spec["mean"])
        self.register_buffer("std",spec["std"])
        self.register_buffer("threshold",torch.tensor(spec["track_threshold"]))
        self.register_buffer("identity",torch.eye(6))
        self.classifiers=nn.ModuleList()
        for state in spec["states"]:
            model=nn.Sequential(nn.Linear(len(self.mean)+6,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.12),nn.Linear(96,3))
            model.load_state_dict(state)
            self.classifiers.append(model)

    def forward(self,latents,grid):
        # [B,48,T,H,W] -> [B,T,6,H*W]. Track each object using its six latest reliable observations.
        b,_,t,h,w=latents.shape
        x=latents.transpose(1,2).reshape(b*t,48,h,w).float()
        heat=self.maps(self.stem(x)).flatten(2)
        prob=(heat*2).softmax(-1)
        xy=prob@grid
        spread=(prob@grid.square()-xy.square()).clamp_min(1e-10).sqrt()
        top=heat.topk(3).values
        local=prob@x.flatten(2).transpose(1,2)
        obs=torch.cat([xy,top,spread,local],-1).reshape(b,t,6,-1)
        times=x.new_full((b,6,6),-1)
        coords=x.new_zeros((b,6,6,2))
        features=[]
        for i in range(t):
            cur=obs[:,i]
            valid=cur[...,2]>self.threshold
            times=torch.where(valid[...,None],torch.cat([times[...,1:],torch.full_like(times[...,:1],i)],-1),times)
            coords=torch.where(valid[...,None,None],torch.cat([coords[...,1:,:],cur[...,:2].unsqueeze(-2)],-2),coords)
            seen=times>=0
            count=seen.sum(-1)
            mean_t=(times*seen).sum(-1)/count.clamp_min(1)
            dt=(times-mean_t[...,None])*seen
            velocity=(coords*dt[...,None]).sum(-2)/dt.square().sum(-1).clamp_min(1)[...,None]
            mean_xy=(coords*seen[...,None]).sum(-2)/count.clamp_min(1)[...,None]
            residual=(coords-mean_xy[...,None,:]-dt[...,None]*velocity[...,None,:])*seen[...,None]
            rms=(residual.square().sum((-1,-2))/(2*count.clamp_min(1))).clamp_min(1e-10).sqrt()
            last=coords[...,-1,:]; axis=last.abs().argmax(-1,keepdim=True)
            edge=last.gather(-1,axis); outward=edge.sign()*velocity.gather(-1,axis)
            span=times[...,-1]-times.masked_fill(~seen,i).amin(-1)
            scalars=torch.stack([(i-times[...,-1])/8,span.clamp_max(16)/16,edge.squeeze(-1).abs(),outward.squeeze(-1),rms,count/6],-1)
            track=torch.cat([last,velocity,scalars],-1)*seen.any(-1)[...,None]
            features.append(torch.cat([cur,obs[:,max(0,i-1),:,:7],obs[:,max(0,i-3),:,:7],track],-1))
        f=((torch.stack(features,1)-self.mean)/self.std).clamp(-6,6)
        f=torch.cat([f,self.identity.expand(b,t,-1,-1)],-1)
        states=torch.stack([head(f).softmax(-1) for head in self.classifiers]).mean(0)
        centers=xy.reshape(b,t,6,2).masked_fill((states.argmax(-1)!=0)[...,None],float("nan"))
        return states,centers
