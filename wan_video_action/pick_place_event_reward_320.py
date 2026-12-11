"""Five-event readout for native 320 x 240 RoboTwin video latents."""
import torch
from torch import nn
from torch.nn import functional as F
from .stage2_reward import LatentRewardModel

class Temporal(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.layers=nn.ModuleList(nn.Sequential(nn.Conv1d(h,h,3,padding=d,dilation=d),nn.GELU(),nn.Dropout(.12),nn.Conv1d(h,h,1)) for d in (1,2,4))
        self.norms=nn.ModuleList(nn.LayerNorm(h) for _ in self.layers)
    def forward(self,x):
        for net,norm in zip(self.layers,self.norms):
            x=norm(x+net(x.transpose(1,2)).transpose(1,2))
        return x

class MotionReader(nn.Module):
    def __init__(self, width=112):
        super().__init__()
        self.enc=nn.Sequential(nn.Conv2d(48,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU(),nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU())
        self.flatten=nn.Conv2d(64,24,1)
        self.heat=nn.Conv2d(64,8,1)
        self.global_fc=nn.Sequential(nn.Linear(64*4*5,width),nn.LayerNorm(width),nn.GELU())
        self.spatial=nn.Sequential(nn.Linear(24*5*5,width),nn.LayerNorm(width),nn.GELU())
        self.motion=nn.Sequential(nn.Linear(24*5*5,width),nn.LayerNorm(width),nn.GELU())
        self.query=nn.Embedding(8,16)
        self.time=nn.Sequential(nn.Linear(width*5+22,width),nn.LayerNorm(width),nn.GELU(),Temporal(width))
        self.pose=nn.Linear(width,18)
        self.relation=nn.Sequential(nn.Linear(width*4+6,width),nn.LayerNorm(width),nn.GELU(),Temporal(width))
        self.group=nn.Linear(width,5)
        self.frame=nn.Linear(width,5*4)
        self.ap=nn.Sequential(nn.Linear(width,width//2),nn.GELU(),nn.Linear(width//2,1))
        yy,xx=torch.meshgrid((torch.arange(15)+.5)*2/15-1,(torch.arange(20)+.5)*2/20-1,indexing='ij')
        self.register_buffer('grid',torch.stack([xx,yy],-1).reshape(300,2))
        yy,xx=torch.meshgrid(torch.linspace(-.38,.38,5),torch.linspace(-.285,.285,5),indexing='ij'); self.register_buffer('roi',torch.stack([xx,yy],-1))
    def forward(self,x):
        b,t=x.shape[:2]; h=self.enc(x.flatten(0,1).float())
        heat=self.heat(h).flatten(2); xy=(heat.softmax(-1)@self.grid).reshape(b,t,8,2)
        g=self.global_fc(F.adaptive_avg_pool2d(h,(4,5)).flatten(1)).reshape(b,t,1,-1)
        h=self.flatten(h).reshape(b,t,24,15,20)
        prev=torch.cat([h[:,:1],h[:,:-1]],1); nxt=torch.cat([h[:,1:],h[:,-1:]],1)
        def region(feat):return LatentRewardModel.crop(feat.flatten(0,1),xy.flatten(0,1),self.roi).reshape(b,t,8,-1)
        crop=region(h); dprev=region(h-prev); dnxt=region(nxt-h)
        anchor=torch.cat([h[:,:1].expand(-1,min(t,3),-1,-1,-1),h[:,:-3]],1)
        d3=region(h-anchor)
        side=self.query.weight.view(1,1,8,16).expand(b,t,-1,-1)
        coords=torch.cat([xy,xy.diff(dim=1,prepend=xy[:,:1]),xy.diff(dim=1,append=xy[:,-1:])],-1)
        f=torch.cat([self.spatial(crop),self.motion(dprev),self.motion(dnxt),self.motion(d3),g.expand(-1,-1,8,-1),coords,side],-1)
        f=self.time(f.transpose(1,2).reshape(b*8,t,-1)).reshape(b,8,t,-1).transpose(1,2)
        wrists=f[:,:,6:].flatten(2)[:,:,None].expand(-1,-1,6,-1)
        rel=(xy[:,:,:6,None]-xy[:,:,None,6:]).flatten(3)
        feat=torch.cat([f[:,:,:6],wrists,g.expand(-1,-1,6,-1),xy[:,:,:6],rel],-1)
        feat=self.relation(feat.transpose(1,2).reshape(b*6,t,-1)).reshape(b,6,t,-1).transpose(1,2)
        return self.group(feat),self.ap(f[:,:,6:]).squeeze(-1),heat.reshape(b,t,8,300),(self.pose(f),self.frame(feat).reshape(b,t,6,4,5))

class RestReader(MotionReader):
    def __init__(self):
        super().__init__()
        self.init_features()
        self.evidence=nn.Linear(112,14)
        self.read=nn.Sequential(nn.Linear(14+5+18,64),nn.LayerNorm(64),nn.GELU(),Temporal(64),nn.Linear(64,5))
    def forward(self,x):
        o,a,heat,(p,fr)=super().forward(x)
        # Shared temporal feature before group classification can carry continuous rest evidence.
        b,t=o.shape[:2]
        # frame logits characterize the transitions within each compressed VAE group.
        sf=torch.cat([fr.flatten(3),p[:,:,:6],o],-1)
        e=self.rest_features(sf.transpose(1,2).reshape(b*6,t,-1))
        e=self.evidence(e).reshape(b,6,t,14).transpose(1,2)
        logits=self.read(torch.cat([o,p[:,:,:6],e],-1).transpose(1,2).reshape(b*6,t,-1)).reshape(b,6,t,5).transpose(1,2)
        return o+logits,a,heat,(p,fr,e)
    def init_features(self):
        self.rest_features=nn.Sequential(nn.Linear(43,112),nn.LayerNorm(112),nn.GELU(),Temporal(112))

class VolumeBlock(nn.Module):
    # [B,c,T,15,20] 保持不变：逐通道空间 1×3×3 → 逐通道时间 3×1×1 → GN → 1×1×1 (c→2c→c) → 残差。
    def __init__(self,c,dilation):
        super().__init__()
        self.spatial=nn.Conv3d(c,c,(1,3,3),padding=(0,1,1),groups=c)
        self.temporal=nn.Conv3d(c,c,(3,1,1),dilation=(dilation,1,1),padding=(dilation,0,0),groups=c)
        self.mix=nn.Sequential(nn.GroupNorm(8,c),nn.Conv3d(c,2*c,1),nn.GELU(),nn.Conv3d(2*c,c,1))
    def forward(self,x):return x+self.mix(self.temporal(self.spatial(x)))

class VolumeReader(nn.Module):
    # B 是批量，T 是 latent 时间组，8 个主体依次为 6 个物体、左腕、右腕。
    # 修改层宽、维度变换或输出时，同步更新这里各层旁的形状及方案书的 VolumeReader 图。
    def __init__(self,h=112,c=48):
        super().__init__()
        # [B,48,T,15,20] → [B,c,T,15,20]。c=48，四个残差块的时间膨胀率依次为 1、2、3、1。
        self.stem=nn.Sequential(nn.Conv3d(48,c,(1,3,3),padding=(0,1,1)),nn.GroupNorm(8,c),nn.GELU(),*[VolumeBlock(c,d) for d in (1,2,3,1)])
        # 三条 1×1×1 投影分别得到 8 张定位热图、24 张注意力图（8×3）和 24 通道裁剪特征。
        self.center=nn.Conv3d(c,8,1)
        self.event_attention=nn.Conv3d(c,8*3,1)
        self.roi=nn.Conv3d(c,24,1)
        # 主体投影 384+144+2+16=546→112，全图投影 48×4×5=960→112。
        self.proj=nn.Sequential(nn.Linear(24*4*4+3*c+2+16,h),nn.LayerNorm(h),nn.GELU())
        self.global_fc=nn.Sequential(nn.Linear(c*4*5,h),nn.LayerNorm(h),nn.GELU())
        self.query=nn.Embedding(8,16)
        # 先按 8 个主体做 336→112 的时序编码，再按 6 个物体做 454→112 的关系时序编码。
        # 两段时序编码各堆叠三个残差块，Conv1d 的时间膨胀率为 1、2、4，保留 T。
        self.embedding=nn.Sequential(nn.Linear(h*3,h),nn.LayerNorm(h),nn.GELU(),Temporal(h))
        self.pose=nn.Linear(h,18);self.frame=nn.Linear(h,20);self.events=nn.Linear(h,5)
        self.rel=nn.Sequential(nn.Linear(h*4+6,h),nn.LayerNorm(h),nn.GELU(),Temporal(h))
        self.ap=nn.Linear(h,1)
        yy,xx=torch.meshgrid((torch.arange(15)+.5)*2/15-1,(torch.arange(20)+.5)*2/20-1,indexing='ij')
        self.register_buffer('grid',torch.stack([xx,yy],-1).reshape(300,2))
        yy,xx=torch.meshgrid(torch.linspace(-.34,.34,4),torch.linspace(-.255,.255,4),indexing='ij')
        self.register_buffer('offset',torch.stack([xx,yy],-1))
    def encode_volume(self, latents):
        # 返回 [B,48,T,15,20] 主干特征与 [B,T,8,300] 定位 logits。
        volume = self.stem(latents.float().contiguous(memory_format=torch.channels_last_3d))
        return volume, self.center(volume).transpose(1, 2).flatten(3)

    def forward(self, x, *, encoded=None, projected=None):
        # x: [B,T,48,15,20]，projected: [B,24,T,15,20]（可复用）。
        b,t=x.shape[:2]
        f,raw=self.encode_volume(x.transpose(1,2)) if encoded is None else encoded
        # 300 个网格位置 → 每个主体的归一化中心 [B,T,8,2]。
        xy=raw.softmax(-1)@self.grid
        # [B,T,8,3,300] 的三路注意力对主干特征加权，展平后为 [B,T,8,144]。
        weights=(.65*raw.unsqueeze(3)+self.event_attention(f).transpose(1,2).reshape(b,t,8,3,300)).softmax(-1)
        patches=(weights.flatten(2,3)@f.transpose(1,2).flatten(3).transpose(2,3)).reshape(b,t,8,-1)
        roi_volume = self.roi(f) if projected is None else projected
        # 每个主体双线性采样 [24,4,4]，与注意力、中心、身份向量拼接为 [B,T,8,546]。
        roi=LatentRewardModel.crop(roi_volume.transpose(1,2).flatten(0,1),xy.flatten(0,1),self.offset).reshape(b,t,8,-1)
        g=self.global_fc(F.adaptive_avg_pool2d(f.transpose(1,2).flatten(0,1),(4,5)).flatten(1)).reshape(b,t,1,-1)
        rep=self.proj(torch.cat([roi,patches,xy,self.query.weight.reshape(1,1,8,16).expand(b,t,-1,-1)],-1))
        # 逐主体拼接全图、当前局部特征、相邻组特征差，各 112 维。换轴后 [8B,T,336] → [B,T,8,112]。
        rep=self.embedding(torch.cat([g.expand(-1,-1,8,-1),rep,rep.diff(dim=1,prepend=rep[:,:1])],-1).transpose(1,2).reshape(b*8,t,-1)).reshape(b,8,t,-1).transpose(1,2)
        # 物体特征 112 + 双腕 224 + 全图 112 + 相对双腕坐标 4 + 自身坐标 2。
        # [6B,T,454] → [B,T,6,112]，共享时序关系头。
        wrists=rep[:,:,6:].flatten(2)[:,:,None].expand(-1,-1,6,-1);rel=(xy[:,:,:6,None]-xy[:,:,None,6:]).flatten(3)
        obj=self.rel(torch.cat([rep[:,:,:6],wrists,g.expand(-1,-1,6,-1),rel,xy[:,:,:6]],-1).transpose(1,2).reshape(b*6,t,-1)).reshape(b,6,t,-1).transpose(1,2)
        # 事件 [B,T,6,5]、开度 [B,T,2]、定位 [B,T,8,300]，以及辅助物理状态 [B,T,8,18] 和组内事件 [B,T,6,4,5]。
        return self.events(obj),self.ap(rep[:,:,6:]).squeeze(-1),raw,(self.pose(rep),self.frame(obj).reshape(b,t,6,4,5))

class PickPlaceEventReward(nn.Module):
    def __init__(self, reader_type, visual_quality=False):
        super().__init__()
        self.reader = {'rest': RestReader, 'volume': VolumeReader}[reader_type]()
        if visual_quality:
            if reader_type != "volume":
                raise ValueError("Visual quality requires the VolumeReader locator")
            self.visual_quality_head = nn.Sequential(
                nn.Linear(48 * 4 * 4, 48), nn.LayerNorm(48), nn.GELU(), nn.Linear(48, 2)
            )
        else:
            self.visual_quality_head = None
        self.clarity_readout = None
        self.gt_score_cache = {}
        self.spatial_shape = (15,20)

    def forward(self, latents):
        if latents.ndim != 5 or latents.shape[1] != 48 or latents.shape[-2:] != self.spatial_shape:
            raise ValueError("Expected latent shape [batch, 48, time, 15, 20]")
        obj, aperture, _, _ = self.reader(latents.transpose(1,2))
        return torch.cat((obj.sigmoid().flatten(2), aperture.sigmoid()), dim=-1)

    def visual_quality_features(self, latents):
        """Read the raw local VAE features at the VolumeReader target locations."""
        if self.visual_quality_head is None:
            raise RuntimeError("This reward bundle has no visual quality head")
        if latents.ndim != 5 or latents.shape[1] != 48 or latents.shape[-2:] != self.spatial_shape:
            raise ValueError("Expected latent shape [batch, 48, time, 15, 20]")
        batch, _, time = latents.shape[:3]
        frames = latents.transpose(1, 2).float()
        _, _, center_logits, _ = self.reader(frames)
        centers = center_logits[:, :, :6].softmax(-1) @ self.reader.grid
        crops = LatentRewardModel.crop(
            frames.flatten(0, 1), centers.flatten(0, 1), self.reader.offset
        )
        return crops.reshape(batch, time, 6, -1)

    def visual_quality_logits(self, latents):
        """Return the shape and texture integrity logits for each target and group."""
        features = self.visual_quality_features(latents)
        return self.visual_quality_head(features)

    def visible_centers(self, latents, centers):
        head = getattr(self, "location_in_frame", None)
        if head is None:
            return centers
        b, _, t, _, _ = latents.shape
        # [B*T,48,15,20] -> [B*T,1440] -> six in-frame logits. NaN denotes no position.
        x = latents.transpose(1, 2).reshape(-1, 48, *latents.shape[-2:]).float()
        logits = head(F.adaptive_avg_pool2d(x, (5, 6)).flatten(1)).reshape(b,t,6)
        inside = logits >= 0
        if hasattr(self, "burger_local_evidence"):
            # [B*T,48,15,20] -> one logit per cell. Require local visual evidence anywhere in the image.
            evidence = self.burger_local_evidence(x).flatten(1).amax(1).reshape(b,t)
            inside[..., self.burger_slot] = evidence >= self.burger_evidence_threshold
        return centers.masked_fill(~inside.unsqueeze(-1), float("nan"))

    def reward_centers(self, latents):
        if hasattr(self, "trajectory_readout"):
            return self.trajectory_readout(latents,self.reader.grid)[1]
        _, logits = self.reader.encode_volume(latents)
        return self.visible_centers(latents, logits[:, :, :6].softmax(-1) @ self.reader.grid)

    def clarity_reward_outputs(self, latents):
        """Share the VolumeReader features across event, appearance and localization outputs."""
        # 输入 [B,48,T,15,20]。事件、开度、清晰度和中心依次为 [B,T,6,5]、[B,T,2]、[B,T,6]、[B,T,6,2]。
        volume, logits = self.reader.encode_volume(latents)
        projected = self.reader.roi(volume)
        events, aperture, _, _ = self.reader(
            latents.transpose(1, 2), encoded=(volume, logits), projected=projected
        )
        if hasattr(self, "trajectory_readout"):
            states, centers = self.trajectory_readout(latents,self.reader.grid)
            return events.sigmoid(), aperture.sigmoid(), states[...,0], centers
        clarity = self.clarity_readout(
            latents, self.reader, encoded=(volume, logits), projected=projected
        ).squeeze(-1)
        centers = logits[:, :, :6].softmax(-1) @ self.reader.grid
        return events.sigmoid(), aperture.sigmoid(), clarity.sigmoid(), self.visible_centers(latents, centers)

    def clarity_logits(self, latents):
        """One logit per target and four-frame latent group: both shape and texture read clearly."""
        if hasattr(self, "trajectory_readout"):
            return torch.logit(self.trajectory_readout(latents,self.reader.grid)[0][...,0],eps=1e-6)
        if self.clarity_readout is None:
            raise RuntimeError("This reward bundle has no clarity head")
        if latents.ndim != 5 or latents.shape[1] != 48 or latents.shape[-2:] != self.spatial_shape:
            raise ValueError("Expected latent shape [batch, 48, time, 15, 20]")
        return self.clarity_readout(latents, self.reader).squeeze(-1)

    @classmethod
    def from_saved_bundle(cls, bundle):
        quality_state = bundle.get("visual_quality_head")
        model = cls(bundle.get("reader_type", "rest"), visual_quality=quality_state is not None)
        model.reader.load_state_dict(bundle["state"])
        if quality_state is not None:
            model.visual_quality_head.load_state_dict(quality_state)
        if "visual_clarity" in bundle:
            from .appearance_readout import AppearanceReadout
            clarity = bundle["visual_clarity"]
            if bundle.get("reader_type") != "volume" or len(clarity["heads"]) != 1:
                raise ValueError("Clarity requires a single head and the VolumeReader locator")
            model.clarity_readout = AppearanceReadout(clarity)
        if "location_in_frame" in bundle:
            model.location_in_frame = nn.Sequential(nn.Linear(1440,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,6))
            model.location_in_frame.load_state_dict(bundle["location_in_frame"])
        if "burger_local_evidence" in bundle:
            from .stage2_reward import OBJECT_SLOTS
            spec = bundle["burger_local_evidence"]
            model.burger_slot = OBJECT_SLOTS.index("burger")
            model.burger_local_evidence = nn.Sequential(
                nn.Conv2d(48,64,3,padding=1), nn.GroupNorm(8,64), nn.GELU(),
                nn.Conv2d(64,32,3,padding=1), nn.GroupNorm(8,32), nn.GELU(), nn.Conv2d(32,1,1))
            model.burger_local_evidence.load_state_dict(spec["state"])
            model.burger_evidence_threshold = float(spec["threshold"])
        if "trajectory_readout" in bundle:
            from .trajectory_readout import TrajectoryReadout
            model.trajectory_readout = TrajectoryReadout(bundle["trajectory_readout"])
        return model.eval().requires_grad_(False)
