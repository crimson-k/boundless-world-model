# WanVideoActionEncoder 注释说明

此文件保存 `WanVideoActionEncoder` 类的详细注释。

## 类签名与 Docstring

```python
class WanVideoActionEncoder(torch.nn.Module):
    """Wan视频模型的动作编码器

    将动作序列编码为与DiT模型维度匹配的嵌入向量。
    支持两种模式：
    1. noise模式（不分块）：逐帧动作注入，每帧单独编码
    2. adaln模式（分块）：全局 timestep 条件，整段动作展平后编码

    Args:
        action_dim: 动作空间维度，默认14（7关节 + 1夹爪）x 2臂
        dim: 输出嵌入维度，默认1536（与Wan DiT的hidden_dim一致）
        num_action_per_chunk: 每个chunk的动作帧数
            - None: noise模式（不分块）
            - int: adaln模式（分块），如81帧
        in_features: 输入特征维度，None时自动计算
        hidden_features: 隐藏层维度，None时自动计算
    """
```

## 输入维度计算

```python
        # ========== 输入维度计算 ==========
        # 情况1：noise模式（num_action_per_chunk=None）
        #   - 输入是逐帧动作: (B, F_latent, action_dim)
        #   - 每帧单独处理，输入维度 = action_dim
        #
        # 情况2：adaln模式（num_action_per_chunk=81）
        #   - 输入是展平后的整段动作: (B, F * action_dim)
        #   - 所有帧一起处理，输入维度 = action_dim * num_action_per_chunk
        # =================================
        if in_features is None:
            in_features = action_dim if num_action_per_chunk is None else action_dim * num_action_per_chunk
```

## 隐藏层维度计算

```python
        # ========== 隐藏层维度计算 ==========
        # 情况1：noise模式
        #   - 逐帧处理，隐藏层维度 = dim（与输出同维度）
        #   - 结构: Linear(action_dim -> dim) + GELU + Linear(dim -> dim)
        #
        # 情况2：adaln模式
        #   - 整段展平动作需要更大容量，隐藏层维度 = dim * 4
        #   - 结构: Linear(F*action_dim -> 4*dim) + GELU + Linear(4*dim -> dim)
        # =================================
        if hidden_features is None:
            hidden_features = dim * 4 if num_action_per_chunk is not None else dim
```

## MLP结构

```python
        # MLP结构：输入 -> 隐藏层 -> 输出
        self.action_embedding = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.GELU(approximate='tanh'),
            nn.Linear(hidden_features, dim),
        )
```

## 前向传播 Docstring

```python
    def forward(self, action: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            action:
                - noise模式: (B, F_latent, action_dim)，F_latent = (num_frames-1)//4+1
                - adaln模式: (B, F * action_dim)，展平后的动作序列

        Returns:
            - noise模式: (B, F_latent, dim)，每帧一个嵌入
            - adaln模式: (B, dim)，单个全局嵌入
        """
```

## RoboTwin 末端轨迹空间条件

训练和推理通过 `--projected_action_condition` 开启，也可以在 YAML 的
`action` 段设置 `projected_action_condition: true`。用 `scripts/train_stage2.sh`
时可设置 `BWM_PROJECTED_ACTION_CONDITION=1`。默认关闭。

该选项使用 320×240 固定头相机、14 维绝对末端位姿 `eef_abs` 与 AdaLN 动作条件。
数据读取器在动作归一化之前，从左右末端各取三个世界坐标，通过官方 D435 相机的
世界到相机外参和像素内参投影。随窗口一起切片的是原动作的 14 个归一化分量和
左右末端各两个像素坐标。画外或在相机背后的末端生成零热图。

VAE 首帧单独成组，其余每四帧成一组。每组将四帧的左右末端画成八张高斯热图，
首帧位置重复填满首组。热图直接在 DiT 的 8×10 patch 网格上计算。零初始化的
`Linear(8, D, bias=False)` 把每个 patch 的八个值投到 DiT 隐藏维度，作为残差加到
第一个 DiT block 前的视频 token。原有动作 cross-attention 和 AdaLN 继续运行。
开启时训练入口将 `action_encoder` 纳入优化，新增参数随检查点保存。

推理从给定动作轨迹计算像素坐标，每个 chunk 计算一次热图和残差，各个去噪步复用。
输入只需既有动作条件和固定相机标定。开启推理开关需要带空间投影参数的检查点，
使用同一个检查点关闭开关可以做消融。
