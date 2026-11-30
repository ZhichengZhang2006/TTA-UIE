# PR-UIE-V2：完整模型设计、实验方案与核心代码

**版本：2026-11-29｜任务：性能优先的端到端水下图像增强｜推理：单次前向｜目标规模：主模型约 3.5–4.0M，扩展模型不超过约 5M。**

> 本文是新模型设计和可执行核心代码模板，不代表模型已经训练或取得实验成绩。参考文献仅采用 2026 年正式会议/期刊成果；不将 workshop、WACV 或纯 arXiv 预印本作为核心参考。

## 0. 研究结论

将三个创新点整合为一个共享编码器、两条重建路径和一个训练期学习机制：

1. **GLCTF：全局—局部水体条件解耦色度传输场**。全图水体条件生成低秩色度基，分别处理全局色偏和局部颜色变化。
2. **CSE-DR：跨尺度结构证据引导细节重建**。使用粗细尺度结构一致性与局部噪声代理共同控制细节残差。
3. **MCWDC：多域反事实水体退化一致性学习**。同一清晰参考生成不同水体退化视图，联合训练恢复、退化条件辨识和内容表征不变性。

GLCTF、CSE-DR 在推理阶段运行；MCWDC 仅在训练阶段运行，不增加部署参数或推理次数。

本轮不冻结主干、不使用 RMS≤1/255 硬约束、不使用测试时优化、不使用扩散模型、不把固定九系数残差校准作为核心方法。完整模型优先训练，机制消融不作为启动前置条件。

---

# 1. 2026 年文献依据

本方案只采用 2026 年正式会议/期刊论文。下列工作大多是一般图像复原或低照度增强，不是直接的水下增强方法；只借鉴其研究问题和设计启发，不复制其具体结构。

| 2026 论文 | 正式出处 | 借鉴点 | 不照搬的部分 |
|---|---|---|---|
| *Multinex: Lightweight Low-light Image Enhancement via Multi-prior Retinex* | CVPR 2026 | 亮度与颜色相关表示解耦，避免单一 RGB 表征耦合曝光与色彩 | 不采用其 Retinex 多先验栈 |
| *MR. Illuminate: Zero-Shot Low-Light Image Enhancement with Diffusion Prior* | CVPR 2026 | 全局颜色/亮度调制与局部结构细化可以分工 | 不使用扩散模型、DDIM 或测试时优化 |
| *UCMNet: Uncertainty-Aware Context Memory Network for Under-Display Camera Image Restoration* | CVPR 2026 | 空间非均匀退化下，局部可信度可用于调节细节恢复 | 不建立记忆库；改用跨尺度结构证据和噪声代理 |
| *Beyond the Ground Truth: Enhanced Supervision for Image Restoration* | CVPR 2026 | 频率监督需兼顾低频保真和高频细节 | 不使用 SR 生成伪 GT 或频域 mixup 流程 |
| *UniLDiff: Unlocking the Power of Diffusion Priors for All-in-One Image Restoration* | CVPR 2026 | 复杂退化下需局部适配和高分辨率特征回流 | 不使用扩散 VAE、去噪过程或 MoE |
| *Degradation-Consistent Test-Time Adaptation for All-in-One Image Restoration* | CVPR 2026 | 同场景不同退化视图应恢复一致内容 | 不做 TTA、测试时重退化或测试时参数更新 |
| *Virtual Consistency Model for All-in-One Image Restoration* | IEEE TIP 2026 | 多退化训练需要在图像恢复空间保持直接监督 | 不使用虚拟扩散一致性模型 |

### 正式论文入口

1. Ryou et al., **Beyond the Ground Truth: Enhanced Supervision for Image Restoration**, CVPR 2026.  
   https://openaccess.thecvf.com/content/CVPR2026/html/Ryou_Beyond_the_Ground_Truth_Enhanced_Supervision_for_Image_Restoration_CVPR_2026_paper.html
2. Kim et al., **UCMNet: Uncertainty-Aware Context Memory Network for Under-Display Camera Image Restoration**, CVPR 2026.  
   https://openaccess.thecvf.com/content/CVPR2026/html/Kim_UCMNet_Uncertainty-Aware_Context_Memory_Network_for_Under-Display_Camera_Image_Restoration_CVPR_2026_paper.html
3. Cheng et al., **UniLDiff: Unlocking the Power of Diffusion Priors for All-in-One Image Restoration**, CVPR 2026.  
   https://openaccess.thecvf.com/content/CVPR2026/html/Cheng_UniLDiff_Unlocking_the_Power_of_Diffusion_Priors_for_All-in-One_Image_CVPR_2026_paper.html
4. Tang et al., **Degradation-Consistent Test-Time Adaptation for All-in-One Image Restoration**, CVPR 2026.  
   https://openaccess.thecvf.com/content/CVPR2026/html/Tang_Degradation-Consistent_Test-Time_Adaptation_for_All-in-One_Image_Restoration_CVPR_2026_paper.html
5. Brateanu et al., **Multinex: Lightweight Low-light Image Enhancement via Multi-prior Retinex**, CVPR 2026.  
   https://openaccess.thecvf.com/content/CVPR2026/papers/Brateanu_Multinex_Lightweight_Low-light_Image_Enhancement_via_Multi-prior_Retinex_CVPR_2026_paper.pdf
6. Cho et al., **MR. Illuminate: Zero-Shot Low-Light Image Enhancement with Diffusion Prior**, CVPR 2026.  
   https://openaccess.thecvf.com/content/CVPR2026/papers/Cho_MR._Illuminate_Zero-Shot_Low-Light_Image_Enhancement_with_Diffusion_Prior_CVPR_2026_paper.pdf
7. Wu et al., **Virtual Consistency Model for All-in-One Image Restoration**, IEEE TIP 2026.  
   https://doi.org/10.1109/TIP.2026.3710487

**新颖性边界：** CVPR 2026 DCTTA 与“同场景多退化视图恢复一致内容”的思想邻近，论文中必须主动讨论。我们的设计发生在训练阶段，使用配对清晰参考监督、合成退化条件回归和内容不变性约束；不进行测试时适应、不使用扩散重退化器、不更新测试模型参数。以上属于方法差异，不代表已完成全面新颖性证明。

---

# 2. 完整网络结构

```text
输入 I
  │
  ▼
共享轻量编码器：1×、1/2、1/4、1/8 特征
  │
  ├── 全局池化 → 水体条件 z_w
  │                 │
  │                 ▼
  │          GLCTF：全局色度矩阵/偏置
  │                 + 局部低秩色度传输场
  │                 + 亮度校正
  │                 │
  │                 ▼
  │             颜色中间结果 Jc
  │
  └── 多尺度特征
        │
        ▼
     CSE-DR
     1/2 尺度结构支持 + 噪声代理 + 细节残差
     原分辨率结构支持 + 噪声代理 + 细节残差
        │
        └────────────── 与 Jc 融合
                           │
                           ▼
                       输出 J
```

训练期额外使用 MCWDC：

```text
清晰参考 Y
  ├── T(Y; ηa) → Ia → Fθ → Ja ── 恢复损失
  └── T(Y; ηb) → Ib → Fθ → Jb ── 恢复损失
                         │
                         ├── 退化条件 η 回归
                         └── 内容表征一致性
```

## 2.1 参数配置

`base=32` 为主模型，`base=24` 为小模型，`base=40` 为性能上限模型。参数量必须由代码实际统计，不能将目标值当作实测值。

| 层级 | base=32 通道 | Block 数 |
|---|---:|---:|
| 原分辨率 stem | 32 | 1 |
| 1/2 | 64 | 2 |
| 1/4 | 128 | 3 |
| 1/8 | 192 | 3 |
| 解码 1/4 | 128 | 2 |
| 解码 1/2 | 64 | 2 |
| 解码原分辨率 | 32 | 2 |

如果统计后超过 5M，先减少 bottleneck block 或整体缩小通道；不删除三个创新点。

---

# 3. 创新点一：GLCTF 全局—局部水体条件解耦色度传输场

## 3.1 设计

对输入 RGB 图像进行对数强度—色度分解：

\[
L(x)=\frac13\sum_c\log(I_c(x)+\epsilon)
\]

\[
C_c(x)=\log(I_c(x)+\epsilon)-L(x)
\]

全图 1/4 特征经 GAP 和 MLP 得到连续水体条件：

\[
z_w=\operatorname{MLP}(\operatorname{GAP}(F_{1/4}))
\]

由 \(z_w\) 预测全局颜色矩阵和偏置：

\[
A_g=0.15\tanh(\tilde A_g),\quad
b_g=0.20\tanh(\tilde b_g)
\]

\[
C_g(x)=(I_3+A_g)C(x)+b_g
\]

局部颜色变化采用低秩基表示：

\[
\Delta C_l(x)=\sum_{k=1}^{K}a_k(x)v_k(z_w),\quad K=4
\]

其中 \(a_k(x)\) 是局部系数图，\(v_k(z_w)\) 是全局水体条件生成的三维色度基。亮度单独校正：

\[
J_c(x)=\exp[L(x)+\Delta L(x)+C_g(x)+\Delta C_l(x)]
\]

训练时不裁剪输出计算损失，推理时裁剪至 [0,1]。

## 3.2 创新差异

不是简单多颜色空间拼接，也不是每像素自由 RGB 仿射变换。核心是：**由全图水体条件生成局部低秩色度传输基，将全局颜色偏移与局部颜色失真分离建模。**

---

# 4. 创新点二：CSE-DR 跨尺度结构证据引导细节重建

## 4.1 设计

令 \(F_0,F_1,F_2\) 分别为原分辨率、1/2、1/4 特征。将粗尺度特征上采样后与细尺度特征投影、归一化：

\[
S_0(x)=\frac{1+\langle
\operatorname{Norm}(\phi_0(F_0)),
\operatorname{Norm}(\phi_1(U(F_1)))
\rangle}{2}
\]

\(S_0\) 表示不同尺度是否支持相似的局部结构。另由细尺度特征、输入梯度和 Laplacian 响应估计噪声代理：

\[
N_0(x)=\sigma(h_N[F_0,|\nabla I|,|\Delta I|])
\]

预测细节候选与门控：

\[
D_0=h_D(F_0,U(F_1))
\]

\[
G_0=\sigma(h_G[F_0,U(F_1),S_0,N_0])
\]

半分辨率分支同理。最终：

\[
J=J_c+U(G_1\odot D_1)+G_0\odot D_0
\]

残差允许正负值，既能恢复纹理，也能去除噪声。

## 4.2 创新差异

不使用语义分割掩码，不建立记忆库，不使用扩散高频专家，也不把小波/FFT 本身当作创新。核心是：**跨尺度结构支持与局部噪声代理共同控制细节残差。**

---

# 5. 创新点三：MCWDC 多域反事实水体退化一致性学习

## 5.1 反事实视图

从配对参考图 \(Y\) 采样两组退化参数：

\[
\eta=[\beta_r,\beta_g,\beta_b,\lambda_v,\lambda_b,\sigma_n]
\]

生成：

\[
I_a=T(Y;\eta_a),\quad I_b=T(Y;\eta_b)
\]

同一网络得到 \(J_a=F_\theta(I_a)\)、\(J_b=F_\theta(I_b)\)。

## 5.2 联合监督

配对恢复：

\[
L_{\mathrm{cf-rec}}=\rho(J_a,Y)+\rho(J_b,Y)
\]

退化条件回归（只在合成视图上使用已知 \(\eta\)）：

\[
L_{\mathrm{cond}}=\|\hat\eta_a-\eta_a\|_1+
\|\hat\eta_b-\eta_b\|_1
\]

内容表征不变性：

\[
L_{\mathrm{inv}}=
\|\operatorname{Norm}(E_c(I_a))-
\operatorname{Norm}(E_c(I_b))\|_1
\]

总的反事实损失：

\[
L_{\mathrm{MCWDC}}=
0.5L_{\mathrm{cf-rec}}+
0.05L_{\mathrm{cond}}+
0.05L_{\mathrm{inv}}
\]

合成参数范围：

| 参数 | 范围 |
|---|---:|
| \(\beta_r\) | 0.05–0.65 |
| \(\beta_g\) | 0.03–0.45 |
| \(\beta_b\) | 0.01–0.30 |
| \(\lambda_v\) | 0.05–0.35 |
| \(\lambda_b\) | 0–0.25 |
| \(\sigma_n\) | 0–0.025 |

参数只表示合成退化控制量，不是估计出的真实深度或透射率。应包含绿水、黄水、局部照明和不同通道衰减组合，避免模型只学到红通道永远衰减最强的单一模式。

## 5.3 无参考数据

可选从无参考 EUVP 训练部分构造两种温和视图，只使用内容特征一致性，不把模型输出当伪 GT。该阶段放在配对模型稳定之后，权重 0.02 起步，最多 0.05，无参考样本比例不超过 batch 的 25%。

---

# 6. 训练目标

配对主损失：

\[
L_{\mathrm{pair}}=
L_{\mathrm{Charb}}+
0.10L_{\mathrm{SSIM}}+
0.05L_{\mathrm{grad}}+
0.001L_{\mathrm{chroma-TV}}
\]

总损失：

\[
L=L_{\mathrm{pair}}+
\lambda_{\mathrm{MCWDC}}L_{\mathrm{MCWDC}}
\]

前 5k update 将 \(\lambda_{\mathrm{MCWDC}}\) 从 0 线性升至 1。首轮不加入 GAN、扩散、复杂物理损失、多个判别器或大量手工约束。

---

# 7. 数据集与协议

| 数据集 | 用途 |
|---|---|
| LSUI | 配对训练 + 独立测试 |
| UIEB | 配对训练 + 独立测试 |
| UFO-120 | 配对训练 + 独立测试，纯增强任务 |
| EUVP-s | 配对训练 + 独立测试 |
| EUVP-d | 配对训练 + 独立测试 |
| EUVP 无参考 | 第二阶段训练部分用于弱内容一致性；测试部分只评测 |
| SQUID | 独立评测；区分色卡、距离标注和逐像素对齐参考 |
| C60、U45 | 无参考测试，不参与训练 |
| DUO | 下游检测训练/测试 |

必须建立新 manifest，至少保存 `image_id/group_id/dataset/input/reference/split/resolution/source/duplicate_cluster`。进行文件哈希、感知哈希、裁剪版本和连续帧去重；同一场景必须整组分配，不能跨库泄漏。

UFO-120 只做增强，不做超分辨率。输入与参考分辨率不同时，采用固定抗混叠缩小流程对齐参考图，不混合超分结果。

多域采样采用去重场景数平方根均衡：

\[
p_d=\frac{\sqrt{N_d}}{\sum_j\sqrt{N_j}}
\]

不将数据集 ID 输入模型。

---

# 8. 完整训练实验

| 实验 | 模型 | 数据 | 预算 | 目标 |
|---|---|---|---:|---|
| R1 | PR-UIE-V2-B | 五域配对联合训练 | 240k updates | 主模型 |
| R2 | PR-UIE-V2-L | 同 R1 | 240k updates | 性能上限 |
| R3 | PR-UIE-V2-S | 同 R1 | 240k updates | 参数效率 |
| R4 | R1/R2 优胜版本 | 配对数据 | 40k 微调 | PSNR/SSIM 保真优化 |
| R5 | 最佳模型 | 配对 + 无参考 EUVP 训练部分 | 30–50k | 无参考数据利用 |

超参数：

| 项目 | 配置 |
|---|---|
| Optimizer | AdamW |
| LR | 2e-4 |
| Betas | (0.9, 0.99) |
| Weight decay | 1e-4 |
| Effective batch | 32 |
| Warmup | 5k updates |
| Scheduler | cosine 至 1e-6 |
| EMA | 0.999 |
| Gradient clip | 1.0 |
| Precision | BF16 优先，不支持则 FP32/AMP |
| Crop schedule | 256:120k，384:80k，512:40k |
| Eval | 每 2k updates |
| Seed | 首轮 2026，配方确定后补 2027/2028 |

首轮直接训练完整 B/L 模型，不等待单模块验证。训练期间保存 best、latest、EMA、优化器、调度器、随机状态、manifest hash 和代码版本。

---

# 9. 评测与目标

有参考：LSUI、UIEB、UFO-120、EUVP-s、EUVP-d，报告 PSNR、SSIM、LPIPS、样本数、场景组数。SQUID 只有逐像素对齐参考才报告 PSNR/SSIM；色卡误差单列。

无参考：C60、U45、EUVP 测试部分，报告 UIQM、UCIQE、MUSIQ（若版本固定），并展示全部样本和失败案例。无参考分数不单独决定 checkpoint。

DUO：
- D0：原图训练、原图测试；
- D1：原图训练、增强图测试；
- D2：增强图训练、增强图测试；
- D3 可选：原图+增强图混合训练、混合测试。

固定检测器架构、初始化、训练步数和数据划分，报告 AP50、AP50:95、AP_small、类别 AP 和总延迟。首轮冻结增强器，不将检测损失反传到增强模型。

性能目标（不是已取得成绩）：
- 相对旧模型同协议宏平均 PSNR 争取 +0.5 dB，继续探索 +1.0 dB；
- SSIM 争取约 +0.005；
- LPIPS 下降且不以明显 PSNR 损失换取；
- DUO AP50:95 争取 +1–2 个百分点；
- 主模型约 3.5–4.0M，扩展模型不超过约 5M。

---

# 10. 核心 PyTorch 代码

将以下代码保存为 `pr_uie_v2.py`。依赖 PyTorch 2.x。输入为 RGB `[B,3,H,W]`，float，范围 `[0,1]`。这是网络主体和核心训练 step，不包含数据下载器、DataLoader、完整 CLI、EMA 和评测脚本。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


def nparams(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def charb(x, eps=1e-3):
    return torch.sqrt(x.square() + eps * eps).mean()


def grad_loss(x, y):
    gx = (x[..., :, 1:] - x[..., :, :-1])
    gy = (x[..., 1:, :] - x[..., :-1, :])
    tx = (y[..., :, 1:] - y[..., :, :-1])
    ty = (y[..., 1:, :] - y[..., :-1, :])
    return (gx - tx).abs().mean() + (gy - ty).abs().mean()


def ssim_loss(x, y, win=11):
    p = win // 2
    mx = F.avg_pool2d(x, win, 1, p)
    my = F.avg_pool2d(y, win, 1, p)
    vx = F.avg_pool2d(x*x, win, 1, p) - mx*mx
    vy = F.avg_pool2d(y*y, win, 1, p) - my*my
    vxy = F.avg_pool2d(x*y, win, 1, p) - mx*my
    c1, c2 = 0.01**2, 0.03**2
    s = ((2*mx*my+c1)*(2*vxy+c2)) / (
        (mx.square()+my.square()+c1)*(vx+vy+c2)
    ).clamp_min(1e-8)
    return 1.0 - s.mean()


def rec_loss(pred, target):
    return charb(pred-target) + 0.10*ssim_loss(
        pred.clamp(0, 1), target
    ) + 0.05*grad_loss(pred, target)


def norm_feat(x):
    return F.normalize(x, dim=1, eps=1e-6)


class ConvGNAct(nn.Module):
    def __init__(self, ci, co, k=3, s=1):
        super().__init__()
        g = min(8, co)
        while co % g:
            g -= 1
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, k, s, k//2, bias=False),
            nn.GroupNorm(g, co),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        return self.net(x)


class LiteBlock(nn.Module):
    def __init__(self, c, expansion=2):
        super().__init__()
        h = c * expansion
        g = min(8, c)
        while c % g:
            g -= 1
        self.norm = nn.GroupNorm(g, c)
        self.expand = nn.Conv2d(c, 2*h, 1)
        self.dw = nn.Conv2d(2*h, 2*h, 3, padding=1, groups=2*h)
        self.project = nn.Conv2d(h, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        z = self.dw(self.expand(self.norm(x)))
        a, b = z.chunk(2, 1)
        return x + self.beta * self.project(F.gelu(a) * b)


class Stack(nn.Module):
    def __init__(self, c, n):
        super().__init__()
        self.net = nn.Sequential(*[LiteBlock(c) for _ in range(n)])

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    def __init__(self, ci, co, n):
        super().__init__()
        self.down = ConvGNAct(ci, co, 3, 2)
        self.blocks = Stack(co, n)

    def forward(self, x):
        return self.blocks(self.down(x))


class Up(nn.Module):
    def __init__(self, ci, cs, co, n):
        super().__init__()
        self.fuse = ConvGNAct(ci+cs, co, 1)
        self.blocks = Stack(co, n)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:],
                           mode="bilinear", align_corners=False)
        return self.blocks(self.fuse(torch.cat([x, skip], 1)))


# Innovation 1: global water condition + low-rank local chroma field
class GLCTF(nn.Module):
    def __init__(self, c, water_dim=32, rank=4):
        super().__init__()
        self.rank = rank
        self.global_mlp = nn.Sequential(
            nn.Linear(c, water_dim), nn.SiLU(),
            nn.Linear(water_dim, water_dim), nn.SiLU()
        )
        self.global_color = nn.Linear(water_dim, 12)
        self.local_coeff = nn.Conv2d(c, rank, 3, padding=1)
        self.local_basis = nn.Linear(water_dim, 3*rank)
        self.luma = nn.Sequential(
            ConvGNAct(c+water_dim, c, 1),
            nn.Conv2d(c, 1, 3, padding=1)
        )
        for m in [self.global_color, self.local_basis]:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        nn.init.zeros_(self.local_coeff.weight)
        nn.init.zeros_(self.local_coeff.bias)
        nn.init.zeros_(self.luma[-1].weight)
        nn.init.zeros_(self.luma[-1].bias)

    def forward(self, image, feat):
        b, _, h, w = image.shape
        z = self.global_mlp(F.adaptive_avg_pool2d(feat, 1).flatten(1))
        p = self.global_color(z)
        A = 0.15 * torch.tanh(p[:, :9].view(b, 3, 3))
        bias = 0.20 * torch.tanh(p[:, 9:].view(b, 3, 1, 1))

        log_rgb = torch.log(image.clamp_min(1e-4))
        L = log_rgb.mean(1, keepdim=True)
        C = log_rgb - L
        eye = torch.eye(3, device=image.device, dtype=image.dtype)[None]
        Cg = torch.einsum("bij,bjhw->bihw", eye+A, C) + bias

        coeff = self.local_coeff(feat)
        coeff = F.interpolate(coeff, (h, w), mode="bilinear",
                              align_corners=False)
        basis = self.local_basis(z).view(b, 3, self.rank, 1, 1)
        Cl = (coeff.unsqueeze(1) * basis).sum(2)
        Cl = 0.10 * torch.tanh(Cl)

        zm = z[:, :, None, None].expand(-1, -1, feat.shape[-2],
                                        feat.shape[-1])
        dL = 0.20 * torch.tanh(self.luma(torch.cat([feat, zm], 1)))
        dL = F.interpolate(dL, (h, w), mode="bilinear",
                           align_corners=False)
        color = torch.exp((L + dL + Cg + Cl).clamp(-10, 2))
        return color, z, coeff


# Innovation 2: cross-scale structure evidence and local noise proxy
class CSEDetail(nn.Module):
    def __init__(self, cf, cc, hidden):
        super().__init__()
        self.pf = nn.Conv2d(cf, hidden, 1)
        self.pc = nn.Conv2d(cc, hidden, 1)
        self.noise = nn.Sequential(
            ConvGNAct(cf+2, hidden),
            nn.Conv2d(hidden, 1, 3, padding=1)
        )
        self.candidate = nn.Sequential(
            ConvGNAct(cf+cc+2, hidden),
            LiteBlock(hidden),
            nn.Conv2d(hidden, 3, 3, padding=1)
        )
        self.gate = nn.Sequential(
            ConvGNAct(cf+cc+2, hidden),
            nn.Conv2d(hidden, 1, 3, padding=1)
        )
        nn.init.zeros_(self.candidate[-1].weight)
        nn.init.zeros_(self.candidate[-1].bias)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, 1.0)

    def forward(self, fine, coarse, image):
        cu = F.interpolate(coarse, fine.shape[-2:],
                           mode="bilinear", align_corners=False)
        pf = norm_feat(self.pf(fine))
        pc = norm_feat(self.pc(cu))
        support = (1 + (pf*pc).sum(1, keepdim=True)) * 0.5

        gray = image.mean(1, keepdim=True)
        gx = F.pad(gray[..., 1:]-gray[..., :-1], (0, 1, 0, 0))
        gy = F.pad(gray[..., 1:, :]-gray[..., :-1, :], (0, 0, 0, 1))
        mag = torch.sqrt(gx.square()+gy.square()+1e-8)
        noise = torch.sigmoid(self.noise(torch.cat(
            [fine, mag, gx.abs()], 1
        )))
        evidence = torch.cat([fine, cu, support, noise], 1)
        gate = torch.sigmoid(self.gate(evidence))
        residual = self.candidate(evidence) * gate
        return residual, gate, support, noise


class PRUIEV2(nn.Module):
    def __init__(self, base=32, water_dim=32, rank=4):
        super().__init__()
        c0, c1, c2, c3 = base, 2*base, 4*base, 6*base
        self.stem = nn.Sequential(ConvGNAct(3, c0), Stack(c0, 1))
        self.e1 = Down(c0, c1, 2)
        self.e2 = Down(c1, c2, 3)
        self.e3 = Down(c2, c3, 3)
        self.mid = Stack(c3, 2)
        self.d2 = Up(c3, c2, c2, 2)
        self.d1 = Up(c2, c1, c1, 2)
        self.d0 = Up(c1, c0, c0, 2)

        self.color = GLCTF(c2, water_dim, rank)
        self.detail_half = CSEDetail(c1, c2, c1)
        self.detail_full = CSEDetail(c0, c1, c0)

        # Innovation 3: synthetic degradation-condition and content heads.
        self.condition = nn.Sequential(
            nn.Linear(c3, c3), nn.SiLU(), nn.Linear(c3, 6)
        )
        self.content = nn.Sequential(
            nn.Conv2d(c3, 64, 1), nn.SiLU(), nn.Conv2d(64, 64, 1)
        )

    def forward(self, x):
        f0 = self.stem(x)
        f1 = self.e1(f0)
        f2 = self.e2(f1)
        f3 = self.mid(self.e3(f2))
        d2 = self.d2(f3, f2)
        d1 = self.d1(d2, f1)
        d0 = self.d0(d1, f0)

        jc, water_code, coeff = self.color(x, d2)
        xhalf = F.interpolate(x, d1.shape[-2:], mode="bilinear",
                              align_corners=False)
        rh, gh, sh, nh = self.detail_half(d1, d2, xhalf)
        r0, g0, s0, n0 = self.detail_full(d0, d1, x)
        rh = F.interpolate(rh, x.shape[-2:], mode="bilinear",
                           align_corners=False)
        out = jc + rh + r0

        pooled = F.adaptive_avg_pool2d(f3, 1).flatten(1)
        eta = torch.sigmoid(self.condition(pooled))
        content = norm_feat(self.content(f3))
        return {
            "output": out, "color": jc, "water_code": water_code,
            "condition": eta, "content": content, "chroma_coeff": coeff,
            "half_gate": gh, "full_gate": g0,
            "half_structure": sh, "full_structure": s0,
            "half_noise": nh, "full_noise": n0
        }


# Innovation 3: two counterfactual water-degraded views from one clean target
def sample_eta(b, device, dtype):
    return torch.rand(b, 6, device=device, dtype=dtype)


def water_degrade(clean, eta):
    b, _, h, w = clean.shape
    # Smooth spatial depth proxy, not a real depth map.
    field = torch.rand(b, 1, h, w, device=clean.device, dtype=clean.dtype)
    field = F.avg_pool2d(field, 9, 1, 4)
    field = field / field.amax((-2, -1), keepdim=True).clamp_min(1e-6)
    depth = 0.15 + 0.85*field

    beta0 = clean.new_tensor([0.05, 0.03, 0.01])[None, :, None, None]
    span = clean.new_tensor([0.60, 0.42, 0.29])[None, :, None, None]
    beta = beta0 + eta[:, :3, None, None]*span
    trans = torch.exp(-beta*depth)

    veil = 0.05 + 0.30*eta[:, 3:4, None, None]
    ambient = clean.new_tensor([0.52, 0.66, 0.82])[None, :, None, None]
    x = clean*trans + ambient*(1-trans)*veil

    blur = 0.25*eta[:, 4:5, None, None]
    x_blur = F.avg_pool2d(x, 3, 1, 1)
    x = x*(1-blur) + x_blur*blur

    noise = 0.025*eta[:, 5:6, None, None]
    return (x + torch.randn_like(x)*noise).clamp(0, 1)


def chroma_tv(coeff):
    return ((coeff[..., 1:]-coeff[..., :-1]).abs().mean() +
            (coeff[..., 1:, :]-coeff[..., :-1, :]).abs().mean())


def train_step(model, optimizer, underwater, reference,
               lambda_cf=1.0):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    real = model(underwater)
    l_real = rec_loss(real["output"], reference)
    l_tv = chroma_tv(real["chroma_coeff"])

    eta_a = sample_eta(reference.shape[0], reference.device,
                       reference.dtype)
    eta_b = sample_eta(reference.shape[0], reference.device,
                       reference.dtype)
    xa = water_degrade(reference, eta_a)
    xb = water_degrade(reference, eta_b)
    oa, ob = model(xa), model(xb)

    l_cf = 0.5*(rec_loss(oa["output"], reference) +
                rec_loss(ob["output"], reference))
    l_cond = (F.l1_loss(oa["condition"], eta_a) +
              F.l1_loss(ob["condition"], eta_b))
    l_inv = F.l1_loss(oa["content"], ob["content"])

    loss = l_real + 0.001*l_tv + lambda_cf*(
        0.5*l_cf + 0.05*l_cond + 0.05*l_inv
    )
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite loss")
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                             error_if_nonfinite=True)
    optimizer.step()

    return {
        "loss": float(loss.detach()),
        "real": float(l_real.detach()),
        "counterfactual": float(l_cf.detach()),
        "condition": float(l_cond.detach()),
        "invariance": float(l_inv.detach()),
        "chroma_tv": float(l_tv.detach())
    }


@torch.no_grad()
def interface_check(base=32, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = PRUIEV2(base=base).to(device).eval()
    x = torch.rand(2, 3, 128, 128, device=device)
    out = model(x)
    assert out["output"].shape == x.shape
    assert out["condition"].shape == (2, 6)
    assert torch.isfinite(out["output"]).all()
    n = nparams(model)
    print(f"Parameters: {n:,} ({n/1e6:.3f} M)")
    return n


if __name__ == "__main__":
    interface_check()
```

## 10.1 代码注意事项

- 代码是核心网络和单步训练逻辑，不是完整训练仓库；需接入数据清单、DataLoader、分组采样、LR scheduler、EMA、checkpoint 和评测。
- `water_degrade()` 是合成退化模板，正式训练前必须可视化检查合成样本是否自然。
- 真实水下图像没有真实 \(\eta\) 标签，不能为其伪造物理参数监督。
- `condition` 的 6 维回归只在合成反事实视图上训练。
- `content` 一致性同时受到配对重建监督，降低表征坍塌风险。
- `ssim_loss()` 是训练用简化实现；正式指标使用固定、独立验证过的 SSIM 实现。
- 训练时不裁剪预测再计算 Charbonnier；验证和推理时裁剪至 [0,1]。
- 局部 `noise` 是学习代理，不是物理噪声方差。

---

# 11. 推荐配置文件

```yaml
model:
  name: PR-UIE-V2
  base: 32
  water_dim: 32
  chroma_rank: 4

data:
  paired: [LSUI, UIEB, UFO-120, EUVP-s, EUVP-d]
  unpaired: EUVP
  unpaired_ratio: 0.25
  sampling: sqrt_group_balanced
  group_aware_split: true
  dataset_id_as_input: false

train:
  seed: 2026
  optimizer: AdamW
  lr: 0.0002
  betas: [0.9, 0.99]
  weight_decay: 0.0001
  effective_batch: 32
  updates: 240000
  warmup: 5000
  min_lr: 0.000001
  ema: 0.999
  grad_clip: 1.0
  precision: bf16
  eval_interval: 2000

resolution:
  - {updates: 120000, crop: 256}
  - {updates: 80000, crop: 384}
  - {updates: 40000, crop: 512}

loss:
  charbonnier: 1.0
  ssim: 0.10
  gradient: 0.05
  chroma_tv: 0.001
  cf_reconstruction: 0.50
  condition: 0.05
  content_invariance: 0.05
  cf_ramp_updates: 5000
  unpaired_content: 0.02
```

---

# 12. DUO 下游实验

固定检测器架构、初始化、训练步数和划分：

| 组别 | 训练图像 | 测试图像 | 目的 |
|---|---|---|---|
| D0 | 原图 | 原图 | 检测基线 |
| D1 | 原图 | 增强图 | 直接预处理收益 |
| D2 | 增强图 | 增强图 | 增强域检测性能 |
| D3 可选 | 原图+增强图 | 原图+增强图 | 混合域鲁棒性 |

报告 AP50、AP50:95、AP_small、类别 AP 和总延迟。首轮冻结增强器，不让检测损失反向更新增强模型。

---

# 13. 论文贡献推荐表述

**创新点一：** 提出全局—局部水体条件解耦色度传输机制，通过图像级连续水体表征生成低秩局部色度基，将全局颜色偏移与空间变化的局部色度失真分开建模。

**创新点二：** 提出跨尺度结构证据引导的细节重建机制，通过细/粗尺度特征一致性与局部噪声代理共同调节细节残差，降低真实纹理恢复与噪声放大之间的冲突。

**创新点三：** 提出多域反事实水体退化一致性学习机制，对同一参考场景构造不同水体退化视图，并联合优化配对恢复、退化条件辨识与内容表征不变性。

以上均为拟议贡献，不能在未完成实验和文献逐项比对前声称已经证明首创。尤其需要主动讨论 CVPR 2026 DCTTA、UCMNet、Multinex 和 UniLDiff 的邻近思想。

---

# 14. 最终执行顺序

1. 建立新的数据 manifest，完成跨库重复和场景组审计。
2. 运行核心代码接口检查，统计 B/L 实际参数量。
3. 直接启动完整 PR-UIE-V2-B 与 PR-UIE-V2-L 训练。
4. 训练完成后进行保真微调。
5. 再引入无参考 EUVP 训练部分。
6. 冻结最终 checkpoint，评测所有有参考/无参考数据和 DUO。
7. 最后进行组件消融、机制可视化和论文论证。

**本轮核心决策：先把包含三个创新点的完整模型训练出来，以多数据集 PSNR、SSIM、LPIPS、无参考视觉质量和 DUO 检测表现判断模型价值。**
