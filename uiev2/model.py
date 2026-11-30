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
        nn.init.normal_(self.local_coeff.weight, std=0.01)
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
        Cg = Cg - Cg.mean(1, keepdim=True)

        coeff = self.local_coeff(feat)
        coeff = F.interpolate(coeff, (h, w), mode="bilinear",
                              align_corners=False)
        basis = self.local_basis(z).view(b, 3, self.rank, 1, 1)
        Cl = (coeff.unsqueeze(1) * basis).sum(2)
        Cl = 0.10 * torch.tanh(Cl)
        Cl = Cl - Cl.mean(1, keepdim=True)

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
        smooth = F.avg_pool2d(F.pad(gray, (1, 1, 1, 1), mode="replicate"), 3, 1)
        laplacian = (gray - smooth).abs()
        noise = torch.sigmoid(self.noise(torch.cat(
            [fine, mag, laplacian], 1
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

        if not self.training:
            return {"output": out}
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
    field = torch.rand(b, 1, 8, 8, device=clean.device, dtype=clean.dtype)
    field = F.interpolate(field, (h, w), mode="bilinear", align_corners=False)
    field = field / field.amax((-2, -1), keepdim=True).clamp_min(1e-6)
    depth = 0.15 + 0.85*field

    beta0 = clean.new_tensor([0.05, 0.03, 0.01])[None, :, None, None]
    span = clean.new_tensor([0.60, 0.42, 0.29])[None, :, None, None]
    beta = beta0 + eta[:, :3, None, None]*span
    trans = torch.exp(-beta*depth)

    veil = 0.05 + 0.30*eta[:, 3:4, None, None]
    ambient = 0.35 + 0.55 * torch.rand(b, 3, 1, 1, device=clean.device, dtype=clean.dtype)
    x = clean*trans + ambient*(1-trans)*veil

    blur = 0.25*eta[:, 4:5, None, None]
    x_blur = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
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

    l_cf = (rec_loss(oa["output"], reference) +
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
    assert torch.isfinite(out["output"]).all()
    n = nparams(model)
    print(f"Parameters: {n:,} ({n/1e6:.3f} M)")
    return n


if __name__ == "__main__":
    interface_check()
