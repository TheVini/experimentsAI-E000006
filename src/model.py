import math
import torch
import torch.nn as nn

EPS = 4e-3          # keeps points strictly inside the ball in float32
C = 1.0             # default curvature (version 1: fixed; r2: tuned for the hyperbolic arms)
CLIP_R = 2.3        # Khrulkov et al. feature clipping radius (in tangent space, before the exponential map)


def mobius_add(u, v, c):
    uv = (u * v).sum(-1, keepdim=True)
    u2 = (u * u).sum(-1, keepdim=True)
    v2 = (v * v).sum(-1, keepdim=True)
    num = (1 + 2 * c * uv + c * v2) * u + (1 - c * u2) * v
    return num / (1 + 2 * c * uv + c * c * u2 * v2).clamp_min(1e-6)


def expmap0(v, c):
    n = v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.tanh(math.sqrt(c) * n) * v / (math.sqrt(c) * n)


def project(x, c):
    maxn = (1 - EPS) / math.sqrt(c)
    n = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.where(n > maxn, x / n * maxn, x)


class PoincareMLR(nn.Module):
    """Multinomial logistic regression in the Poincare ball (Ganea et al. 2018, eq. 25).

    Class k has a point p_k = expmap0(z_k) and a tangent normal a_k. Parameters per class: 2 * dim.
    logit_k(x) = lambda_{p_k} |a_k| / sqrt(c) * asinh( 2 sqrt(c) <-p_k (+) x, a_k> / ((1 - c |-p_k (+) x|^2) |a_k|) )
    """

    def __init__(self, dim, n_classes, init_mult=1.0, c=1.0):
        super().__init__()
        self.c = c
        self.z = nn.Parameter(torch.randn(n_classes, dim) * 0.05)
        self.a = nn.Parameter(torch.randn(n_classes, dim) * (init_mult / math.sqrt(dim)))

    def forward(self, x):                                   # x: (B, dim) points in the ball
        c = self.c
        p = project(expmap0(self.z.float(), c), c)          # (K, dim)
        a = self.a.float()
        lam = 2.0 / (1 - c * (p * p).sum(-1)).clamp_min(1e-6)      # (K,)
        an = a.norm(dim=-1).clamp_min(1e-6)                 # (K,)
        xm = mobius_add((-p).unsqueeze(0), x.float().unsqueeze(1), c)   # (B, K, dim)
        xm_sq = (xm * xm).sum(-1)
        dot = (xm * a.unsqueeze(0)).sum(-1)
        arg = 2 * math.sqrt(c) * dot / ((1 - c * xm_sq).clamp_min(1e-6) * an)
        return lam * an / math.sqrt(c) * torch.asinh(arg)


ARMS = {  # (geometry, embedding dim, clip)
    "euclid": ("euclid", 64, False),
    "hyp": ("hyp", 64, True),
    "hyp_noclip": ("hyp", 64, False),
    "euclid_wide": ("euclid", 96, False),
}


def conv_block(cin, cout, pool):
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return layers


class Net(nn.Module):
    """Shared conv trunk -> Linear embedding (+BatchNorm) -> classifier whose geometry is under test."""

    def __init__(self, arm, init_mult=1.0, curv=C, clip_r=CLIP_R):
        super().__init__()
        self.curv, self.clip_r = curv, clip_r
        self.geom, dim, self.clip = ARMS[arm]
        self.trunk = nn.Sequential(
            *conv_block(3, 64, False), *conv_block(64, 64, True),
            *conv_block(64, 128, True), *conv_block(128, 128, True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.emb = nn.Linear(128, dim)
        self.bn = nn.BatchNorm1d(dim)
        nn.init.normal_(self.emb.weight, std=1.0 / math.sqrt(128)); nn.init.zeros_(self.emb.bias)
        if self.geom == "euclid":
            self.cls = nn.Linear(dim, 100)
            nn.init.normal_(self.cls.weight, std=init_mult / math.sqrt(dim)); nn.init.zeros_(self.cls.bias)
        else:
            self.cls = PoincareMLR(dim, 100, init_mult, curv)

    def forward(self, x):
        e = self.bn(self.emb(self.trunk(x)))
        if self.geom == "euclid":
            return self.cls(e)
        with torch.autocast("cuda", enabled=False):
            e = e.float()
            if self.clip:
                n = e.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                e = e * torch.clamp(self.clip_r / n, max=1.0)
            return self.cls(project(expmap0(e, self.curv), self.curv))
