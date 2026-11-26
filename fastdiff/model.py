import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=1)


def norm(ch):
    return nn.GroupNorm(min(8, ch), ch)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim):
        super().__init__()
        self.n1 = norm(cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, cout)
        self.n2 = norm(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.n = norm(ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.out = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(b, 3, c, h * w).unbind(1)
        a = torch.softmax(q.transpose(1, 2) @ k / math.sqrt(c), dim=-1)
        o = (v @ a.transpose(1, 2)).reshape(b, c, h, w)
        return x + self.out(o)


class UNet(nn.Module):
    def __init__(self, img_ch=1, base=32, mult=(1, 2, 2), emb_dim=128, num_classes=10):
        super().__init__()
        self.base = base
        self.t_mlp = nn.Sequential(nn.Linear(base, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.cls = nn.Embedding(num_classes, emb_dim)
        self.inp = nn.Conv2d(img_ch, base, 3, padding=1)
        chs = [base * m for m in mult]
        self.down_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        c = base
        for i, co in enumerate(chs):
            self.down_blocks.append(ResBlock(c, co, emb_dim))
            c = co
            if i < len(chs) - 1:
                self.downs.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
        self.mid1 = ResBlock(c, c, emb_dim)
        self.mid_attn = Attn(c)
        self.mid2 = ResBlock(c, c, emb_dim)
        self.up_blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i in reversed(range(len(chs))):
            co = chs[i]
            self.up_blocks.append(ResBlock(c + co, co, emb_dim))
            c = co
            if i > 0:
                self.ups.append(nn.Conv2d(c, c, 3, padding=1))
        self.out = nn.Sequential(norm(c), nn.SiLU(), nn.Conv2d(c, img_ch, 3, padding=1))

    def forward(self, x, t, y):
        emb = self.t_mlp(timestep_embedding(t, self.base)) + self.cls(y)
        h = self.inp(x)
        skips = []
        for i, blk in enumerate(self.down_blocks):
            h = blk(h, emb)
            skips.append(h)
            if i < len(self.downs):
                h = self.downs[i](h)
        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)
        for j, blk in enumerate(self.up_blocks):
            h = blk(torch.cat([h, skips.pop()], dim=1), emb)
            if j < len(self.ups):
                h = self.ups[j](F.interpolate(h, scale_factor=2, mode="nearest"))
        return self.out(h)
