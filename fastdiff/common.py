import copy
import json
import math
import random

import numpy as np
import torch

from .config import CKPT_DIR, RESULTS_DIR, Config
from .model import UNet


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_net(cfg):
    return UNet(1, cfg.base_ch, tuple(cfg.ch_mult), cfg.emb_dim, 10)


def ckpt_path(cfg, kind):
    return CKPT_DIR / (cfg.name + "_" + kind + ".pt")


def results_dir(cfg):
    d = RESULTS_DIR / cfg.name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_ckpt(path, net, cfg, extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "cfg": cfg.to_dict(), "extra": extra}, path)


def load_ckpt(path, device):
    d = torch.load(path, map_location=device, weights_only=True)
    cfg = Config.from_dict(d["cfg"])
    net = build_net(cfg)
    net.load_state_dict(d["state"])
    net.to(device).eval()
    return net, cfg, d["extra"]


def ema_update(ema, net, decay):
    with torch.no_grad():
        for pe, p in zip(ema.parameters(), net.parameters()):
            pe.mul_(decay).add_(p.detach(), alpha=1.0 - decay)


def cosine_lr(it, total, base, warmup=100, floor=0.1):
    if it < warmup:
        return base * (it + 1) / warmup
    p = (it - warmup) / max(1, total - warmup)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def clone_eval(net):
    return copy.deepcopy(net).eval()
