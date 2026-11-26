import argparse
import copy
import time

import torch
import torch.nn.functional as F

from .common import (build_net, ckpt_path, clone_eval, cosine_lr, ema_update, get_device, load_ckpt,
                     results_dir, save_ckpt, save_json, set_seed)
from .config import get_config
from .data import load_bundle
from .diffusion import Schedule, q_sample, v_from


def train(cfg, out_path, iters, init_path=None, label="teacher", lr=None, constant_lr=False):
    dev = get_device()
    set_seed(cfg.seed + (7 if init_path else 0))
    bundle = load_bundle(cfg)
    x, y = bundle.train_x.to(dev), bundle.train_y.to(dev)
    sch = Schedule(cfg.T, dev)
    net = build_net(cfg).to(dev)
    if init_path is not None:
        src, _, _ = load_ckpt(init_path, dev)
        net.load_state_dict(src.state_dict())
    net.train()
    ema = clone_eval(net)
    base_lr = lr if lr is not None else cfg.lr
    opt = torch.optim.Adam(net.parameters(), lr=base_lr)
    hist, t0 = [], time.time()
    every = max(1, iters // 20)
    for it in range(1, iters + 1):
        for gp in opt.param_groups:
            gp["lr"] = base_lr if constant_lr else cosine_lr(it, iters, base_lr)
        idx = torch.randint(0, x.shape[0], (cfg.batch,), device=dev)
        xb, yb = x[idx], y[idx]
        k = torch.randint(1, cfg.T + 1, (cfg.batch,), device=dev)
        eps = torch.randn_like(xb)
        pred = net(q_sample(sch, xb, eps, k), k.float() / cfg.T, yb)
        loss = F.mse_loss(pred, v_from(sch, xb, eps, k))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        decay = cfg.ema if init_path is None else cfg.distill_ema
        ema_update(ema, net, min(decay, (1 + it) / (10 + it)))
        if it % every == 0 or it == iters:
            hist.append({"iter": it, "loss": float(loss.item()), "seconds": round(time.time() - t0, 1)})
            print(label + " iter " + str(it) + "/" + str(iters) + " loss " + format(loss.item(), ".4f")
                  + " elapsed " + str(round(time.time() - t0)) + "s", flush=True)
    save_ckpt(out_path, ema, cfg, {"kind": label, "iters": iters, "train_seconds": round(time.time() - t0, 1)})
    save_json(results_dir(cfg) / (label + "_loss.json"), hist)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="cpu")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = get_config(a.profile)
    out = ckpt_path(cfg, "teacher")
    if out.exists() and not a.force:
        print("teacher exists, skipping:", out)
        return
    train(cfg, out, cfg.teacher_iters)


if __name__ == "__main__":
    main()
