import argparse
import time

import torch
import torch.nn.functional as F

from .common import (ckpt_path, clone_eval, ema_update, get_device, load_ckpt, results_dir, save_ckpt,
                     save_json, set_seed)
from .config import get_config
from .data import load_bundle
from .diffusion import Schedule, distill_targets


def distill_round(cfg, teacher_path, n_teacher, out_path):
    dev = get_device()
    set_seed(cfg.seed + n_teacher)
    bundle = load_bundle(cfg)
    x, y = bundle.train_x.to(dev), bundle.train_y.to(dev)
    sch = Schedule(cfg.T, dev)
    teacher, _, _ = load_ckpt(teacher_path, dev)
    teacher.requires_grad_(False)
    student = clone_eval(teacher)
    student.requires_grad_(True)
    student.train()
    ema = clone_eval(student)
    ema.requires_grad_(False)
    opt = torch.optim.Adam(student.parameters(), lr=cfg.distill_lr)
    step, n_student = cfg.T // n_teacher, n_teacher // 2
    hist, t0 = [], time.time()
    every = max(1, cfg.distill_iters // 10)
    for it in range(1, cfg.distill_iters + 1):
        idx = torch.randint(0, x.shape[0], (cfg.batch,), device=dev)
        xb, yb = x[idx], y[idx]
        i = torch.randint(1, n_student + 1, (cfg.batch,), device=dev)
        k_t = 2 * step * i
        z, v_t, _ = distill_targets(teacher, sch, xb, yb, k_t, step)
        pred = student(z, k_t.float() / cfg.T, yb)
        loss = F.mse_loss(pred, v_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        ema_update(ema, student, min(cfg.distill_ema, (1 + it) / (10 + it)))
        if it % every == 0 or it == cfg.distill_iters:
            hist.append({"iter": it, "loss": float(loss.item()), "seconds": round(time.time() - t0, 1)})
            print("distill " + str(n_teacher) + "->" + str(n_student) + " iter " + str(it) + "/"
                  + str(cfg.distill_iters) + " loss " + format(loss.item(), ".4f"), flush=True)
    save_ckpt(out_path, ema, cfg, {"kind": "student", "steps": n_student, "iters": cfg.distill_iters,
                                   "train_seconds": round(time.time() - t0, 1)})
    save_json(results_dir(cfg) / ("student" + str(n_student) + "_loss.json"), hist)
    return out_path


def run_distillation(cfg, force=False):
    prev, n = ckpt_path(cfg, "teacher"), cfg.start_steps
    while n // 2 >= cfg.final_steps:
        out = ckpt_path(cfg, "student" + str(n // 2))
        if out.exists() and not force:
            print("student exists, skipping:", out)
        else:
            distill_round(cfg, prev, n, out)
        prev, n = out, n // 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="cpu")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    run_distillation(get_config(a.profile), a.force)


if __name__ == "__main__":
    main()
