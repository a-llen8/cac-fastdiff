import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score

from .benchmark import make_grid, sample_images
from .common import ckpt_path, get_device, load_ckpt, results_dir, set_seed
from .config import get_config
from .data import load_bundle
from .diffusion import Schedule


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 16, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = F.adaptive_avg_pool2d(x, 4).flatten(1)
        return self.fc2(F.relu(self.fc1(x)))


def train_eval(x, y, test_x, test_y, epochs, seed, dev, minority):
    set_seed(seed)
    model = SmallCNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    x, y = x.to(dev), y.to(dev)
    n = x.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(test_x[i:i + 1000].to(dev)).argmax(1).cpu() for i in range(0, test_x.shape[0], 1000)])
    yt, yp = test_y.numpy(), pred.numpy()
    return dict(minority_f1=f1_score(yt, yp, labels=[minority], average=None)[0],
                minority_precision=precision_score(yt, yp, labels=[minority], average=None, zero_division=0)[0],
                minority_recall=recall_score(yt, yp, labels=[minority], average=None, zero_division=0)[0],
                macro_f1=f1_score(yt, yp, average="macro"), accuracy=float((yt == yp).mean()))


def gen_specs(cfg):
    low = sorted(cfg.student_steps)[:2]
    base = sorted(set(low + [max(cfg.nfe_ddim)]))
    return ([("baseline DDIM", "teacher", n) for n in base]
            + [("distilled", "student" + str(n), n) for n in low])


def run(cfg, force=False):
    rdir = results_dir(cfg)
    out_csv = rdir / "downstream.csv"
    if out_csv.exists() and not force:
        print("downstream exists, skipping:", out_csv)
        return
    dev = get_device()
    bundle = load_bundle(cfg)
    sch = Schedule(cfg.T, dev)
    m = cfg.minority_class
    labels = torch.full((cfg.synth_n,), m, dtype=torch.long)
    g = torch.Generator().manual_seed(cfg.seed + 321)
    noise = torch.randn(cfg.synth_n, 1, cfg.img_size, cfg.img_size, generator=g)

    synth, gen_info, grid_rows = {}, [], []
    for group, kind, n in gen_specs(cfg):
        net = load_ckpt(ckpt_path(cfg, kind), dev)[0]
        t0 = time.time()
        imgs = sample_images(net, sch, labels, n, "ddim", noise, cfg.seed + n, dev)
        secs = time.time() - t0
        name = group + " (" + str(n) + " steps)"
        synth[name] = imgs
        gen_info.append(dict(condition="+ synthetic: " + name, generation_seconds=round(secs, 1), n_synthetic=cfg.synth_n))
        grid_rows.append((name, imgs[:10]))
        print("generated", cfg.synth_n, "images:", name, round(secs, 1), "s", flush=True)
    make_grid(grid_rows).save(rdir / "synthetic_minority.png")

    rx, ry = bundle.train_x, bundle.train_y
    real_min = rx[ry == m]
    conditions = {"real only (imbalanced)": (rx, ry)}
    gp = torch.Generator().manual_seed(cfg.seed + 11)
    dup = real_min[torch.randint(0, real_min.shape[0], (cfg.synth_n,), generator=gp)]
    conditions["+ oversampling (duplicates)"] = (torch.cat([rx, dup]), torch.cat([ry, labels]))
    for name, imgs in synth.items():
        conditions["+ synthetic: " + name] = (torch.cat([rx, imgs]), torch.cat([ry, labels]))

    rows = []
    for cname, (x, y) in conditions.items():
        for s in range(cfg.clf_seeds):
            r = train_eval(x, y, bundle.test_x, bundle.test_y, cfg.clf_epochs, 1000 + s, dev, m)
            r.update(condition=cname, seed=s)
            rows.append(r)
        print("classifier done:", cname, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    summ = df.groupby("condition", sort=False).agg(
        minority_f1_mean=("minority_f1", "mean"), minority_f1_std=("minority_f1", "std"),
        minority_recall_mean=("minority_recall", "mean"), minority_precision_mean=("minority_precision", "mean"),
        macro_f1_mean=("macro_f1", "mean"), accuracy_mean=("accuracy", "mean")).reset_index()
    info = pd.DataFrame(gen_info)
    summ = summ.merge(info, on="condition", how="left")
    summ.to_csv(rdir / "downstream_summary.csv", index=False)
    print(summ.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="cpu")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    run(get_config(a.profile), a.force)


if __name__ == "__main__":
    main()
