import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

from . import fid as fidlib
from .common import ckpt_path, get_device, load_ckpt, results_dir, set_seed, sync
from .config import get_config
from .data import CLASS_NAMES, eval_labels, load_bundle
from .diffusion import Schedule, ddim_sample, ddpm_sample

LAT_BATCH = 16


def sampler_fn(name):
    return ddim_sample if name == "ddim" else ddpm_sample


def sample_images(net, sch, labels, steps, sampler, noise, seed, dev, batch=100):
    fn = sampler_fn(sampler)
    torch.manual_seed(seed)
    out = []
    for i in range(0, labels.shape[0], batch):
        out.append(fn(net, sch, labels[i:i + batch].to(dev), steps, noise[i:i + batch].to(dev)).cpu())
    return torch.cat(out)


def measure_latency(net, sch, steps, sampler, img_size, dev):
    fn = sampler_fn(sampler)
    y = torch.zeros(LAT_BATCH, dtype=torch.long, device=dev)
    noise = torch.randn(LAT_BATCH, 1, img_size, img_size, device=dev)
    fn(net, sch, y, steps, noise)
    times = []
    for _ in range(3):
        sync(dev)
        t0 = time.perf_counter()
        fn(net, sch, y, steps, noise)
        sync(dev)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def reference_stats(cfg, bundle, dev, rdir):
    path = rdir / "fid_ref.npz"
    if path.exists():
        d = np.load(path)
        return d["mu"], d["sigma"]
    feats = fidlib.features(bundle.train_x[:cfg.fid_ref], dev)
    mu, sigma = fidlib.stats(feats)
    np.savez(path, mu=mu, sigma=sigma)
    return mu, sigma


def real_floor_images(bundle, labels):
    counts = np.bincount(labels.numpy(), minlength=10)
    return torch.cat([bundle.held_x[c][:counts[c]] for c in range(10)])


def make_grid(rows, scale=3, label_w=150):
    n_cols = rows[0][1].shape[0]
    h = rows[0][1].shape[-1] * scale
    img = Image.new("L", (label_w + n_cols * h, len(rows) * h), 255)
    draw = ImageDraw.Draw(img)
    for r, (name, ims) in enumerate(rows):
        draw.text((4, r * h + h // 2 - 5), name, fill=0)
        for c in range(n_cols):
            a = ((ims[c, 0].numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            tile = Image.fromarray(a).resize((h, h), Image.NEAREST)
            img.paste(tile, (label_w + c * h, r * h))
    return img


def run(cfg, force=False):
    rdir = results_dir(cfg)
    out_csv = rdir / "benchmark.csv"
    if out_csv.exists() and not force:
        print("benchmark exists, skipping:", out_csv)
        return pd.read_csv(out_csv)
    dev = get_device()
    bundle = load_bundle(cfg)
    sch = Schedule(cfg.T, dev)
    labels = eval_labels(bundle, cfg.fid_samples, cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed + 99)
    noise = torch.randn(cfg.fid_samples, 1, cfg.img_size, cfg.img_size, generator=g)
    mu_r, s_r = reference_stats(cfg, bundle, dev, rdir)

    rows = []
    floor = real_floor_images(bundle, labels)
    mu, s = fidlib.stats(fidlib.features(floor, dev))
    rows.append(dict(group="real held-out", model="real", sampler="none", nfe=0,
                     fid=fidlib.fid_from_stats(mu, s, mu_r, s_r), ms_per_image=0.0, n_images=int(floor.shape[0])))
    print("real floor FID", round(rows[-1]["fid"], 2), flush=True)

    jobs = [("baseline", "teacher", "ddim", n) for n in cfg.nfe_ddim]
    jobs += [("baseline", "teacher", "ddpm", n) for n in cfg.nfe_ddpm]
    if ckpt_path(cfg, "control").exists():
        jobs += [("control", "control", "ddim", n) for n in cfg.control_nfe]
    jobs += [("distilled", "student" + str(n), "ddim", n) for n in sorted(cfg.student_steps)]
    nets = {}
    for group, kind, sampler, nfe in jobs:
        if kind not in nets:
            nets[kind] = load_ckpt(ckpt_path(cfg, kind), dev)[0]
        net = nets[kind]
        t0 = time.time()
        imgs = sample_images(net, sch, labels, nfe, sampler, noise, cfg.seed + nfe, dev)
        mu, s = fidlib.stats(fidlib.features(imgs, dev))
        score = fidlib.fid_from_stats(mu, s, mu_r, s_r)
        lat = measure_latency(net, sch, nfe, sampler, cfg.img_size, dev)
        rows.append(dict(group=group, model=kind, sampler=sampler, nfe=nfe, fid=score,
                         ms_per_image=1000.0 * lat / LAT_BATCH, n_images=int(imgs.shape[0])))
        print(group, sampler, "NFE", nfe, "FID", round(score, 2), "ms/img", round(rows[-1]["ms_per_image"], 2),
              "(" + str(round(time.time() - t0)) + "s)", flush=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    df.to_json(rdir / "benchmark.json", orient="records", indent=2)

    cls = torch.arange(10)
    g2 = torch.Generator().manual_seed(cfg.seed + 5)
    n10 = torch.randn(10, 1, cfg.img_size, cfg.img_size, generator=g2)
    grid_rows = [("real", real_floor_images_by_class(bundle))]
    shown = sorted(cfg.student_steps)
    for n in shown:
        if n in cfg.nfe_ddim:
            grid_rows.append(("baseline DDIM " + str(n), sample_images(nets["teacher"], sch, cls, n, "ddim", n10, 1, dev)))
        grid_rows.append(("distilled " + str(n), sample_images(nets["student" + str(n)], sch, cls, n, "ddim", n10, 1, dev)))
    top = max(cfg.nfe_ddim)
    grid_rows.append(("baseline DDIM " + str(top), sample_images(nets["teacher"], sch, cls, top, "ddim", n10, 1, dev)))
    make_grid(grid_rows).save(rdir / "samples_grid.png")
    plot(df, rdir)
    return df


def real_floor_images_by_class(bundle):
    return torch.stack([bundle.held_x[c][0] for c in range(10)])


def plot(df, rdir):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    styles = {("baseline", "ddim"): ("o-", "Baseline, DDIM sampler"), ("baseline", "ddpm"): ("s--", "Baseline, DDPM sampler"),
              ("control", "ddim"): ("^:", "Control (baseline trained longer), DDIM"), ("distilled", "ddim"): ("D-", "Distilled student")}
    for (grp, smp), (fmt, lab) in styles.items():
        d = df[(df.group == grp) & (df.sampler == smp)].sort_values("nfe")
        if len(d):
            ax[0].plot(d.nfe, d.fid, fmt, label=lab)
            ax[1].plot(d.ms_per_image, d.fid, fmt, label=lab)
    floor = df[df.group == "real held-out"].fid.iloc[0]
    for a in ax:
        a.axhline(floor, color="gray", ls=":", label="Real images (noise floor)")
        a.set_ylabel("FID (lower is better)")
        a.set_xscale("log", base=2) if a is ax[0] else a.set_xscale("log")
        a.grid(alpha=0.3)
    ax[0].set_xlabel("Network evaluations per image (NFE)")
    ax[1].set_xlabel("Latency per image (ms)")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(rdir / "fid_vs_nfe.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="cpu")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    run(get_config(a.profile), a.force)


if __name__ == "__main__":
    main()
