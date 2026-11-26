import argparse
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .common import ckpt_path, get_device, load_ckpt, results_dir
from .config import get_config
from .data import CLASS_NAMES
from .diffusion import Schedule, ddim_sample


class Generator:
    def __init__(self, profile):
        self.cfg = get_config(profile)
        self.dev = get_device()
        self.sch = Schedule(self.cfg.T, self.dev)
        self.nets = {}
        self.options = {}
        for n in sorted(self.cfg.student_steps):
            self.options["Distilled model, " + str(n) + " steps (fast)"] = ("student" + str(n), n)
        for n in sorted(self.cfg.nfe_ddim):
            self.options["Baseline model, DDIM, " + str(n) + " steps"] = ("teacher", n)

    def net(self, kind):
        if kind not in self.nets:
            net = load_ckpt(ckpt_path(self.cfg, kind), self.dev)[0]
            size = self.cfg.img_size
            with torch.no_grad():
                net(torch.zeros(1, 1, size, size, device=self.dev), torch.zeros(1, device=self.dev),
                    torch.zeros(1, dtype=torch.long, device=self.dev))
            self.nets[kind] = net
        return self.nets[kind]

    def generate(self, class_idx, n_images, option, seed):
        kind, steps = self.options[option]
        net = self.net(kind)
        gen = torch.Generator().manual_seed(int(seed))
        noise = torch.randn(int(n_images), 1, self.cfg.img_size, self.cfg.img_size, generator=gen).to(self.dev)
        labels = torch.full((int(n_images),), int(class_idx), dtype=torch.long, device=self.dev)
        t0 = time.perf_counter()
        imgs = ddim_sample(net, self.sch, labels, steps, noise).cpu()
        return imgs, time.perf_counter() - t0, steps


def to_pil(t, scale=1):
    a = ((t[0].numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(a)
    return im.resize((a.shape[1] * scale, a.shape[0] * scale), Image.BICUBIC) if scale > 1 else im


def build_app(gen):
    import gradio as gr

    def run(class_name, n_images, option, seed):
        cidx = CLASS_NAMES.index(class_name)
        imgs, secs, steps = gen.generate(cidx, n_images, option, seed)
        gallery = [to_pil(i, 8) for i in imgs]
        folder = Path(tempfile.mkdtemp())
        zpath = folder / ("synthetic_" + class_name.replace("/", "-").replace(" ", "_") + ".zip")
        with zipfile.ZipFile(zpath, "w") as z:
            for j, i in enumerate(imgs):
                p = folder / (str(j).zfill(3) + ".png")
                to_pil(i).save(p)
                z.write(p, p.name)
        msg = ("Generated " + str(int(n_images)) + " image(s) of **" + class_name + "** with " + str(steps)
               + " network passes in **" + format(secs * 1000, ".0f") + " ms** ("
               + format(secs * 1000 / int(n_images), ".1f") + " ms per image) on " + gen.dev.type.upper() + ".")
        return gallery, msg, str(zpath)

    fast_key = [k for k in gen.options if k.startswith("Distilled")][0]
    slow_key = [k for k in gen.options if k.startswith("Baseline")][-1]

    def compare(class_name, n_images, seed):
        cidx = CLASS_NAMES.index(class_name)
        a, ta, sa = gen.generate(cidx, n_images, fast_key, seed)
        b, tb, sb = gen.generate(cidx, n_images, slow_key, seed)
        msg = ("Distilled: " + str(sa) + " passes, " + format(ta * 1000, ".0f") + " ms. Baseline: " + str(sb)
               + " passes, " + format(tb * 1000, ".0f") + " ms. Speed-up: **" + format(tb / ta, ".1f")
               + "x** (same random noise, same class).")
        return [to_pil(i, 8) for i in a], [to_pil(i, 8) for i in b], msg

    rdir = results_dir(gen.cfg)
    with gr.Blocks(title="Fast synthetic image generator") as demo:
        gr.Markdown("# Fast synthetic image generator\nClass-conditional diffusion model with progressive "
                    "distillation (CAC project). Use it to create extra images for an under-represented class.")
        with gr.Tabs():
            with gr.Tab("Generate"):
                with gr.Row():
                    cls = gr.Dropdown(CLASS_NAMES, value=CLASS_NAMES[gen.cfg.minority_class], label="Class")
                    opt = gr.Dropdown(list(gen.options), value=fast_key, label="Model and steps")
                with gr.Row():
                    num = gr.Slider(1, 32, value=16, step=1, label="Number of images")
                    seed = gr.Number(value=0, precision=0, label="Seed")
                btn = gr.Button("Generate")
                out_g = gr.Gallery(label="Generated images", columns=8, height=300)
                out_m = gr.Markdown()
                out_f = gr.File(label="Download images (ZIP, native resolution)")
                btn.click(run, [cls, num, opt, seed], [out_g, out_m, out_f])
            with gr.Tab("Speed comparison"):
                with gr.Row():
                    cls2 = gr.Dropdown(CLASS_NAMES, value=CLASS_NAMES[gen.cfg.minority_class], label="Class")
                    num2 = gr.Slider(1, 16, value=8, step=1, label="Number of images")
                    seed2 = gr.Number(value=0, precision=0, label="Seed")
                btn2 = gr.Button("Compare")
                gr.Markdown("Fast = " + fast_key + ". Slow = " + slow_key + ".")
                out_a = gr.Gallery(label="Distilled model", columns=8, height=200)
                out_b = gr.Gallery(label="Baseline model", columns=8, height=200)
                out_c = gr.Markdown()
                btn2.click(compare, [cls2, num2, seed2], [out_a, out_b, out_c])
            with gr.Tab("Benchmark results"):
                if (rdir / "fid_vs_nfe.png").exists():
                    gr.Image(str(rdir / "fid_vs_nfe.png"), label="FID vs steps and latency")
                if (rdir / "benchmark.csv").exists():
                    gr.Dataframe(pd.read_csv(rdir / "benchmark.csv").round(2), label="benchmark.csv")
                if (rdir / "samples_grid.png").exists():
                    gr.Image(str(rdir / "samples_grid.png"), label="Samples: same noise and class per column")
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="cpu")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build_app(Generator(a.profile)).launch(share=a.share)


if __name__ == "__main__":
    main()
