import argparse
import time

import pandas as pd

from . import benchmark, distill, downstream
from .common import ckpt_path, results_dir, save_json
from .config import get_config
from .data import CLASS_NAMES, load_bundle
from .train_teacher import train


def md_table(df, cols, fmt):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt.get(c, str)(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_summary(cfg):
    rdir = results_dir(cfg)
    out = ["# Results summary (profile: " + cfg.name + ")", ""]
    b = rdir / "benchmark.csv"
    if b.exists():
        df = pd.read_csv(b)
        out += ["## FID vs steps and latency", "",
                md_table(df, ["group", "sampler", "nfe", "fid", "ms_per_image", "n_images"],
                         {"fid": lambda v: format(v, ".2f"), "ms_per_image": lambda v: format(v, ".2f"),
                          "nfe": lambda v: str(int(v)), "n_images": lambda v: str(int(v))}), ""]
    d = rdir / "downstream_summary.csv"
    if d.exists():
        df = pd.read_csv(d)
        out += ["## Minority-class F1 (class " + str(cfg.minority_class) + ", " + CLASS_NAMES[cfg.minority_class] + ")", "",
                md_table(df, ["condition", "minority_f1_mean", "minority_f1_std", "macro_f1_mean", "accuracy_mean", "generation_seconds"],
                         {c: (lambda v: "-" if pd.isna(v) else format(v, ".3f")) for c in
                          ["minority_f1_mean", "minority_f1_std", "macro_f1_mean", "accuracy_mean"]}
                         | {"generation_seconds": lambda v: "-" if pd.isna(v) else format(v, ".1f")}), ""]
    (rdir / "summary.md").write_text("\n".join(out), encoding="utf-8")
    print("wrote", rdir / "summary.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="cpu")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-downstream", action="store_true")
    a = ap.parse_args()
    cfg = get_config(a.profile)
    times, t0 = {}, time.time()

    def mark(name):
        times[name] = round(time.time() - t0, 1)
        save_json(results_dir(cfg) / "run_times.json", times)

    bundle = load_bundle(cfg)
    print("train images:", len(bundle.train_y), "per class:", [int((bundle.train_y == c).sum()) for c in range(10)], flush=True)
    teacher = ckpt_path(cfg, "teacher")
    if a.force or not teacher.exists():
        train(cfg, teacher, cfg.teacher_iters)
    mark("teacher_done_s")
    distill.run_distillation(cfg, a.force)
    mark("distill_done_s")
    control = ckpt_path(cfg, "control")
    if a.force or not control.exists():
        train(cfg, control, cfg.control_iters, init_path=teacher, label="control", lr=cfg.distill_lr, constant_lr=True)
    mark("control_done_s")
    benchmark.run(cfg, a.force)
    mark("benchmark_done_s")
    if not a.skip_downstream:
        downstream.run(cfg, a.force)
        mark("downstream_done_s")
    write_summary(cfg)


if __name__ == "__main__":
    main()
