from dataclasses import dataclass, asdict, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"


@dataclass
class Config:
    name: str = "cpu"
    seed: int = 0
    img_size: int = 16
    base_ch: int = 32
    ch_mult: tuple = (1, 2, 2)
    emb_dim: int = 128
    T: int = 1024
    batch: int = 128
    lr: float = 5e-4
    distill_lr: float = 2e-4
    teacher_iters: int = 2000
    distill_iters: int = 400
    start_steps: int = 64
    final_steps: int = 4
    ema: float = 0.999
    distill_ema: float = 0.995
    majority_n: int = 3000
    minority_class: int = 6
    minority_n: int = 300
    fid_ref: int = 1000
    fid_samples: int = 300
    nfe_ddim: tuple = (4, 8, 16, 64)
    nfe_ddpm: tuple = (64,)
    control_nfe: tuple = (4, 8)
    synth_n: int = 1000
    clf_epochs: int = 3
    clf_seeds: int = 5

    @property
    def control_iters(self):
        return self.distill_iters * len(self.student_steps)

    @property
    def student_steps(self):
        out, n = [], self.start_steps // 2
        while n >= self.final_steps:
            out.append(n)
            n //= 2
        return out

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        names = {f.name for f in fields(Config)}
        d = {k: v for k, v in d.items() if k in names}
        for k in ("ch_mult", "nfe_ddim", "nfe_ddpm", "control_nfe"):
            if k in d:
                d[k] = tuple(d[k])
        return Config(**d)


PROFILES = {
    "smoke": dict(name="smoke", base_ch=16, ch_mult=(1, 2), emb_dim=32, batch=32,
                  teacher_iters=30, distill_iters=10, start_steps=8, final_steps=2,
                  majority_n=100, minority_n=20, fid_ref=100, fid_samples=100,
                  nfe_ddim=(2, 4, 8), nfe_ddpm=(8,), control_nfe=(2,), synth_n=50, clf_epochs=1, clf_seeds=2),
    "cpu": dict(name="cpu"),
    "full": dict(name="full", img_size=32, base_ch=64, ch_mult=(1, 2, 2, 2), emb_dim=256, batch=128,
                 teacher_iters=40000, distill_iters=5000, start_steps=128, final_steps=4,
                 majority_n=6000, minority_n=600, fid_ref=10000, fid_samples=5000,
                 nfe_ddim=(2, 4, 8, 16, 32, 64, 128), nfe_ddpm=(32, 128, 512), control_nfe=(4, 8),
                 synth_n=3000, clf_epochs=5, clf_seeds=5),
}


def get_config(profile):
    if profile not in PROFILES:
        raise SystemExit("unknown profile: " + profile + " (use one of " + ", ".join(PROFILES) + ")")
    return Config(**PROFILES[profile])
