import gzip
import struct
import urllib.request
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .config import ROOT

BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def _download(name):
    folder = ROOT / "data" / "fashion-mnist"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if not path.exists() or path.stat().st_size == 0:
        tmp = folder / (name + ".part")
        urllib.request.urlretrieve(BASE_URL + name, tmp)
        tmp.replace(path)
    return path


def _read_idx(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic = struct.unpack(">I", data[:4])[0]
    ndim = magic & 0xFF
    dims = struct.unpack(">" + "I" * ndim, data[4:4 + 4 * ndim])
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_raw(split):
    x = _read_idx(_download(FILES[split + "_x"]))
    y = _read_idx(_download(FILES[split + "_y"])).astype(np.int64)
    return x, y


def split_imbalanced(y, majority_n, minority_class, minority_n, seed=0):
    rng = np.random.RandomState(seed)
    train_idx, held_idx = [], []
    for c in range(10):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = minority_n if c == minority_class else majority_n
        train_idx.append(idx[:n])
        held_idx.append(idx[n:])
    train_idx = np.concatenate(train_idx)
    rng.shuffle(train_idx)
    return train_idx, held_idx


def to_tensor(x_uint8, img_size):
    t = torch.from_numpy(np.ascontiguousarray(x_uint8)).float().div(127.5).sub(1.0).unsqueeze(1)
    if img_size == 32:
        t = F.pad(t, (2, 2, 2, 2), value=-1.0)
    elif img_size != 28:
        t = F.interpolate(t, size=(img_size, img_size), mode="bilinear", align_corners=False, antialias=True)
    return t.clamp(-1, 1)


@dataclass
class Bundle:
    train_x: torch.Tensor
    train_y: torch.Tensor
    held_x: list
    test_x: torch.Tensor
    test_y: torch.Tensor
    proportions: np.ndarray


def load_bundle(cfg):
    x, y = load_raw("train")
    tx, ty = load_raw("test")
    tr, held = split_imbalanced(y, cfg.majority_n, cfg.minority_class, cfg.minority_n, seed=cfg.seed)
    train_y = y[tr]
    prop = np.bincount(train_y, minlength=10) / len(train_y)
    return Bundle(
        train_x=to_tensor(x[tr], cfg.img_size),
        train_y=torch.from_numpy(train_y),
        held_x=[to_tensor(x[h], cfg.img_size) for h in held],
        test_x=to_tensor(tx, cfg.img_size),
        test_y=torch.from_numpy(ty),
        proportions=prop,
    )


def eval_labels(bundle, n, seed):
    rng = np.random.RandomState(seed + 4242)
    return torch.from_numpy(rng.choice(10, size=n, p=bundle.proportions).astype(np.int64))
