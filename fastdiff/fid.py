import numpy as np
import torch

_MODEL = {}


def _inception(device):
    key = str(device)
    if key not in _MODEL:
        from pytorch_fid.inception import InceptionV3
        _MODEL[key] = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
    return _MODEL[key]


@torch.no_grad()
def features(images, device, batch=50):
    """images: tensor in [-1, 1], shape [N, 1, H, W]. Returns [N, 2048] Inception pool features."""
    model = _inception(device)
    out = []
    for i in range(0, images.shape[0], batch):
        x = ((images[i:i + batch].to(device) + 1.0) / 2.0).clamp(0, 1).repeat(1, 3, 1, 1)
        out.append(model(x)[0].squeeze(-1).squeeze(-1).cpu().numpy())
    return np.concatenate(out)


def stats(feats):
    return feats.mean(axis=0), np.cov(feats, rowvar=False)


def fid_from_stats(mu1, s1, mu2, s2):
    from pytorch_fid.fid_score import calculate_frechet_distance
    return float(calculate_frechet_distance(mu1, s1, mu2, s2))
