import torch


class Schedule:
    """Linear-beta DDPM schedule on T discrete steps. Index 0 is the clean image."""

    def __init__(self, T=1024, device="cpu", beta_start=1e-4, beta_end=0.02):
        betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
        ab = torch.cumprod(1.0 - betas, dim=0)
        ab = torch.cat([torch.ones(1, dtype=torch.float64), ab])
        self.T = T
        self.ab = ab.float().to(device)
        self.alpha = ab.sqrt().float().to(device)
        self.sigma = (1.0 - ab).sqrt().float().to(device)


def g(arr, k):
    return arr[k].view(-1, 1, 1, 1)


def q_sample(sch, x0, eps, k):
    return g(sch.alpha, k) * x0 + g(sch.sigma, k) * eps


def v_from(sch, x0, eps, k):
    return g(sch.alpha, k) * eps - g(sch.sigma, k) * x0


def predict(net, sch, x, k, y):
    """Network predicts v. Returns x0_hat, eps_hat."""
    v = net(x, k.float() / sch.T, y)
    a, s = g(sch.alpha, k), g(sch.sigma, k)
    return a * x - s * v, s * x + a * v


def _grid(sch, steps):
    return torch.linspace(sch.T, 0, steps + 1).round().long().tolist()


@torch.no_grad()
def ddim_sample(net, sch, y, steps, noise, clip=True):
    x = noise
    grid = _grid(sch, steps)
    for i in range(steps):
        k, kp = grid[i], grid[i + 1]
        kk = torch.full((x.shape[0],), k, dtype=torch.long, device=x.device)
        x0, eps = predict(net, sch, x, kk, y)
        if clip:
            x0 = x0.clamp(-1, 1)
            eps = (x - sch.alpha[k] * x0) / sch.sigma[k]
        x = sch.alpha[kp] * x0 + sch.sigma[kp] * eps
    return x.clamp(-1, 1)


@torch.no_grad()
def ddpm_sample(net, sch, y, steps, noise, clip=True):
    """Ancestral (stochastic) DDPM sampling on a respaced grid."""
    x = noise
    grid = _grid(sch, steps)
    for i in range(steps):
        k, kp = grid[i], grid[i + 1]
        kk = torch.full((x.shape[0],), k, dtype=torch.long, device=x.device)
        x0, _ = predict(net, sch, x, kk, y)
        if clip:
            x0 = x0.clamp(-1, 1)
        ab_k, ab_kp = sch.ab[k], sch.ab[kp]
        ratio = ab_k / ab_kp
        beta = 1.0 - ratio
        mean = ab_kp.sqrt() * beta / (1.0 - ab_k) * x0 + ratio.sqrt() * (1.0 - ab_kp) / (1.0 - ab_k) * x
        if kp > 0:
            var = beta * (1.0 - ab_kp) / (1.0 - ab_k)
            x = mean + var.sqrt() * torch.randn_like(x)
        else:
            x = mean
    return x.clamp(-1, 1)


def distill_targets(teacher, sch, x0, y, k_t, step):
    """Progressive distillation target (Salimans and Ho, 2022).

    Teacher takes two DDIM steps of size `step` from k_t. The student must reach the same point in one
    DDIM step of size 2*step. Returns noisy input z, v-target, and the teacher two-step result.
    """
    eps = torch.randn_like(x0)
    a_t, s_t = g(sch.alpha, k_t), g(sch.sigma, k_t)
    z = a_t * x0 + s_t * eps
    with torch.no_grad():
        x0_1, eps_1 = predict(teacher, sch, z, k_t, y)
        k_m = k_t - step
        z_m = g(sch.alpha, k_m) * x0_1 + g(sch.sigma, k_m) * eps_1
        x0_2, eps_2 = predict(teacher, sch, z_m, k_m, y)
        k_e = k_t - 2 * step
        a_e, s_e = g(sch.alpha, k_e), g(sch.sigma, k_e)
        z_e = a_e * x0_2 + s_e * eps_2
        ratio = s_e / s_t
        x_tilde = (z_e - ratio * z) / (a_e - ratio * a_t)
        eps_tilde = (z - a_t * x_tilde) / s_t
        v_tilde = a_t * eps_tilde - s_t * x_tilde
    return z, v_tilde, z_e
