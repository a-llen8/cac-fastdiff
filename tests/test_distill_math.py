import torch
import torch.nn as nn

from fastdiff.diffusion import Schedule, distill_targets, g, predict


class Dummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(0.3))

    def forward(self, x, t, y):
        return self.w * x + t.view(-1, 1, 1, 1) * 0.5 - 0.1


def test_student_one_step_matches_teacher_two_steps():
    torch.manual_seed(0)
    sch = Schedule(64)
    x0 = torch.randn(8, 1, 4, 4)
    y = torch.zeros(8, dtype=torch.long)
    for step in (1, 4, 16):
        for k_val in (2 * step, 4 * step, 64):
            if k_val > 64:
                continue
            k_t = torch.full((8,), k_val, dtype=torch.long)
            z, v_t, z_e = distill_targets(Dummy(), sch, x0, y, k_t, step)
            a_t, s_t = g(sch.alpha, k_t), g(sch.sigma, k_t)
            k_e = k_t - 2 * step
            x0_s = a_t * z - s_t * v_t
            eps_s = s_t * z + a_t * v_t
            z_student = g(sch.alpha, k_e) * x0_s + g(sch.sigma, k_e) * eps_s
            assert torch.allclose(z_student, z_e, atol=1e-4), (step, k_val)


def test_v_param_roundtrip():
    sch = Schedule(64)
    x0 = torch.randn(5, 1, 4, 4)
    eps = torch.randn(5, 1, 4, 4)
    k = torch.tensor([1, 10, 30, 50, 64])
    z = g(sch.alpha, k) * x0 + g(sch.sigma, k) * eps
    v = g(sch.alpha, k) * eps - g(sch.sigma, k) * x0

    class Oracle(nn.Module):
        def forward(self, x, t, y):
            return v

    x0_hat, eps_hat = predict(Oracle(), sch, z, k, torch.zeros(5, dtype=torch.long))
    assert torch.allclose(x0_hat, x0, atol=1e-4)
    assert torch.allclose(eps_hat, eps, atol=1e-4)
