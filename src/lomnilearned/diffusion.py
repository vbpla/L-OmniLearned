import torch
import torch.nn as nn
import numpy as np
from torchdiffeq import odeint

from lomnilearned.coords import collider_to_fourmomenta, fourmomenta_to_collider


class MPFourier(nn.Module):
    def __init__(self, num_channels, bandwidth=1):
        super().__init__()
        self.register_buffer("freqs", 2 * np.pi * torch.randn(num_channels) * bandwidth)
        self.register_buffer("phases", 2 * np.pi * torch.rand(num_channels))

    def forward(self, x):
        y = x.to(torch.float32)
        y = y.ger(self.freqs.to(torch.float32))
        y = y + self.phases.to(torch.float32)
        y = y.cos() * np.sqrt(2)
        return x.unsqueeze(-1) * y.to(x.dtype)


def get_logsnr_alpha_sigma(time, shift=1.0):
    alpha = (1.0 - time)[:, None, None]
    sigma = time[:, None, None]
    logsnr = -2 * torch.log(sigma / (alpha + 1e-6))
    return logsnr, alpha, sigma


def get_ad_eps(x, mask):
    means = torch.tensor([0.0, 0.0, 1.11398, 1.43384], device=x.device)
    stds = torch.tensor(
        [0.270949, 0.27426, 1.30273, 1.33559],
        device=x.device,
    )

    if x.shape[-1] == 4:
        means = means.view(1, 1, 4)
        stds = stds.view(1, 1, 4)
        eps = torch.randn_like(x) * stds + means
    else:
        eps = torch.randn_like(x)

    return eps * mask


def perturb(x, time):
    # x arrives in collider features; the diffusion runs in (E, px, py, pz),
    # with the fitted collider noise pushed forward through the same map so
    # the base distribution stays physical.
    mask = x[:, :, 2:3] != 0
    eps = get_ad_eps(x, mask)
    x = collider_to_fourmomenta(x, mask)
    eps = collider_to_fourmomenta(eps, mask)
    logsnr, alpha, sigma = get_logsnr_alpha_sigma(time)
    z = alpha * x + sigma * eps
    return z, eps - x, torch.ones_like(x)


def network_wrapper(model, z, condition, pid, add_info, y, time):
    base_model = model.module if hasattr(model, "module") else model
    x = base_model.body(z, condition, pid, add_info, time)
    x = base_model.generator(x, y)
    return x


def generate(
    model,
    y,
    shape,
    cond=None,
    pid=None,
    add_info=None,
    nsteps=128,
    multiplicity_idx=-1,
    device="cuda",
) -> torch.Tensor:
    x = torch.randn(*shape).to(device)  # x_T ~ N(0, 1)
    nsample = x.shape[0]
    # Let's create the mask for the zero-padded particles
    nparts = (100 * cond[:, multiplicity_idx]).int().view((-1, 1)).to(device)
    max_part = x.shape[1]
    mask = torch.tile(
        torch.arange(max_part).to(device), (nparts.shape[0], 1)
    ) < torch.tile(nparts, (1, max_part))
    mask = mask.float().unsqueeze(-1)

    # Integrate in (E, px, py, pz); noise pushed forward as in perturb
    x_0 = collider_to_fourmomenta(get_ad_eps(x, mask), mask)

    def ode_wrapper(t, x_t):
        time = t * torch.ones((nsample,)).to(device)
        x_t = x_t * mask
        v = network_wrapper(model, x_t, cond, pid, add_info, y, time)
        return v

    x_t = odeint(
        func=ode_wrapper,
        y0=x_0,
        t=torch.tensor(np.linspace(1, 0, nsteps)).to(device, dtype=x_0.dtype),
        method="midpoint",
    )
    # Downstream writers always consume collider features
    return fourmomenta_to_collider(x_t[-1], mask)
