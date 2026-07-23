import torch
import torch.nn as nn
import numpy as np
from torchdiffeq import odeint

from lomnilearned.coords import collider_to_fourmomenta, ensure_angle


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


def get_alpha_sigma(time):
    alpha = (1.0 - time)[:, None, None]
    sigma = time[:, None, None]
    return alpha, sigma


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


def perturb(x, time, mask):
    # Trajectories are straight in collider space (the reference CFM's
    # coordinates_straight); the dphi component follows the shortest angular
    # path and the interpolant stays wrapped in [-pi, pi)
    eps = get_ad_eps(x, mask)
    _, sigma = get_alpha_sigma(time)
    v = eps - x
    v[..., 1] = ensure_angle(v[..., 1])
    z = x + sigma * v
    z[..., 1] = ensure_angle(z[..., 1])
    return z, v, torch.ones_like(x)


def network_wrapper(model, z, mask, condition, pid, add_info, y, time):
    # z is in jet-frame collider space; the body consumes lab-frame 4-momenta
    # and the generator head returns the collider-space velocity
    # (jacobian + scalar_dims)
    base_model = model.module if hasattr(model, "module") else model
    fourmomenta = collider_to_fourmomenta(z, mask)
    mv, s, item_mask, roles = base_model.body(
        fourmomenta, mask, condition, pid, add_info, time
    )
    return base_model.generator(mv, s, item_mask, roles, y, fourmomenta)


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
    mask = (
        torch.tile(torch.arange(max_part).to(device), (nparts.shape[0], 1))
        < torch.tile(nparts, (1, max_part))
    ).unsqueeze(-1)

    # Integrate in collider space, where the trajectories are straight
    x_0 = get_ad_eps(x, mask)

    def ode_wrapper(t, x_t):
        time = t * torch.ones((nsample,)).to(device)
        v = network_wrapper(model, x_t, mask, cond, pid, add_info, y, time)
        return v

    x_t = odeint(
        func=ode_wrapper,
        y0=x_0,
        t=torch.tensor(np.linspace(1, 0, nsteps)).to(device, dtype=x_0.dtype),
        method="midpoint",
    )
    x_final = x_t[-1]
    x_final[..., 1] = ensure_angle(x_final[..., 1])
    return x_final
