import torch
import torch.nn as nn
import numpy as np
from torchdiffeq import odeint

from lomnilearned.coords import collider_to_fourmomenta, ensure_angle, mass_from_pid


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


# Base density per dataset: (deta, dphi, log pT) means and stds, and the scale of
# the half-normal log(E / pT). "lhco" and "jetnet" are upstream's get_ad_eps and
# get_jetnet_eps tables, with the scale set to reproduce their log E means (the
# RMS of log(E / pT) when fitting a new entry to data).
BASE_STATS = {
    "lhco": ((0.0, 0.0, 1.11398), (0.270949, 0.27426, 1.30273), 0.4009),
    "jetnet": ((0.0, 0.0, 2.92904309), (0.11580968, 0.11667726, 0.95442127), 0.2750),
}


def base_name(dataset):
    # CLI dataset names onto BASE_STATS keys: jetnet150, jetnet30_ae, ... -> jetnet
    return next((name for name in BASE_STATS if dataset.startswith(name)), dataset)


def get_physical_eps(x, mask, means, stds, energy_scale):
    # Gaussian (deta, dphi, log pT) and log E = log pT + |N| * energy_scale: the
    # noise and every straight path to the data keep E >= pT, so
    # collider_to_fourmomenta never clamps away the log E state
    if x.shape[-1] != 4:
        raise ValueError(
            f"Expected 4 kinematic features (deta, dphi, log pT, log E), got {x.shape[-1]}"
        )
    kin = torch.randn_like(x[..., :3]) * x.new_tensor(stds) + x.new_tensor(means)
    log_energy = kin[..., 2:3] + torch.randn_like(x[..., :1]).abs() * energy_scale
    return torch.cat([kin, log_energy], dim=-1) * mask


def get_standard_eps(x, mask):
    # upstream's N(0, 1) fallback, with the same E >= pT construction
    return get_physical_eps(x, mask, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 1.0)


def get_eps(x, mask, dataset):
    stats = BASE_STATS.get(base_name(dataset))
    if stats is None:
        return get_standard_eps(x, mask)
    return get_physical_eps(x, mask, *stats)


def perturb(x, time, mask, dataset):
    # Trajectories are straight in collider space (the reference CFM's
    # coordinates_straight); the dphi component follows the shortest angular
    # path and the interpolant stays wrapped in [-pi, pi)
    eps = get_eps(x, mask, dataset)
    _, sigma = get_alpha_sigma(time)
    v = eps - x
    v[..., 1] = ensure_angle(v[..., 1])
    z = x + sigma * v
    z[..., 1] = ensure_angle(z[..., 1])
    return z, v, torch.ones_like(x)


def network_wrapper(model, z, mask, condition, pid, add_info, y, time, mass=None):
    # z is in jet-frame collider space; the body consumes lab-frame 4-momenta
    # (particle masses `mass`, None for massless) and the generator head returns
    # the collider-space velocity (jacobian + scalar_dims)
    base_model = model.module if hasattr(model, "module") else model
    fourmomenta = collider_to_fourmomenta(z, mask, mass)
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
    dataset="top",
    device="cuda",
) -> torch.Tensor:
    x = torch.zeros(*shape, device=device)  # shape template for get_eps
    nsample = x.shape[0]
    # Let's create the mask for the zero-padded particles
    nparts = (100 * cond[:, multiplicity_idx]).int().view((-1, 1)).to(device)
    max_part = x.shape[1]
    mask = (
        torch.tile(torch.arange(max_part).to(device), (nparts.shape[0], 1))
        < torch.tile(nparts, (1, max_part))
    ).unsqueeze(-1)

    # Integrate in collider space, where the trajectories are straight
    x_0 = get_eps(x, mask, dataset)
    # the true masses are unknown when sampling: take them from the PID code
    # (pion mass for charged hadrons); massless without PID
    mass = None if pid is None else mass_from_pid(pid) * mask.squeeze(-1)

    def ode_wrapper(t, x_t):
        time = t * torch.ones((nsample,)).to(device)
        v = network_wrapper(model, x_t, mask, cond, pid, add_info, y, time, mass)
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
