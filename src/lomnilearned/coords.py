import torch

# generic stability cutoff for log/division clamps
EPS2 = 1e-10

# exp(x) -> exp(x.clamp(max=CUTOFF)); sinh likewise
CUTOFF = 10


def unpack_last(x):
    # unpack along the last dimension
    n = len(x.shape)
    return torch.permute(x, (n - 1, *list(range(n - 1))))


def stable_arctanh(x, eps=EPS2):
    # implementation of arctanh that avoids log(0) issues
    return 0.5 * (torch.log((1 + x).clamp(min=eps)) - torch.log((1 - x).clamp(min=eps)))


def get_pt(fourmomenta):
    return torch.sqrt(fourmomenta[..., 1] ** 2 + fourmomenta[..., 2] ** 2)


def get_phi(fourmomenta):
    return torch.arctan2(fourmomenta[..., 2], fourmomenta[..., 1])


def get_eta(fourmomenta):
    p_abs = torch.sqrt(torch.sum(fourmomenta[..., 1:] ** 2, dim=-1))
    eta = stable_arctanh(fourmomenta[..., 3] / p_abs.clamp(min=EPS2), eps=EPS2)
    return eta


def _validity_mask(x, mask, column):
    # padded slots are all-zero rows; a particle is real iff `column` != 0
    if mask is None:
        mask = x[..., column : column + 1] != 0
    elif mask.dim() == x.dim() - 1:
        mask = mask.unsqueeze(-1)
    return mask


def collider_to_fourmomenta(x, mask=None):
    # (eta, phi, log pT, log E) -> (E, px, py, pz), lgatr's embed_vector order.
    # Padded slots are re-zeroed (exp(0) = 1); mask defaults to log pT != 0.
    if x.shape[-1] != 4:
        raise ValueError(
            f"Expected 4 kinematic features (eta, phi, log pT, log E), got {x.shape[-1]}"
        )
    mask = _validity_mask(x, mask, column=2)

    eta, phi, log_pt, log_energy = unpack_last(x)
    pt = torch.exp(log_pt.clamp(max=CUTOFF))
    energy = torch.exp(log_energy.clamp(max=CUTOFF))
    px = pt * torch.cos(phi)
    py = pt * torch.sin(phi)
    pz = pt * torch.sinh(eta.clamp(min=-CUTOFF, max=CUTOFF))

    fourmomenta = torch.stack((energy, px, py, pz), dim=-1) * mask
    assert torch.isfinite(fourmomenta).all()
    return fourmomenta


def fourmomenta_to_collider(fourmomenta, mask=None):
    # (E, px, py, pz) -> (eta, phi, log pT, log E), phi in (-pi, pi];
    # inverse of collider_to_fourmomenta; mask defaults to E != 0.
    # Unphysical entries (E <= 0, pT = 0) give large-negative logs, not nan/inf.
    if fourmomenta.shape[-1] != 4:
        raise ValueError(
            f"Expected 4 momentum components (E, px, py, pz), got {fourmomenta.shape[-1]}"
        )
    mask = _validity_mask(fourmomenta, mask, column=0)

    eta = get_eta(fourmomenta)
    phi = get_phi(fourmomenta)
    log_pt = torch.log(get_pt(fourmomenta).clamp(min=EPS2))
    log_energy = torch.log(fourmomenta[..., 0].clamp(min=EPS2))

    x = torch.stack((eta, phi, log_pt, log_energy), dim=-1) * mask
    assert torch.isfinite(x).all()
    return x


# log-transformed components (log pT, log E) whose velocities come from scalar
# network outputs instead of the jacobian (GATrCFM's scalar_dims trick)
SCALAR_DIMS = [2, 3]


def velocity_fourmomenta_to_collider(v, fourmomenta, mask=None):
    # jacobian of fourmomenta_to_collider applied to a fourmomenta velocity:
    # v_x = (dx/dp) v_p for x = (eta, phi, log pT, log E)
    mask = _validity_mask(fourmomenta, mask, column=0)

    energy, px, py, pz = unpack_last(fourmomenta)
    v_energy, v_px, v_py, v_pz = unpack_last(v)

    pt2 = (px**2 + py**2).clamp(min=EPS2)
    p_abs = torch.sqrt((pt2 + pz**2).clamp(min=EPS2))

    v_log_pt = (px * v_px + py * v_py) / pt2
    v_phi = (px * v_py - py * v_px) / pt2
    v_eta = (v_pz - pz * v_log_pt) / p_abs
    v_log_energy = v_energy / energy.clamp(min=EPS2)

    v_x = torch.stack((v_eta, v_phi, v_log_pt, v_log_energy), dim=-1) * mask
    assert torch.isfinite(v_x).all()
    return v_x
