import torch

# generic numerical stability cutoff
# log(x) -> log(x.clamp(min=EPS2)) to keep padded/unphysical entries finite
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
    # (eta, phi, log pT, log E) -> (E, px, py, pz), the component order of
    # lgatr's embed_vector; frame-agnostic, so jet-relative (eta, phi) is fine.
    # Padded slots must be re-zeroed (exp(0) = 1 would turn them into fake
    # particles); mask defaults to the log pT != 0 convention.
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
