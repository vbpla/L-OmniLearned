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


def ensure_angle(phi):
    # wrap an angle (or angle difference) to [-pi, pi)
    return torch.remainder(phi + torch.pi, 2 * torch.pi) - torch.pi


def get_pt(fourmomenta):
    return torch.sqrt(fourmomenta[..., 1] ** 2 + fourmomenta[..., 2] ** 2)


def get_phi(fourmomenta):
    return torch.arctan2(fourmomenta[..., 2], fourmomenta[..., 1])


def get_eta(fourmomenta):
    p_abs = torch.sqrt(torch.sum(fourmomenta[..., 1:] ** 2, dim=-1))
    eta = stable_arctanh(fourmomenta[..., 3] / p_abs.clamp(min=EPS2), eps=EPS2)
    return eta


def _validity_mask(x, mask):
    if mask.dim() == x.dim() - 1:
        mask = mask.unsqueeze(-1)
    return mask


# PID code -> particle mass (GeV) for generation, where the true mass is not known.
# Codes as in the OmniLearned JetClass files: 0/8 charged hadrons (pion mass; K and p
# are not distinguishable from the code), 1/5 muons, 2/4 electrons, 6 photons,
# 7 neutral hadrons, 3 padding. Electrons and neutral hadrons are massless in the data.
PION_MASS, MUON_MASS = 0.13957039, 0.1056583755
PID_MASS = (PION_MASS, MUON_MASS, 0.0, 0.0, 0.0, MUON_MASS, 0.0, 0.0, PION_MASS)


def mass_from_pid(pid):
    """Per-particle mass (GeV) from integer PID codes, shape of pid."""
    table = torch.tensor(PID_MASS, dtype=torch.float32, device=pid.device)
    return table[pid.long().clamp(0, len(PID_MASS) - 1)]


def mass_from_fourmomenta(fourmomenta):
    """Per-particle invariant mass sqrt(max(E^2 - |p|^2, 0)), computed in float64."""
    p = fourmomenta.double()
    m2 = p[..., 0] ** 2 - (p[..., 1:] ** 2).sum(-1)
    return m2.clamp(min=0).sqrt().to(fourmomenta.dtype)


def collider_to_fourmomenta(x, mask, mass=None):
    """Lab-frame (E, px, py, pz) from jet-centered batch features (deta, dphi, log pT, log E_lab).

    mass (batch, n_part) is each particle's mass (None: massless). |p| = sqrt(E^2 - m^2)
    gives |eta_lab| = arccosh(|p|/pT); the signed jet pseudorapidity is recovered per jet
    from sum_i (eta_jet + deta_i)^2 = sum_i |eta_lab_i|^2, keeping the root with the
    smaller residual. The output is on shell, E = sqrt(m^2 + pT^2 + pz^2), so it is the
    true four-momentum at a data point and a physical particle at a noisy one. phi_jet is
    unstored, so a uniform random azimuth is drawn per jet (phi is an exact symmetry).
    x is (batch, n_part, 4); the mask zeros padding in every per-jet sum and in the output.
    """
    if x.shape[-1] != 4:
        raise ValueError(
            f"Expected 4 kinematic features (deta, dphi, log pT, log E), got {x.shape[-1]}"
        )
    mask = _validity_mask(x, mask)

    deta, dphi, log_pt, log_energy = unpack_last(x)
    pt = torch.exp(log_pt.clamp(max=CUTOFF))
    energy = torch.exp(log_energy.clamp(max=CUTOFF))
    mass = torch.zeros_like(pt) if mass is None else mass.to(pt.dtype)

    m = mask.squeeze(-1).to(pt.dtype)
    p_abs = torch.sqrt(torch.clamp(energy * energy - mass * mass, min=0.0))
    a = torch.acosh(torch.clamp(p_abs / pt, min=1.0)) * m
    N = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    S = (m * deta).sum(dim=1, keepdim=True)
    Q = (m * deta**2).sum(dim=1, keepdim=True)
    A = (m * a**2).sum(dim=1, keepdim=True)
    disc = torch.clamp(S**2 - N * (Q - A), min=0.0).sqrt()
    root1 = (-S + disc) / N
    root2 = (-S - disc) / N
    res1 = (m * ((root1 + deta).abs() - a) ** 2).sum(dim=1, keepdim=True)
    res2 = (m * ((root2 + deta).abs() - a) ** 2).sum(dim=1, keepdim=True)
    eta_jet = torch.where(res1 <= res2, root1, root2)
    eta_lab = eta_jet + deta
    phi = dphi + 2 * torch.pi * torch.rand_like(eta_jet)  # unstored phi_jet ~ U[0, 2pi)
    px = pt * torch.cos(phi)
    py = pt * torch.sin(phi)
    pz = pt * torch.sinh(eta_lab.clamp(min=-CUTOFF, max=CUTOFF))
    E = torch.sqrt(mass * mass + pt * pt + pz * pz)

    fourmomenta = torch.stack((E, px, py, pz), dim=-1) * mask
    assert torch.isfinite(fourmomenta).all()
    return fourmomenta


def fourmomenta_to_collider(fourmomenta, mask):
    """Jet-centered (deta, dphi, log pT, log E) from lab-frame (E, px, py, pz);
    inverse of collider_to_fourmomenta.

    The jet axis is the masked four-momentum sum, so deta/dphi are relative to it
    (dphi wrapped to [-pi, pi)) and the random azimuth drawn in the forward map
    cancels. Unphysical entries (E <= 0, pT = 0) give large-negative logs, not
    nan/inf. fourmomenta is (batch, n_part, 4).
    """
    if fourmomenta.shape[-1] != 4:
        raise ValueError(
            f"Expected 4 momentum components (E, px, py, pz), got {fourmomenta.shape[-1]}"
        )
    mask = _validity_mask(fourmomenta, mask)

    jet = (fourmomenta * mask).sum(dim=1, keepdim=True)
    eta_jet = get_eta(jet)
    phi_jet = get_phi(jet)

    deta = get_eta(fourmomenta) - eta_jet
    dphi = ensure_angle(get_phi(fourmomenta) - phi_jet)
    log_pt = torch.log(get_pt(fourmomenta).clamp(min=EPS2))
    log_energy = torch.log(fourmomenta[..., 0].clamp(min=EPS2))

    x = torch.stack((deta, dphi, log_pt, log_energy), dim=-1) * mask
    assert torch.isfinite(x).all()
    return x


# log-transformed components (log pT, log E) whose velocities come from scalar
# network outputs instead of the jacobian (GATrCFM's scalar_dims trick)
SCALAR_DIMS = [2, 3]


def velocity_fourmomenta_to_collider(v, fourmomenta, mask):
    # jacobian of fourmomenta_to_collider applied to a fourmomenta velocity:
    # v_x = (dx/dp) v_p for x = (eta, phi, log pT, log E)
    mask = _validity_mask(fourmomenta, mask)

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
