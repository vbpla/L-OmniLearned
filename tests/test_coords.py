import pytest
import torch

from lomnilearned.coords import (
    collider_to_fourmomenta,
    fourmomenta_to_collider,
    get_eta,
    get_phi,
    get_pt,
    mass_from_fourmomenta,
    mass_from_pid,
    velocity_fourmomenta_to_collider,
)


def make_lab_momenta(batch=3, npart=17, seed=0, mass=0.0):
    """Lab-frame momenta of the given mass clustered around a jet axis, last 5 slots padded."""
    gen = torch.Generator().manual_seed(seed)
    pt = 1.5 + 50 * torch.rand(batch, npart, generator=gen)
    eta = 1.2 * torch.randn(batch, 1, generator=gen) + 0.3 * torch.randn(
        batch, npart, generator=gen
    )
    phi = torch.pi * (2 * torch.rand(batch, 1, generator=gen) - 1) + 0.3 * torch.randn(
        batch, npart, generator=gen
    )
    px, py, pz = pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)
    m = torch.as_tensor(mass, dtype=pt.dtype).expand_as(pt)
    p4 = torch.stack([torch.sqrt(m**2 + pt**2 + pz**2), px, py, pz], dim=-1)
    p4[:, -5:, :] = 0.0
    return p4, p4[..., 0:1] != 0


def make_kinematics(batch=3, npart=17, seed=0):
    """Self-consistent jet-frame (deta, dphi, log pT, log E) via the canonical inverse."""
    p4, mask = make_lab_momenta(batch, npart, seed)
    x = fourmomenta_to_collider(p4, mask)
    return x, x[..., 2:3] != 0


def test_known_values():
    # single-particle jet with deta = dphi = 0: |eta_lab| = arccosh(E/pT), the
    # positive root is kept, and the output is massless with pT preserved
    log_pt, eta = 1.0, 0.5
    pt = torch.exp(torch.tensor(log_pt))
    energy = pt * torch.cosh(torch.tensor(eta))
    x = torch.tensor([[[0.0, 0.0, log_pt, float(torch.log(energy))]]])
    p4 = collider_to_fourmomenta(x, torch.ones(1, 1, dtype=torch.bool))
    torch.testing.assert_close(p4[0, 0, 0], energy)
    torch.testing.assert_close(torch.hypot(p4[0, 0, 1], p4[0, 0, 2]), pt)
    torch.testing.assert_close(p4[0, 0, 3], pt * torch.sinh(torch.tensor(eta)))


def test_kinematic_invariants():
    x, mask = make_kinematics()
    valid = mask[..., 0]
    p4 = collider_to_fourmomenta(x, mask)
    energy, px, py, pz = p4.unbind(-1)

    pt = torch.exp(x[..., 2])
    torch.testing.assert_close(torch.hypot(px, py)[valid], pt[valid])
    # massless output: E = |p|
    p_mag = torch.linalg.vector_norm(p4[..., 1:], dim=-1)
    torch.testing.assert_close(energy[valid], p_mag[valid])
    # self-consistent inputs restore the stored lab energy
    torch.testing.assert_close(
        energy[valid], torch.exp(x[..., 3][valid]), atol=1e-3, rtol=1e-4
    )
    # in-jet pseudorapidity differences survive the reconstruction
    eta_lab = torch.asinh(pz / pt.clamp(min=1e-10))
    deta = x[..., 0]
    for b in range(x.shape[0]):
        v = valid[b]
        torch.testing.assert_close(
            eta_lab[b][v] - eta_lab[b][v][0],
            deta[b][v] - deta[b][v][0],
            atol=1e-4,
            rtol=1e-4,
        )


def test_azimuth_is_random_but_kinematics_are_not():
    x, mask = make_kinematics()
    p4_a = collider_to_fourmomenta(x, mask)
    p4_b = collider_to_fourmomenta(x, mask)
    # E, pz and pT are azimuth-independent
    torch.testing.assert_close(p4_a[..., 0], p4_b[..., 0])
    torch.testing.assert_close(p4_a[..., 3], p4_b[..., 3])
    torch.testing.assert_close(
        p4_a[..., 1:3].norm(dim=-1), p4_b[..., 1:3].norm(dim=-1)
    )
    # the per-jet azimuth is drawn fresh each call
    assert not torch.allclose(p4_a[..., 1], p4_b[..., 1])
    # and the canonical inverse cancels it
    torch.testing.assert_close(
        fourmomenta_to_collider(p4_a, mask),
        fourmomenta_to_collider(p4_b, mask),
        atol=1e-4,
        rtol=1e-4,
    )


def test_padded_slots_stay_zero():
    x, mask = make_kinematics()
    p4 = collider_to_fourmomenta(x, mask)
    assert torch.all(p4[:, -5:, :] == 0)
    assert torch.equal((p4[..., 0] != 0), (x[..., 2] != 0))


def test_mask_controls_validity():
    x, _ = make_kinematics()
    mask = torch.zeros(x.shape[:-1], dtype=torch.bool)
    mask[:, 0] = True
    p4 = collider_to_fourmomenta(x, mask)
    assert torch.all(p4[:, 1:, :] == 0)
    assert torch.all(p4[:, 0, 0] != 0)
    # (..., 1)-shaped mask accepted too, kinematics unchanged up to azimuth
    p4_col = collider_to_fourmomenta(x, mask.unsqueeze(-1))
    torch.testing.assert_close(p4_col[..., 0], p4[..., 0])
    torch.testing.assert_close(p4_col[..., 3], p4[..., 3])


def test_shapes_and_dtype():
    x, mask = make_kinematics()
    p4 = collider_to_fourmomenta(x, mask)
    assert p4.shape == x.shape and p4.dtype == x.dtype


def test_rejects_wrong_feature_count():
    mask = torch.ones(2, 5, 1, dtype=torch.bool)
    with pytest.raises(ValueError, match="4 kinematic features"):
        collider_to_fourmomenta(torch.zeros(2, 5, 6), mask)
    with pytest.raises(ValueError, match="4 momentum components"):
        fourmomenta_to_collider(torch.zeros(2, 5, 6), mask)


def test_round_trip_collider():
    x, mask = make_kinematics()
    x_back = fourmomenta_to_collider(collider_to_fourmomenta(x, mask), mask)
    torch.testing.assert_close(x_back, x, atol=1e-4, rtol=1e-4)


def test_round_trip_fourmomenta():
    # lab kinematics survive the round trip; only the azimuth is redrawn
    p4, mask = make_lab_momenta()
    p4_rec = collider_to_fourmomenta(fourmomenta_to_collider(p4, mask), mask)
    torch.testing.assert_close(p4_rec[..., 0], p4[..., 0], atol=1e-3, rtol=1e-4)
    torch.testing.assert_close(p4_rec[..., 3], p4[..., 3], atol=1e-3, rtol=1e-4)
    torch.testing.assert_close(
        p4_rec[..., 1:3].norm(dim=-1),
        p4[..., 1:3].norm(dim=-1),
        atol=1e-3,
        rtol=1e-4,
    )


def test_inverse_known_values():
    # a single particle defines its own jet axis: deta = dphi = 0
    pt, eta, phi = 2.0, 0.7, 1.2
    pt_t, eta_t, phi_t = torch.tensor(pt), torch.tensor(eta), torch.tensor(phi)
    p4 = torch.stack(
        [
            pt_t * torch.cosh(eta_t),
            pt_t * torch.cos(phi_t),
            pt_t * torch.sin(phi_t),
            pt_t * torch.sinh(eta_t),
        ]
    ).view(1, 1, 4)
    x = fourmomenta_to_collider(p4, torch.ones(1, 1, dtype=torch.bool))
    expected = torch.tensor(
        [[[0.0, 0.0, float(torch.log(pt_t)), float(torch.log(pt_t * torch.cosh(eta_t)))]]]
    )
    torch.testing.assert_close(x, expected, atol=1e-6, rtol=1e-6)


def test_inverse_padded_and_unphysical_are_finite():
    p4, mask = make_lab_momenta()
    # unphysical outputs a generator network could produce
    p4[:, 0, 0] = -1.0  # negative energy on a valid slot
    all_valid = torch.ones(p4.shape[:-1], dtype=torch.bool)
    out = fourmomenta_to_collider(p4, all_valid)
    assert torch.isfinite(out).all()
    out = fourmomenta_to_collider(p4, mask)
    assert torch.isfinite(out).all()
    assert torch.all(out[:, -5:, :] == 0)


def _lab_collider(p4, mask):
    # pointwise lab-frame map; the velocity jacobian treats the per-jet axis as
    # fixed, so v_deta = v_eta and v_dphi = v_phi
    if mask.dim() == p4.dim() - 1:
        mask = mask.unsqueeze(-1)
    eta = get_eta(p4)
    phi = get_phi(p4)
    log_pt = torch.log(get_pt(p4).clamp(min=1e-10))
    log_energy = torch.log(p4[..., 0].clamp(min=1e-10))
    return torch.stack((eta, phi, log_pt, log_energy), dim=-1) * mask


def test_velocity_jacobian_matches_finite_differences():
    x, mask = make_kinematics()
    p4 = collider_to_fourmomenta(x, mask).double()
    valid = mask[..., 0]
    v = torch.randn(
        p4.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(1)
    )
    v = v * valid.unsqueeze(-1)

    analytic = velocity_fourmomenta_to_collider(v, p4, mask)
    h = 1e-6
    numeric = (
        _lab_collider(p4 + h * v, mask) - _lab_collider(p4 - h * v, mask)
    ) / (2 * h)

    # avoid the phi branch cut, where the finite difference wraps by 2 pi
    safe = valid & (get_phi(p4).abs() < 3.0)
    torch.testing.assert_close(analytic[safe], numeric[safe], atol=1e-5, rtol=1e-5)
    assert torch.all(analytic[~valid] == 0)


def test_inverse_mask_controls_validity():
    p4, _ = make_lab_momenta()
    mask = torch.zeros(p4.shape[:-1], dtype=torch.bool)
    mask[:, 0] = True
    out = fourmomenta_to_collider(p4, mask)
    assert torch.all(out[:, 1:, :] == 0)
    torch.testing.assert_close(fourmomenta_to_collider(p4, mask.unsqueeze(-1)), out)


def test_round_trip_fourmomenta_with_masses():
    # with each particle's mass the map back to four-momenta is exact up to the
    # redrawn azimuth: pions, kaons, protons, muons and massless particles mixed
    torch.set_default_dtype(torch.float64)
    try:
        masses = torch.tensor([0.0, 0.1396, 0.4937, 0.9383, 0.1057]).repeat(4)[:17]
        p4, mask = make_lab_momenta(mass=masses.expand(3, 17))
        mass = mass_from_fourmomenta(p4)
        # E^2 - |p|^2 cancels: float64 leaves ~1e-6 GeV on massless particles
        torch.testing.assert_close(mass[mask[..., 0]], masses.expand(3, 17)[mask[..., 0]], atol=1e-5, rtol=0)
        p4_rec = collider_to_fourmomenta(fourmomenta_to_collider(p4, mask), mask, mass)
        for rec, ref in ((p4_rec[..., 0], p4[..., 0]), (p4_rec[..., 3], p4[..., 3]),
                         (p4_rec[..., 1:3].norm(dim=-1), p4[..., 1:3].norm(dim=-1))):
            torch.testing.assert_close(rec, ref, atol=1e-9, rtol=1e-9)
        # the massless map instead loses the mass
        p4_massless = collider_to_fourmomenta(fourmomenta_to_collider(p4, mask), mask)
        assert (p4_massless[..., 3] - p4[..., 3]).abs().max() > 1e-4
    finally:
        torch.set_default_dtype(torch.float32)


def test_noisy_points_are_on_shell():
    # any (deta, dphi, log pT, log E), even with E below the mass, maps to p^2 = m^2
    x, mask = make_kinematics()
    x = (x + 0.5 * torch.randn_like(x) * mask).double()
    mass = torch.full(x.shape[:2], 0.4937, dtype=torch.float64) * mask[..., 0]
    p4 = collider_to_fourmomenta(x, mask, mass)
    m2 = p4[..., 0] ** 2 - (p4[..., 1:] ** 2).sum(-1)
    torch.testing.assert_close(m2[mask[..., 0]].sqrt(), mass[mask[..., 0]], atol=1e-5, rtol=0)
    assert (p4[..., 0] > 0)[mask[..., 0]].all()


def test_mass_from_pid():
    # OmniLearned JetClass codes: 0/8 charged hadrons, 1/5 muons, 2/4 electrons,
    # 3 padding, 6 photons, 7 neutral hadrons
    pid = torch.tensor([[0, 8, 1, 5, 2, 4, 3, 6, 7]])
    expected = torch.tensor([[0.13957039, 0.13957039, 0.1056583755, 0.1056583755, 0, 0, 0, 0, 0]])
    torch.testing.assert_close(mass_from_pid(pid), expected)
