import pytest
import torch

from lomnilearned.coords import (
    collider_to_fourmomenta,
    fourmomenta_to_collider,
    velocity_fourmomenta_to_collider,
)


def make_kinematics(batch=3, npart=17, seed=0):
    """Random valid (eta, phi, log pT, log E) with the last 5 slots zero-padded."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.stack(
        [
            0.8 * torch.randn(batch, npart, generator=gen),  # eta
            torch.pi * (2 * torch.rand(batch, npart, generator=gen) - 1),  # phi
            1.1 + 1.3 * torch.randn(batch, npart, generator=gen),  # log pT
            1.4 + 1.3 * torch.randn(batch, npart, generator=gen),  # log E
        ],
        dim=-1,
    )
    x[:, -5:, :] = 0.0
    return x, x[..., 2:3] != 0


def test_known_values():
    # eta=0, phi=0, log pT=0, log E=1 -> (E=e, px=1, py=0, pz=0)
    x = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]])
    ones = torch.ones(1, 1, dtype=torch.bool)
    p4 = collider_to_fourmomenta(x, ones)
    expected = torch.tensor([[[torch.e, 1.0, 0.0, 0.0]]])
    torch.testing.assert_close(p4, expected)

    # phi=pi/2 puts all pT into py; eta=1 gives pz = pT sinh(1)
    x = torch.tensor([[[1.0, torch.pi / 2, 1.0, 2.0]]])
    p4 = collider_to_fourmomenta(x, ones)
    pt = torch.exp(torch.tensor(1.0))
    torch.testing.assert_close(p4[0, 0, 0], torch.exp(torch.tensor(2.0)))
    torch.testing.assert_close(p4[0, 0, 1], torch.zeros(()), atol=1e-6, rtol=0)
    torch.testing.assert_close(p4[0, 0, 2], pt)
    torch.testing.assert_close(p4[0, 0, 3], pt * torch.sinh(torch.tensor(1.0)))


def test_kinematic_invariants():
    x, mask = make_kinematics()
    valid = mask[..., 0]
    p4 = collider_to_fourmomenta(x, mask)
    energy, px, py, pz = p4.unbind(-1)

    pt = torch.exp(x[..., 2])
    torch.testing.assert_close(torch.hypot(px, py)[valid], pt[valid])
    torch.testing.assert_close(torch.atan2(py, px)[valid], x[..., 1][valid])
    torch.testing.assert_close(torch.asinh(pz / pt)[valid], x[..., 0][valid])
    torch.testing.assert_close(energy[valid], torch.exp(x[..., 3][valid]))
    # |p| = pT cosh(eta)
    p_mag = torch.linalg.vector_norm(p4[..., 1:], dim=-1)
    torch.testing.assert_close(p_mag[valid], (pt * torch.cosh(x[..., 0]))[valid])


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
    # (..., 1)-shaped mask accepted too
    torch.testing.assert_close(collider_to_fourmomenta(x, mask.unsqueeze(-1)), p4)


def test_shapes_and_dtype():
    x, mask = make_kinematics()
    p4 = collider_to_fourmomenta(x, mask)
    assert p4.shape == x.shape and p4.dtype == x.dtype
    # works without a batch dim
    torch.testing.assert_close(collider_to_fourmomenta(x[0], mask[0]), p4[0])


def test_rejects_wrong_feature_count():
    mask = torch.ones(2, 5, 1, dtype=torch.bool)
    with pytest.raises(ValueError, match="4 kinematic features"):
        collider_to_fourmomenta(torch.zeros(2, 5, 6), mask)
    with pytest.raises(ValueError, match="4 momentum components"):
        fourmomenta_to_collider(torch.zeros(2, 5, 6), mask)


def test_round_trip_collider():
    x, mask = make_kinematics()
    x_back = fourmomenta_to_collider(collider_to_fourmomenta(x, mask), mask)
    torch.testing.assert_close(x_back, x, atol=1e-5, rtol=1e-5)


def test_round_trip_fourmomenta():
    x, mask = make_kinematics()
    p4 = collider_to_fourmomenta(x, mask)
    torch.testing.assert_close(
        collider_to_fourmomenta(fourmomenta_to_collider(p4, mask), mask),
        p4,
        atol=1e-5,
        rtol=1e-5,
    )


def test_inverse_known_values():
    # (E=e, px=1, py=0, pz=0) -> eta=0, phi=0, log pT=0, log E=1
    p4 = torch.tensor([[[torch.e, 1.0, 0.0, 0.0]]])
    x = fourmomenta_to_collider(p4, torch.ones(1, 1, dtype=torch.bool))
    torch.testing.assert_close(x, torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]))


def test_inverse_padded_and_unphysical_are_finite():
    x, mask = make_kinematics()
    p4 = collider_to_fourmomenta(x, mask)
    # unphysical outputs a generator network could produce
    p4[:, 0, 0] = -1.0  # negative energy on a valid slot
    all_valid = torch.ones(p4.shape[:-1], dtype=torch.bool)
    out = fourmomenta_to_collider(p4, all_valid)
    assert torch.isfinite(out).all()
    out = fourmomenta_to_collider(p4, mask)
    assert torch.isfinite(out).all()
    assert torch.all(out[:, -5:, :] == 0)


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
        fourmomenta_to_collider(p4 + h * v, mask)
        - fourmomenta_to_collider(p4 - h * v, mask)
    ) / (2 * h)

    # avoid the phi branch cut, where the finite difference wraps by 2 pi
    safe = valid & (x[..., 1].abs() < 3.0)
    torch.testing.assert_close(analytic[safe], numeric[safe], atol=1e-5, rtol=1e-5)
    assert torch.all(analytic[~valid] == 0)


def test_inverse_mask_controls_validity():
    x, full_mask = make_kinematics()
    p4 = collider_to_fourmomenta(x, full_mask)
    mask = torch.zeros(p4.shape[:-1], dtype=torch.bool)
    mask[:, 0] = True
    out = fourmomenta_to_collider(p4, mask)
    assert torch.all(out[:, 1:, :] == 0)
    torch.testing.assert_close(fourmomenta_to_collider(p4, mask.unsqueeze(-1)), out)
