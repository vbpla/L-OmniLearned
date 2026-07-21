import pytest
import torch

from lomnilearned.coords import collider_to_fourmomenta
from lomnilearned.diffusion import generate, perturb
from lomnilearned.network import PET2


def make_batch(batch=3, npart=12, seed=0):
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
    x[:, -4:, :] = 0.0
    return x


def make_tiny_model(mode="generator"):
    torch.manual_seed(0)
    return PET2(
        input_dim=4,
        conditional=True,
        cond_dim=3,
        mode=mode,
        num_classes=2,
        base_dim=16,
        num_transformers=1,
        num_transformers_head=1,
        num_tokens=2,
        num_heads=2,
    )


def test_perturb_t0_is_transformed_data():
    x = make_batch()
    z, v, v_weight = perturb(x, torch.zeros(x.shape[0]))
    # t=0: alpha=1, sigma=0 -> z is the data itself, in (E, px, py, pz)
    torch.testing.assert_close(z, collider_to_fourmomenta(x))
    assert torch.all(v_weight == 1.0)
    # v = eps - x in the fourmomenta basis; the noise endpoint eps = x + v is a
    # pushed-forward collider sample, so its energies must be positive
    valid = x[..., 2] != 0
    eps = collider_to_fourmomenta(x) + v
    assert torch.all(eps[..., 0][valid] > 0)
    assert torch.all(eps[~valid] == 0)


def test_perturb_padded_slots_stay_zero():
    x = make_batch()
    z, v, _ = perturb(x, torch.rand(x.shape[0]))
    assert torch.all(z[:, -4:, :] == 0)
    assert torch.all(v[:, -4:, :] == 0)
    assert torch.isfinite(z).all() and torch.isfinite(v).all()


def test_pet2_forward_runs():
    model = make_tiny_model()
    x = make_batch()
    y = torch.randint(0, 2, (x.shape[0],))
    cond = torch.rand(x.shape[0], 3)
    outputs = model(x, y, cond=cond)
    assert outputs["z_pred"].shape == x.shape
    assert torch.isfinite(outputs["z_pred"]).all()
    assert torch.isfinite(outputs["v"]).all()


def test_generate_returns_collider_features():
    model = make_tiny_model()
    batch, npart = 2, 8
    y = torch.randint(0, 2, (batch,))
    cond = torch.rand(batch, 3)
    cond[:, -1] = 0.06  # 6 valid particles out of 8
    with torch.no_grad():
        pred = generate(
            model, y, (batch, npart, 4), cond=cond, nsteps=4, device="cpu"
        )
    assert pred.shape == (batch, npart, 4)
    assert torch.isfinite(pred).all()
    # slots beyond the multiplicity stay zero-padded, in collider convention
    assert torch.all(pred[:, 6:, :] == 0)


def test_generator_rejects_non_kinematic_input_width():
    torch.manual_seed(0)
    model = PET2(
        input_dim=7,
        mode="generator",
        base_dim=16,
        num_transformers=1,
        num_transformers_head=1,
        num_tokens=2,
        num_heads=2,
    )
    x = torch.rand(2, 5, 7)
    with pytest.raises(ValueError, match="4 kinematic features"):
        model(x, torch.zeros(2, dtype=torch.long))
