import pytest
import torch

from lgatr import extract_vector

from lomnilearned.coords import (
    SCALAR_DIMS,
    collider_to_fourmomenta,
    fourmomenta_to_collider,
)
from lomnilearned.diffusion import network_wrapper
from lomnilearned.layers import LocalEmbeddingBlock
from lomnilearned.network import LOmniLearned, LGATrBody


def make_physical_batch(batch=3, npart=8, seed=0):
    # massless constituents clustered around a jet axis; jet-frame features come
    # from the canonical inverse, so they are self-consistent and lightlike
    # momenta keep E >= 0 under boosts
    gen = torch.Generator().manual_seed(seed)
    pt = 1.5 + 10 * torch.rand(batch, npart, generator=gen, dtype=torch.float64)
    eta = 0.8 * torch.randn(batch, 1, generator=gen, dtype=torch.float64) + 0.3 * torch.randn(
        batch, npart, generator=gen, dtype=torch.float64
    )
    phi = torch.pi * (
        2 * torch.rand(batch, 1, generator=gen, dtype=torch.float64) - 1
    ) + 0.3 * torch.randn(batch, npart, generator=gen, dtype=torch.float64)
    px, py, pz = pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)
    p4 = torch.stack([torch.sqrt(pt**2 + pz**2), px, py, pz], dim=-1)
    p4[:, -2:, :] = 0.0
    return fourmomenta_to_collider(p4, p4[..., 0:1] != 0)


def lorentz_boost(rapidity=0.3, direction=(0.3, -0.5, 0.8)):
    n = torch.tensor(direction, dtype=torch.float64)
    n = n / n.norm()
    ch = torch.cosh(torch.tensor(rapidity, dtype=torch.float64))
    sh = torch.sinh(torch.tensor(rapidity, dtype=torch.float64))
    boost = torch.eye(4, dtype=torch.float64)
    boost[0, 0] = ch
    boost[0, 1:] = -sh * n
    boost[1:, 0] = -sh * n
    boost[1:, 1:] = torch.eye(3, dtype=torch.float64) + (ch - 1) * torch.outer(n, n)
    return boost


def to_p4(x):
    return collider_to_fourmomenta(x, x[..., 2:3] != 0)


def boost_collider(x, boost):
    p4 = to_p4(x)
    return fourmomenta_to_collider(p4 @ boost.T, p4[..., 0:1] != 0)


def make_body(spurion_scale, network="lgatr", **kwargs):
    # the kinematic aux scalars (log pT, log E, deta, ...) are not boost invariant:
    # the Lorentz tests check the network with them off
    kwargs.setdefault("aux_scalars", False)
    torch.manual_seed(0)
    return (
        LGATrBody(
            input_dim=4,
            network=network,
            hidden_s_channels=16,
            num_transformers=1,
            num_heads=2,
            num_tokens=2,
            mlp_drop=0.0,
            spurion_scale=spurion_scale,
            **kwargs,
        )
        .double()
        .eval()
    )


def make_classifier(spurion_scale, network="lgatr", **kwargs):
    # the kinematic aux scalars (log pT, log E, deta, ...) are not boost invariant:
    # the Lorentz tests check the network with them off
    kwargs.setdefault("aux_scalars", False)
    torch.manual_seed(0)
    return (
        LOmniLearned(
            input_dim=4,
            network=network,
            mode="classifier",
            num_classes=3,
            hidden_s_channels=16,
            num_transformers=1,
            num_transformers_head=1,
            num_tokens=2,
            num_heads=2,
            spurion_scale=spurion_scale,
            **kwargs,
        )
        .double()
        .eval()
    )


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_body_scalars_invariant_under_boosts(network):
    body = make_body(spurion_scale=0.0, network=network)
    p4 = to_p4(make_physical_batch())
    boost = lorentz_boost()
    mask = p4[..., 0:1] != 0
    _, s, _, _ = body(p4, mask)
    _, s_boosted, _, _ = body(p4 @ boost.T, mask)
    torch.testing.assert_close(s_boosted, s, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_body_vector_outputs_covariant_under_boosts(network):
    body = make_body(spurion_scale=0.0, network=network)
    p4 = to_p4(make_physical_batch())
    boost = lorentz_boost()
    mask = p4[..., 0:1] != 0
    mv, _, _, _ = body(p4, mask)
    mv_boosted, _, _, _ = body(p4 @ boost.T, mask)
    v = mv if network == "lgatr_slim" else extract_vector(mv)
    v_boosted = mv_boosted if network == "lgatr_slim" else extract_vector(mv_boosted)
    torch.testing.assert_close(v_boosted, v @ boost.T, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_classifier_logits_invariant_under_boosts(network):
    model = make_classifier(spurion_scale=0.0, network=network)
    x = make_physical_batch()
    p4 = to_p4(x)
    y = torch.randint(0, 3, (x.shape[0],))
    boost = lorentz_boost()
    torch.testing.assert_close(
        model(x, y, fourmomenta=p4 @ boost.T)["y_pred"],
        model(x, y, fourmomenta=p4)["y_pred"],
        atol=1e-8,
        rtol=1e-8,
    )


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_spurions_break_boost_invariance(network):
    # sanity check that the invariance tests are not vacuous: with the
    # symmetry-breaking spurions at full scale, boosts must move the logits
    model = make_classifier(spurion_scale=1.0, network=network)
    x = make_physical_batch()
    p4 = to_p4(x)
    y = torch.randint(0, 3, (x.shape[0],))
    boost = lorentz_boost(rapidity=1.0)
    diff = (
        model(x, y, fourmomenta=p4 @ boost.T)["y_pred"]
        - model(x, y, fourmomenta=p4)["y_pred"]
    )
    # an untrained net couples only weakly to the spurion channels, so the
    # break signal is small — but still orders of magnitude above the ~1e-9
    # numerical noise the invariance tests run at
    assert diff.abs().max() > 1e-6


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_generator_scalar_velocities_invariant_under_boosts(network):
    torch.manual_seed(0)
    model = (
        LOmniLearned(
            input_dim=4,
            network=network,
            mode="generator",
            conditional=True,
            cond_dim=3,
            num_classes=2,
            hidden_s_channels=16,
            num_transformers=1,
            num_transformers_head=1,
            num_tokens=2,
            num_heads=2,
            spurion_scale=0.0,
            aux_scalars=False,
        )
        .double()
        .eval()
    )
    z = make_physical_batch()  # a fixed diffusion state in collider space
    y = torch.randint(0, 2, (z.shape[0],))
    cond = torch.rand(z.shape[0], 3, dtype=torch.float64)
    time = torch.full((z.shape[0],), 0.5, dtype=torch.float64)
    boost = lorentz_boost()

    v = network_wrapper(model, z, z[..., 2:3] != 0, cond, None, None, y, time)
    z_boosted = boost_collider(z, boost)
    v_boosted = network_wrapper(
        model, z_boosted, z_boosted[..., 2:3] != 0, cond, None, None, y, time
    )

    # the log pT / log E velocity components come from the invariant scalar
    # output channels, so they must not move under a boost of the input state
    torch.testing.assert_close(
        v_boosted[..., SCALAR_DIMS], v[..., SCALAR_DIMS], atol=1e-8, rtol=1e-8
    )


def beam_rotation(angle=0.7):
    r = torch.eye(4, dtype=torch.float64)
    c, s = torch.cos(torch.tensor(angle)), torch.sin(torch.tensor(angle))
    r[1, 1], r[1, 2], r[2, 1], r[2, 2] = c, -s, s, c
    return r


def make_local_block(local_int):
    torch.manual_seed(0)
    return LocalEmbeddingBlock(
        hidden_v_channels=2, hidden_s_channels=8, out_v_channels=2,
        out_s_channels=6, num_heads=2, num_blocks=1, K=3, local_int=local_int,
    ).double().eval()


@pytest.mark.parametrize("local_int", [False, True])
def test_local_block_equivariant_under_beam_rotations(local_int):
    # PET's lab-frame features keep rotations about the beam: invariant scalars,
    # vectors rotated along
    block = make_local_block(local_int)
    p4 = to_p4(make_physical_batch())
    mask = p4[..., 0:1] != 0
    v, s = block(p4, mask)
    v_r, s_r = block(p4 @ beam_rotation().T, mask)
    # ~1e-9 rounding from the clamped arctanh in fourmomenta_to_collider
    torch.testing.assert_close(s_r, s, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(v_r, v @ beam_rotation().T, atol=1e-6, rtol=1e-6)
    assert torch.all(s[:, -2:] == 0) and torch.all(v[:, -2:] == 0)


@pytest.mark.parametrize("local_int", [False, True])
def test_local_block_breaks_general_boosts(local_int):
    # the lab-frame scalars (log E, deta, ...) change under a general boost, so the
    # block is not Lorentz-equivariant; this documents the intended breaking
    block = make_local_block(local_int)
    p4 = to_p4(make_physical_batch())
    mask = p4[..., 0:1] != 0
    s = block(p4, mask)[1]
    assert not torch.allclose(block(p4 @ lorentz_boost().T, mask)[1], s, atol=1e-4)


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_body_with_local_block_invariant_under_beam_rotations(network):
    # the whole body keeps the rotations about the beam that the block and the
    # spurions both respect
    body = make_body(spurion_scale=1.0, network=network, use_local=True, K=3)
    p4 = to_p4(make_physical_batch())
    mask = p4[..., 0:1] != 0
    s = body(p4, mask)[1]
    torch.testing.assert_close(body(p4 @ beam_rotation().T, mask)[1], s, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_body_with_aux_scalars_invariant_under_beam_rotations(network):
    # the aux scalars are functions of pT, E, eta and phi differences: the body
    # keeps the rotations about the beam with them on
    body = make_body(spurion_scale=1.0, network=network, aux_scalars=True)
    p4 = to_p4(make_physical_batch())
    mask = p4[..., 0:1] != 0
    s = body(p4, mask)[1]
    torch.testing.assert_close(body(p4 @ beam_rotation().T, mask)[1], s, atol=1e-6, rtol=1e-6)
