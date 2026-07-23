import pytest
import torch

from lomnilearned.coords import collider_to_fourmomenta
from lomnilearned.network import LOmniLearned, LGATrBody


def make_batch(batch=3, npart=10, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.stack(
        [
            0.8 * torch.randn(batch, npart, generator=gen),  # deta
            torch.pi * (2 * torch.rand(batch, npart, generator=gen) - 1),  # dphi
            1.1 + 1.3 * torch.randn(batch, npart, generator=gen),  # log pT
            1.4 + 1.3 * torch.randn(batch, npart, generator=gen),  # log E
        ],
        dim=-1,
    )
    x[:, -3:, :] = 0.0
    return x


def to_p4(x):
    return collider_to_fourmomenta(x, x[..., 2:3] != 0)


def make_body(**kwargs):
    torch.manual_seed(0)
    return LGATrBody(
        input_dim=4,
        hidden_s_channels=16,
        num_transformers=1,
        num_heads=2,
        num_tokens=2,
        mlp_drop=0.0,
        **kwargs,
    ).eval()


def test_body_output_is_dense_and_ordered():
    body = make_body()
    p4 = to_p4(make_batch())
    mv, s, mask, roles = body(p4, p4[..., 0:1] != 0)
    n_items = roles["tokens"] + roles["spurions"] + roles["particles"]
    assert roles == {"tokens": 2, "spurions": body.num_add, "particles": 10}
    assert mv.shape == (3, n_items, 16, 16)  # hidden_mv_channels kept at the interface
    assert s.shape == (3, n_items, 16)
    assert torch.isfinite(mv).all() and torch.isfinite(s).all()
    # padded particles are re-zeroed in both streams, tokens/spurions are live
    assert torch.all(mv[:, -3:] == 0) and torch.all(s[:, -3:] == 0)
    assert torch.all(~mask[:, -3:])
    assert torch.all(s[:, : 2 + body.num_add].abs().sum(-1) > 0)


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_body_invariant_under_beam_axis_rotations(network):
    body = make_body(network=network)
    x = make_batch()
    valid = x[..., 2] != 0

    x_rot = x.clone()
    phi = x_rot[..., 1] + 1.234
    x_rot[..., 1] = torch.where(
        valid, (phi + torch.pi) % (2 * torch.pi) - torch.pi, x_rot[..., 1]
    )

    # a common dphi shift is a rotation about the beam axis, which the scalar
    # stream and both spurions respect; pin the seed so the random per-jet
    # azimuth in collider_to_fourmomenta matches between the two calls
    torch.manual_seed(1)
    s = body(to_p4(x), x[..., 2:3] != 0)[1]
    torch.manual_seed(1)
    s_rot = body(to_p4(x_rot), x[..., 2:3] != 0)[1]
    torch.testing.assert_close(s, s_rot, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_classifier_forward(network):
    torch.manual_seed(0)
    model = LOmniLearned(
        input_dim=4,
        network=network,
        mode="classifier",
        num_classes=5,
        hidden_s_channels=16,
        num_transformers=1,
        num_transformers_head=1,
        num_tokens=2,
        num_heads=2,
    ).eval()
    x = make_batch()
    y = torch.randint(0, 5, (x.shape[0],))
    outputs = model(x, y)
    assert outputs["y_pred"].shape == (3, 5)
    assert torch.isfinite(outputs["y_pred"]).all()


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_classifier_logits_unchanged_by_extra_padding(network):
    torch.manual_seed(0)
    model = LOmniLearned(
        input_dim=4,
        network=network,
        mode="classifier",
        num_classes=3,
        hidden_s_channels=16,
        num_transformers=1,
        num_transformers_head=1,
        num_tokens=2,
        num_heads=2,
    ).eval()
    x = make_batch()
    y = torch.randint(0, 3, (x.shape[0],))
    x_padded = torch.cat([x, torch.zeros(x.shape[0], 5, 4)], dim=1)

    # padded K/V items are excluded by the cross-attention mask, so appending
    # empty particle slots must not move the logits at all; pin the seed so the
    # random per-jet azimuth matches between the two calls
    torch.manual_seed(1)
    logits = model(x, y)["y_pred"]
    torch.manual_seed(1)
    logits_padded = model(x_padded, y)["y_pred"]
    torch.testing.assert_close(logits, logits_padded, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_pretrain_mode_runs_both_heads(network):
    torch.manual_seed(0)
    model = LOmniLearned(
        input_dim=4,
        network=network,
        mode="pretrain",
        conditional=True,
        cond_dim=3,
        num_classes=4,
        hidden_s_channels=16,
        num_transformers=1,
        num_transformers_head=1,
        num_tokens=2,
        num_heads=2,
    ).eval()
    x = make_batch()
    y = torch.randint(0, 4, (x.shape[0],))
    cond = torch.rand(x.shape[0], 3)
    outputs = model(x, y, cond=cond)
    assert outputs["y_pred"].shape == (3, 4)
    assert outputs["z_pred"].shape == x.shape
    assert torch.isfinite(outputs["y_pred"]).all()
    assert torch.isfinite(outputs["z_pred"]).all()


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_classifier_logits_invariant_under_rotations(network):
    torch.manual_seed(0)
    model = LOmniLearned(
        input_dim=4,
        network=network,
        mode="classifier",
        num_classes=2,
        hidden_s_channels=16,
        num_transformers=1,
        num_transformers_head=1,
        num_tokens=2,
        num_heads=2,
    ).eval()
    x = make_batch()
    y = torch.randint(0, 2, (x.shape[0],))
    valid = x[..., 2] != 0

    x_rot = x.clone()
    phi = x_rot[..., 1] + 0.777
    x_rot[..., 1] = torch.where(
        valid, (phi + torch.pi) % (2 * torch.pi) - torch.pi, x_rot[..., 1]
    )

    torch.manual_seed(1)
    logits = model(x, y)["y_pred"]
    torch.manual_seed(1)
    logits_rot = model(x_rot, y)["y_pred"]
    torch.testing.assert_close(logits, logits_rot, atol=1e-4, rtol=1e-4)

def test_spurion_geometry_threads_through_the_body():
    torch.manual_seed(0)
    body = LGATrBody(
        input_dim=4,
        hidden_s_channels=16,
        num_transformers=1,
        num_heads=2,
        num_tokens=2,
        mlp_drop=0.0,
        beam_spurion="lightlike",
    ).eval()
    p4 = to_p4(make_batch())
    _, _, _, roles = body(p4, p4[..., 0:1] != 0)
    # two lightlike beams + time reference
    assert body.num_add == 3
    assert roles["spurions"] == 3


def test_slim_body_output_and_defaults():
    body = make_body(network="lgatr_slim")
    assert body.beam_spurion == "lightlike"
    p4 = to_p4(make_batch())
    mv, s, mask, roles = body(p4, p4[..., 0:1] != 0)
    assert roles["spurions"] == 3
    n_items = roles["tokens"] + roles["spurions"] + roles["particles"]
    assert mv.shape == (3, n_items, 16, 4)
    assert s.shape == (3, n_items, 16)
    assert torch.all(mv[:, -3:] == 0) and torch.all(s[:, -3:] == 0)


def test_rejects_unknown_network():
    with pytest.raises(ValueError, match="not supported"):
        LOmniLearned(input_dim=4, network="pet")


@pytest.mark.parametrize("beamless", [None, "none"])
def test_beamless_spurion_not_overridden_by_auto(beamless):
    body = make_body(beam_spurion=beamless)
    assert body.beam_spurion is None
    assert body.num_add == 1  # time reference only
