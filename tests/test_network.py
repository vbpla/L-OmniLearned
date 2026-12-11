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


@pytest.fixture
def float64():
    # symmetry checks in float64, free of float32 rounding of GeV-scale inputs
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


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
    n_items = sum(roles.values())
    assert roles == {"tokens": 2, "conditions": 0, "spurions": body.num_add, "particles": 10}
    assert mv.shape == (3, n_items, 16, 16)  # hidden_mv_channels kept at the interface
    assert s.shape == (3, n_items, 16)
    assert torch.isfinite(mv).all() and torch.isfinite(s).all()
    # padded particles are re-zeroed in both streams, tokens/spurions are live
    assert torch.all(mv[:, -3:] == 0) and torch.all(s[:, -3:] == 0)
    assert torch.all(~mask[:, -3:])
    assert torch.all(s[:, : 2 + body.num_add].abs().sum(-1) > 0)


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_body_invariant_under_beam_axis_rotations(network, float64):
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
    torch.testing.assert_close(s, s_rot)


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
    outputs = model(x, y, fourmomenta=to_p4(x))
    assert outputs["y_pred"].shape == (3, 5)
    assert torch.isfinite(outputs["y_pred"]).all()


@pytest.mark.parametrize("mode", ["classifier", "pretrain", "generator"])
def test_forward_requires_true_fourmomenta(mode):
    model = LOmniLearned(
        input_dim=4, mode=mode, num_classes=2, hidden_s_channels=16,
        num_transformers=1, num_transformers_head=1, num_tokens=2, num_heads=2,
    ).eval()
    x = make_batch()
    with pytest.raises(TypeError, match="fourmomenta"):
        model(x, torch.randint(0, 2, (3,)))


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_classifier_reads_only_the_fourmomenta(network):
    # the classifier must not rebuild momenta from the collider features: changing
    # them (same padding) leaves the logits fixed, changing the four-momenta does not
    torch.manual_seed(0)
    model = LOmniLearned(
        input_dim=4, network=network, mode="classifier", num_classes=3,
        hidden_s_channels=16, num_transformers=1, num_transformers_head=1,
        num_tokens=2, num_heads=2,
    ).eval()
    x = make_batch()
    y = torch.randint(0, 3, (x.shape[0],))
    p4 = to_p4(x)
    x_other = make_batch(seed=5)
    logits = model(x, y, fourmomenta=p4)["y_pred"]
    torch.testing.assert_close(model(x_other, y, fourmomenta=p4)["y_pred"], logits)
    p4_other = to_p4(x_other)
    assert (model(x, y, fourmomenta=p4_other)["y_pred"] - logits).abs().max() > 1e-4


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
    p4 = to_p4(x)
    x_padded = torch.cat([x, torch.zeros(x.shape[0], 5, 4)], dim=1)
    p4_padded = torch.cat([p4, torch.zeros(x.shape[0], 5, 4)], dim=1)

    # padded K/V items are excluded by the cross-attention mask, so appending
    # empty particle slots must not move the logits at all
    logits = model(x, y, fourmomenta=p4)["y_pred"]
    logits_padded = model(x_padded, y, fourmomenta=p4_padded)["y_pred"]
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
    outputs = model(x, y, cond=cond, fourmomenta=to_p4(x))
    assert outputs["y_pred"].shape == (3, 4)
    assert outputs["z_pred"].shape == x.shape
    assert torch.isfinite(outputs["y_pred"]).all()
    assert torch.isfinite(outputs["z_pred"]).all()


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_rest_frame_boost_leaves_both_heads_unchanged(network, float64):
    # the boost is a Lorentz transformation of every input vector, so the
    # equivariant model gives the same logits and lab-frame velocities
    outputs = []
    for rest_frame in [False, True]:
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
            beam_spurion="lightlike",
            rest_frame=rest_frame,
        ).eval()
        x = make_batch()
        torch.manual_seed(1)
        y = torch.randint(0, 4, (x.shape[0],))
        cond = torch.rand(x.shape[0], 3)
        p4 = to_p4(x)
        outputs.append(model(x, y, cond=cond, fourmomenta=p4))
    for key in ["y_pred", "z_pred"]:
        torch.testing.assert_close(outputs[0][key], outputs[1][key])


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
    p4 = to_p4(x)

    # rotate every particle's (px, py) about the beam axis
    c, s = torch.cos(torch.tensor(0.777)), torch.sin(torch.tensor(0.777))
    p4_rot = p4.clone()
    p4_rot[..., 1] = c * p4[..., 1] - s * p4[..., 2]
    p4_rot[..., 2] = s * p4[..., 1] + c * p4[..., 2]

    logits = model(x, y, fourmomenta=p4)["y_pred"]
    logits_rot = model(x, y, fourmomenta=p4_rot)["y_pred"]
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


def make_slim_pretrain(**kwargs):
    torch.manual_seed(0)
    return LOmniLearned(
        input_dim=4, network="lgatr_slim", mode="pretrain", num_classes=2,
        hidden_s_channels=16, num_transformers=1, num_transformers_head=1,
        num_tokens=2, num_heads=2, **kwargs,
    )


def test_slim_block_options_reach_every_stack():
    def counts(model):
        return [sum(p.numel() for p in part.net.parameters())
                for part in (model.body, model.classifier, model.generator)]

    base = counts(make_slim_pretrain())
    # unset block_mlp_ratio keeps LGATrSlim's own default of 2
    assert counts(make_slim_pretrain(block_mlp_ratio=2)) == base
    for option in ({"attn_ratio": 2}, {"block_mlp_ratio": 4}):
        widened = counts(make_slim_pretrain(**option))
        assert all(w > b for w, b in zip(widened, base)), option


def test_slim_rejects_head_scale_and_trains_with_ratios():
    with pytest.raises(ValueError, match="head_scale"):
        make_slim_pretrain(head_scale=True)
    model = make_slim_pretrain(attn_ratio=2, block_mlp_ratio=4)
    x = make_batch()
    out = model(x, torch.randint(0, 2, (3,)), fourmomenta=to_p4(x))
    (out["y_pred"].sum() + (out["z_pred"] - out["v"]).pow(2).mean()).backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize("beamless", [None, "none"])
def test_beamless_spurion_not_overridden_by_auto(beamless):
    body = make_body(beam_spurion=beamless)
    assert body.beam_spurion is None
    assert body.num_add == 1  # time reference only


def make_local_block(local_int=False, K=4):
    from lomnilearned.layers import LocalEmbeddingBlock

    torch.manual_seed(0)
    return LocalEmbeddingBlock(
        hidden_v_channels=2, hidden_s_channels=8, out_v_channels=3,
        out_s_channels=6, num_heads=2, num_blocks=1, K=K, local_int=local_int,
    ).eval()


@pytest.mark.parametrize("local_int", [False, True])
def test_local_block_scalars_are_pets_features(local_int):
    # the scalars reaching the network match an independent re-implementation of
    # PET's LocalEmbeddingBlock inputs (shifted-coordinate kNN, self dropped)
    from lomnilearned.coords import fourmomenta_to_collider
    from lomnilearned.layers import get_dr, get_kt, get_mass

    block, K = make_local_block(local_int), 4
    captured = {}
    block.net.register_forward_hook(lambda m, args, kwargs, out: captured.update(kwargs), with_kwargs=True)
    p4 = to_p4(make_batch())
    mask = p4[..., 0:1] != 0
    block(p4, mask)

    x = fourmomenta_to_collider(p4, mask)
    points = 999.0 * (~mask).float() + x[..., :2]
    dist = ((points.unsqueeze(2) - points.unsqueeze(1)) ** 2).sum(-1)
    idx = torch.topk(-dist, k=K + 1, dim=-1).indices[:, :, 1:]
    x_j = torch.gather(x.unsqueeze(1).expand(-1, 10, -1, -1), 2, idx.unsqueeze(-1).expand(-1, -1, -1, 4))
    x_i = x.unsqueeze(2).expand_as(x_j)
    m_j = torch.gather(mask.squeeze(-1).unsqueeze(1).expand(-1, 10, -1), 2, idx).unsqueeze(-1)
    expected = x_i - x_j
    if local_int:
        expected = torch.cat(
            [expected, get_mass(x_i, x_j, m_j, is_log=True), get_dr(x_i, x_j, m_j, is_log=True),
             get_kt(x_i, x_j, m_j, is_log=True)], -1
        )
    expected = (expected * m_j).reshape(30, K, -1)
    valid = mask.squeeze(-1).reshape(30)  # padded centres differ only by tie-breaking
    torch.testing.assert_close(captured["scalars"][valid], expected[valid], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("local_int", [False, True])
def test_local_block_shapes_and_padding(local_int):
    block = make_local_block(local_int)
    p4 = to_p4(make_batch())
    mask = p4[..., 0:1] != 0
    v, s = block(p4, mask)
    assert v.shape == (3, 10, 3, 4) and s.shape == (3, 10, 6)
    assert torch.isfinite(v).all() and torch.isfinite(s).all()
    assert torch.all(v[:, -3:] == 0) and torch.all(s[:, -3:] == 0)


def test_local_block_ignores_padding_and_short_jets():
    block = make_local_block(K=4)
    p4 = to_p4(make_batch())  # 7 real particles, 3 padded slots
    mask = p4[..., 0:1] != 0
    mv, s = block(p4, mask)
    # extra padded slots never enter a neighbourhood: real outputs are unchanged
    p4_pad = torch.cat([p4, torch.zeros(3, 5, 4)], dim=1)
    mv_pad, s_pad = block(p4_pad, p4_pad[..., 0:1] != 0)
    torch.testing.assert_close(s_pad[:, :7], s[:, :7], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mv_pad[:, :7], mv[:, :7], atol=1e-5, rtol=1e-5)
    # jets shorter than K + 1 slots
    short = to_p4(make_batch(npart=3))
    mv, s = block(short, short[..., 0:1] != 0)
    assert s.shape == (3, 3, 6) and torch.isfinite(s).all()


def test_body_with_local_block_feeds_extra_mv_channels():
    body = make_body(use_local=True, num_transf_local=1, K=4)
    p4 = to_p4(make_batch())
    mv, s, _, _ = body(p4, p4[..., 0:1] != 0)
    assert torch.isfinite(mv).all() and torch.isfinite(s).all()
    # particle multivector + the block's max(hidden_mv // 4, 1) = 4 channels
    assert body.net.linear_in._in_mv_channels == 1 + 4


@pytest.mark.parametrize("mode", ["classifier", "generator"])
def test_local_block_trains_end_to_end(mode):
    torch.manual_seed(0)
    model = LOmniLearned(
        input_dim=4, mode=mode, num_classes=2, hidden_s_channels=16,
        num_transformers=1, num_transformers_head=1, num_tokens=2, num_heads=2,
        use_local=True, local_int=True, K=4,
    )
    x = make_batch()
    out = model(x, torch.randint(0, 2, (3,)), fourmomenta=to_p4(x))
    loss = out["y_pred"].sum() if mode == "classifier" else (out["z_pred"] - out["v"]).pow(2).mean()
    loss.backward()
    assert all(p.grad is not None for p in model.body.local_physics.parameters())
