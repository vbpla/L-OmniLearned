import pytest
import torch
from lgatr import extract_vector

from lomnilearned.coords import collider_to_fourmomenta
from lomnilearned.embedding import (
    MOMENTUM_SCALE,
    ScalarGroupDropout,
    add_condition_tokens,
    add_global_tokens,
    add_spurions,
    apply_boost,
    embed_jets,
    jet_restframe_boost,
    one_hot_pid,
    restframe_boost,
)


def make_batch(batch=3, npart=10, seed=0):
    # 4-momenta with the last 3 slots zero-padded, built from collider variables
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
    return collider_to_fourmomenta(x, x[..., 2:3] != 0)


@pytest.mark.parametrize(
    "slim,beam,n_spurions,mv_dim", [(False, "xyplane", 2, 16), (True, "lightlike", 3, 4)]
)
def test_embed_jets_shapes_and_roles(slim, beam, n_spurions, mv_dim):
    x = make_batch()
    pid = torch.randint(1, 9, x.shape[:2])
    pid[x[..., 0] == 0] = 0
    add_info = torch.rand(*x.shape[:2], 2) * (x[..., 0:1] != 0)
    cond = torch.rand(x.shape[0], 3)
    time_embed = torch.rand(x.shape[0], 5)

    mv, s, mask, roles = embed_jets(
        x,
        x[..., 0:1] != 0,
        pid=pid,
        pid_dim=9,
        add_info=add_info,
        condition_embeds=[cond, time_embed],
        beam_spurion=beam,
        slim=slim,
    )
    n_items = sum(roles.values())
    assert roles == {"tokens": 4, "conditions": 2, "spurions": n_spurions, "particles": 10}
    assert mv.shape == (3, n_items, 1, mv_dim)
    # scalar width: 9 (pid) + 2 (add) + 3 (cond block) + 5 (time block) + 4 (token ids)
    assert s.shape == (3, n_items, 23)
    assert mask.shape == (3, n_items, 1) and mask.dtype == torch.bool


def test_particles_carry_scaled_fourmomenta():
    x = make_batch()
    mv, _, _, roles = embed_jets(x, x[..., 0:1] != 0, num_tokens=2)
    particles = mv[:, roles["tokens"] + roles["spurions"] :]
    torch.testing.assert_close(particles[..., 0, 1:5], x / MOMENTUM_SCALE)
    # only the vector grade is populated for particles
    assert torch.all(particles[..., 0, 0] == 0)
    assert torch.all(particles[..., 0, 5:] == 0)


@pytest.mark.parametrize("slim,beam", [(False, "xyplane"), (True, "lightlike")])
def test_padded_particles_stay_zero_and_masked(slim, beam):
    x = make_batch()
    cond = torch.rand(x.shape[0], 3)
    mv, s, mask, roles = embed_jets(
        x, x[..., 0:1] != 0, condition_embeds=[cond], beam_spurion=beam, slim=slim
    )
    start = roles["tokens"] + roles["conditions"] + roles["spurions"]
    assert torch.all(mv[:, start:][:, -3:] == 0)
    assert torch.all(s[:, start:][:, -3:] == 0)
    assert torch.all(~mask[:, start:][:, -3:])
    # tokens, condition tokens and spurions are always valid
    assert torch.all(mask[:, :start])


def test_condition_tokens_own_their_channel_blocks():
    x = make_batch()
    pid = torch.randint(1, 9, x.shape[:2])
    cond, time_embed = torch.rand(x.shape[0], 3), torch.rand(x.shape[0], 5)
    mv, s, _, roles = embed_jets(
        x, x[..., 0:1] != 0, pid=pid, condition_embeds=[cond, time_embed], num_tokens=2
    )
    tok, cnd = roles["tokens"], roles["conditions"]
    # layout: [pid 9 | cond 3 | time 5 | token ids 2]
    assert torch.all(mv[:, tok : tok + cnd] == 0)
    torch.testing.assert_close(s[:, tok, 9:12], cond)
    torch.testing.assert_close(s[:, tok + 1, 12:17], time_embed)
    assert torch.all(s[:, tok, 12:] == 0) and torch.all(s[:, tok + 1, :12] == 0)
    # no other item carries the condition or time channels
    others = torch.cat([s[:, :tok], s[:, tok + cnd :]], dim=1)
    assert torch.all(others[..., 9:17] == 0)


def test_spurions_are_unscaled_references():
    x = make_batch()
    mv, s, _, roles = embed_jets(x, x[..., 0:1] != 0, beam_spurion="xyplane", spurion_scale=2.0)
    spurions = mv[:, roles["tokens"] : roles["tokens"] + roles["spurions"]]
    # xyplane bivector (component 8) and time vector (component 1), times scale
    assert torch.all(spurions[:, 0, 0, 8] == 2.0)
    assert torch.all(spurions[:, 1, 0, 1] == 2.0)
    # spurions carry no scalar features
    assert torch.all(s[:, roles["tokens"] : roles["tokens"] + roles["spurions"]] == 0)


def test_slim_spurions_are_scaled_four_vectors():
    x = make_batch()
    mv, s, _, roles = embed_jets(
        x, x[..., 0:1] != 0, beam_spurion="lightlike", spurion_scale=2.0, slim=True
    )
    spurions = mv[:, roles["tokens"] : roles["tokens"] + roles["spurions"], 0]
    expected = 2.0 * torch.tensor(
        [[1.0, 0, 0, 1], [1.0, 0, 0, -1], [1.0, 0, 0, 0]]  # beams +/-z, time
    )
    torch.testing.assert_close(spurions, expected.expand(x.shape[0], 3, 4))
    assert torch.all(s[:, roles["tokens"] : roles["tokens"] + roles["spurions"]] == 0)


@pytest.mark.parametrize("slim,beam", [(False, "xyplane"), (True, "lightlike")])
def test_global_tokens_have_zero_mv_and_one_hot_ids(slim, beam):
    x = make_batch()
    mv, s, _, roles = embed_jets(
        x, x[..., 0:1] != 0, num_tokens=3, beam_spurion=beam, slim=slim
    )
    assert torch.all(mv[:, : roles["tokens"]] == 0)
    ids = s[:, : roles["tokens"], -3:]
    torch.testing.assert_close(
        ids, torch.eye(3).expand(x.shape[0], 3, 3)
    )
    # id channels are zero for every non-token item
    assert torch.all(s[:, roles["tokens"] :, -3:] == 0)


def test_add_spurions_and_tokens_compose():
    mv = torch.rand(2, 5, 1, 16)
    s = torch.rand(2, 5, 7)
    mask = torch.ones(2, 5, 1, dtype=torch.bool)
    mv, s, mask, n_sp = add_spurions(mv, s, mask, beam_spurion="lightlike")
    assert n_sp == 3  # two beams + time
    mv, s, mask, n_cond = add_condition_tokens(mv, s, mask, [torch.rand(2, 4)])
    assert n_cond == 1
    mv, s, mask, n_tok = add_global_tokens(mv, s, mask, num_tokens=2)
    assert mv.shape == (2, 11, 1, 16)
    assert s.shape == (2, 11, 13)


def test_one_hot_pid_padding_row_is_zero():
    pid = torch.tensor([[0, 1, 8]])
    onehot = one_hot_pid(pid, 9)
    assert torch.all(onehot[0, 0] == 0)
    assert onehot[0, 1, 1] == 1 and onehot[0, 2, 8] == 1


def test_scalar_group_dropout():
    drop = ScalarGroupDropout(rate=1.0)
    groups = [torch.rand(8, 5, 3), torch.rand(8, 5, 2)]

    drop.eval()
    out = drop(groups)
    assert all(torch.equal(a, b) for a, b in zip(out, groups))

    drop.train()
    out = drop(groups)
    assert all(torch.all(g == 0) for g in out)


def test_scalar_group_dropout_is_per_event_and_per_group():
    torch.manual_seed(0)
    drop = ScalarGroupDropout(rate=0.5).train()
    groups = [torch.ones(64, 5, 3), torch.ones(64, 5, 2)]
    out = drop(groups)
    for g in out:
        per_event = g.flatten(1).sum(-1)
        # each event is either fully kept or fully zeroed
        assert torch.all((per_event == 0) | (per_event == g[0].numel()))
        assert 0 < (per_event == 0).sum() < 64
    # groups draw independent coins: some events differ between the two groups
    kept0 = out[0].flatten(1).sum(-1) > 0
    kept1 = out[1].flatten(1).sum(-1) > 0
    assert torch.any(kept0 != kept1)


def test_momentum_scale_parameter():
    x = make_batch()
    mv, _, _, roles = embed_jets(x, x[..., 0:1] != 0, num_tokens=1, momentum_scale=20.0)
    start = roles["tokens"] + roles["spurions"]
    torch.testing.assert_close(mv[:, start:, 0, 1:5], x / 20.0)


def test_restframe_boost_matches_lorentz_algebra():
    p = torch.tensor([[50.0, 10.0, -20.0, 30.0], [7.0, 0.0, 0.0, 6.0]], dtype=torch.float64)
    boost = restframe_boost(p)
    eta = torch.diag(torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=torch.float64))
    # Lorentz transformation that takes p to (m, 0, 0, 0)
    torch.testing.assert_close(boost.transpose(-1, -2) @ eta @ boost, eta.expand(2, 4, 4))
    rest = torch.zeros_like(p)
    rest[:, 0] = (p[:, 0] ** 2 - (p[:, 1:] ** 2).sum(-1)).sqrt()
    torch.testing.assert_close(apply_boost(boost, p.unsqueeze(1)).squeeze(1), rest)
    q = torch.rand(2, 5, 4, dtype=torch.float64)
    torch.testing.assert_close(apply_boost(boost, apply_boost(boost, q), inverse=True), q)


@pytest.mark.parametrize("slim,mv_dim", [(False, 16), (True, 4)])
def test_rest_frame_boosts_particles_and_spurions_together(slim, mv_dim):
    x = make_batch()
    mask = x[..., 0:1] != 0
    kwargs = dict(num_tokens=1, beam_spurion="lightlike", slim=slim)
    mv_lab, _, _, roles = embed_jets(x, mask, **kwargs)
    mv_rest, _, mask_out, _ = embed_jets(x, mask, rest_frame=True, **kwargs)
    to_vec = (lambda v: v) if slim else extract_vector
    lab, rest = to_vec(mv_lab[:, :, 0]), to_vec(mv_rest[:, :, 0])
    assert mv_rest.shape == mv_lab.shape and mv_rest.shape[-1] == mv_dim
    torch.testing.assert_close(rest, apply_boost(jet_restframe_boost(x, mask), lab))
    start = roles["tokens"] + roles["spurions"]
    jet = rest[:, start:].sum(1)
    torch.testing.assert_close(jet[:, 1:], torch.zeros_like(jet[:, 1:]), atol=1e-4, rtol=0)
    assert torch.all(rest[:, start:][~mask_out[:, start:, 0]] == 0)


def test_rest_frame_rejects_bivector_spurions():
    x = make_batch()
    with pytest.raises(ValueError, match="vector spurions"):
        embed_jets(x, x[..., 0:1] != 0, beam_spurion="xyplane", rest_frame=True)


def test_slim_embedding_uses_four_vectors():
    x = make_batch()
    mv, s, mask, roles = embed_jets(
        x, x[..., 0:1] != 0, num_tokens=2, beam_spurion="lightlike", slim=True
    )
    assert roles["spurions"] == 3  # two lightlike beams + time
    n_items = roles["tokens"] + roles["spurions"] + roles["particles"]
    assert mv.shape == (3, n_items, 1, 4)
    start = roles["tokens"] + roles["spurions"]
    torch.testing.assert_close(mv[:, start:, 0, :], x / MOMENTUM_SCALE)


def test_slim_rejects_xyplane():
    x = make_batch()
    with pytest.raises(ValueError, match="bivector"):
        embed_jets(x, x[..., 0:1] != 0, beam_spurion="xyplane", slim=True)


def test_aux_scalars_match_collider_variables():
    from lomnilearned.embedding import NUM_AUX_SCALARS, aux_scalars

    x = make_batch()
    mask = x[..., 0:1] != 0
    aux = aux_scalars(x, mask)
    assert aux.shape == (*x.shape[:2], NUM_AUX_SCALARS)
    assert torch.isfinite(aux).all()
    # padded particles carry zeros
    assert torch.all(aux[:, -3:] == 0)
    # log pT and log E undo the standardisation back to the inputs
    pt = torch.sqrt(x[..., 1] ** 2 + x[..., 2] ** 2)
    valid = mask[..., 0]
    torch.testing.assert_close(aux[..., 0][valid] / 0.7 + 1.7, pt.log()[valid])
    torch.testing.assert_close(aux[..., 1][valid] / 0.7 + 2.0, x[..., 0].log()[valid])
    # dR from dphi and deta
    torch.testing.assert_close(
        aux[..., 6][valid] / 4.0 + 0.2, torch.hypot(aux[..., 4], aux[..., 5])[valid]
    )


def test_aux_scalars_lead_the_scalar_inputs_and_skip_dropout():
    from lomnilearned.embedding import aux_scalars

    x = make_batch()
    mask = x[..., 0:1] != 0
    pid = torch.randint(1, 9, x.shape[:2])
    drop_all = ScalarGroupDropout(1.0).train()
    _, s, _, roles = embed_jets(
        x, mask, pid=pid, num_tokens=1, use_aux_scalars=True, feature_dropout=drop_all
    )
    start = roles["tokens"] + roles["spurions"]
    torch.testing.assert_close(s[:, start:, :7], aux_scalars(x, mask))
    # the pid group is dropped, the kinematics are not
    assert torch.all(s[:, start:, 7:16] == 0)
    # width: 7 (aux) + 9 (pid) + 1 (token id)
    assert s.shape[-1] == 17
