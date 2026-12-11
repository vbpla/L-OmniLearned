import pytest
import torch

from lomnilearned.diffusion import (
    BASE_STATS,
    base_name,
    generate,
    get_eps,
    perturb,
)
from lomnilearned.coords import collider_to_fourmomenta
from lomnilearned.network import LOmniLearned


def make_batch(batch=3, npart=12, seed=0):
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
    x[:, -4:, :] = 0.0
    return x


def make_tiny_model(mode="generator", network="lgatr"):
    torch.manual_seed(0)
    return LOmniLearned(
        input_dim=4,
        network=network,
        conditional=True,
        cond_dim=3,
        mode=mode,
        num_classes=2,
        hidden_s_channels=16,
        num_transformers=1,
        num_transformers_head=1,
        num_tokens=2,
        num_heads=2,
    )


def test_perturb_t0_is_data_in_collider_space():
    x = make_batch()
    z, v, v_weight = perturb(x, torch.zeros(x.shape[0]), x[..., 2:3] != 0, "top")
    # t=0: alpha=1, sigma=0 -> z is the data itself; trajectories are straight
    # in collider space, so no coordinate transform is applied
    torch.testing.assert_close(z, x)
    assert torch.all(v_weight == 1.0)
    # the noise endpoint eps = x + v is a fitted collider-space sample
    eps = x + v
    assert torch.isfinite(eps).all()
    assert torch.all(eps[x[..., 2] == 0] == 0)


def test_perturb_padded_slots_stay_zero():
    x = make_batch()
    z, v, _ = perturb(x, torch.rand(x.shape[0]), x[..., 2:3] != 0, "top")
    assert torch.all(z[:, -4:, :] == 0)
    assert torch.all(v[:, -4:, :] == 0)
    assert torch.isfinite(z).all() and torch.isfinite(v).all()


def test_perturb_dphi_follows_shortest_angular_path(monkeypatch):
    import lomnilearned.diffusion as diffusion

    # endpoints straddling the +-pi branch cut: the dphi velocity takes the
    # short way through the cut and the interpolant stays wrapped
    x = torch.zeros(2, 3, 4)
    x[..., 1] = torch.pi - 0.1
    x[..., 2] = 1.0
    mask = x[..., 2:3] != 0
    eps = torch.zeros_like(x)
    eps[..., 1] = -(torch.pi - 0.1)
    monkeypatch.setattr(diffusion, "get_eps", lambda x_, m, dataset: eps * m)

    z, v, _ = diffusion.perturb(x, torch.full((2,), 0.5), mask, "top")
    torch.testing.assert_close(v[..., 1], torch.full_like(v[..., 1], 0.2))
    assert torch.all(z[..., 1].abs() <= torch.pi)
    # halfway along the short path: pi - 0.1 + 0.1 = pi, wrapped to -pi
    torch.testing.assert_close(z[..., 1], torch.full_like(z[..., 1], -torch.pi))


@pytest.mark.parametrize("dataset", ["lhco", "jetnet150", "top"])
def test_eps_is_physical_and_paths_stay_physical(dataset):
    torch.manual_seed(0)
    like = torch.zeros(4000, 10, 4)
    mask = torch.ones(4000, 10, 1, dtype=torch.bool)
    mask[:, -2:] = False
    eps = get_eps(like, mask, dataset)
    valid = mask.squeeze(-1)
    assert torch.all(eps[valid][:, 3] >= eps[valid][:, 2])  # E >= pT
    assert torch.all(eps[~valid] == 0)
    # straight paths to a physical data point keep log E >= log pT at every t
    x = torch.randn(4000, 10, 4)
    x[..., 3] = x[..., 2] + x[..., 3].abs()
    for t in (0.1, 0.5, 0.9):
        z = (1 - t) * x + t * eps
        assert torch.all(z[valid][:, 3] >= z[valid][:, 2] - 1e-6)


def test_dataset_names_reach_their_stats():
    # upstream compared the CLI name to "jetnet" exactly, which jetnet150 never matched
    assert base_name("jetnet150") == base_name("jetnet30_ae") == "jetnet"
    assert base_name("lhco") == "lhco"
    assert base_name("jetclass") not in BASE_STATS
    torch.manual_seed(0)
    eps = get_eps(torch.zeros(20000, 1, 4), torch.ones(20000, 1, 1), "jetnet150")
    means, stds, _ = BASE_STATS["jetnet"]
    torch.testing.assert_close(eps[:, 0, 2].mean(), torch.tensor(means[2]), atol=0.03, rtol=0)
    torch.testing.assert_close(eps[:, 0, 0].std(), torch.tensor(stds[0]), atol=0.01, rtol=0)



@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_forward_runs_and_backprops(network):
    model = make_tiny_model(network=network)
    x = make_batch()
    y = torch.randint(0, 2, (x.shape[0],))
    cond = torch.rand(x.shape[0], 3)
    outputs = model(x, y, cond=cond, fourmomenta=collider_to_fourmomenta(x, x[..., 2:3] != 0))
    assert outputs["z_pred"].shape == x.shape
    assert torch.isfinite(outputs["z_pred"]).all()
    assert torch.isfinite(outputs["v"]).all()
    # gradients must survive the in-place SCALAR_DIMS overwrite in the head
    ((outputs["z_pred"] - outputs["v"]) ** 2).mean().backward()
    grads = [p.grad for p in model.generator.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_generate_returns_collider_features(network):
    model = make_tiny_model(network=network)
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
    # the dphi component is wrapped to [-pi, pi)
    assert torch.all(pred[..., 1].abs() <= torch.pi)


def test_generator_rejects_non_kinematic_input_width():
    torch.manual_seed(0)
    model = LOmniLearned(
        input_dim=7,
        mode="generator",
        hidden_s_channels=16,
        num_transformers=1,
        num_transformers_head=1,
        num_tokens=2,
        num_heads=2,
    )
    x = torch.rand(2, 5, 7)
    with pytest.raises(ValueError, match="4 kinematic features"):
        model(x, torch.zeros(2, dtype=torch.long), fourmomenta=torch.rand(2, 5, 4))

