import types

import pytest
import torch

from lomnilearned.network import LGATrClassifier, LOmniLearned
from lomnilearned.utils import (
    filter_partial_model,
    get_model_parameters,
    get_param_groups,
    restore_checkpoint,
    save_checkpoint,
    shadow_copy,
)


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_filter_partial_model_keeps_lgatr_linear_out(network):
    torch.manual_seed(0)
    head = LGATrClassifier(
        network=network,
        hidden_s_channels=16,
        num_transformers=1,
        num_heads=2,
        num_tokens=2,
        num_classes=3,
    )
    state = head.state_dict()
    filtered = filter_partial_model(state, state)

    # the task readout is dropped, lgatr's internal linear_out.* keys survive
    assert not any(k.startswith("out.") for k in filtered)
    kept_linear_out = [k for k in filtered if "linear_out." in k]
    assert kept_linear_out
    assert set(state) - set(filtered) == {k for k in state if k.startswith("out.")}


def test_filter_partial_model_drops_shape_mismatches():
    state = {"a.weight": torch.zeros(2, 2), "b.weight": torch.zeros(3)}
    model_state = {"a.weight": torch.zeros(2, 2), "b.weight": torch.zeros(4)}
    filtered = filter_partial_model(state, model_state)
    assert set(filtered) == {"a.weight"}


def make_pretrain_model(network, num_classes=6):
    torch.manual_seed(0)
    return LOmniLearned(
        input_dim=4,
        mode="pretrain",
        network=network,
        num_classes=num_classes,
        hidden_s_channels=16,
        num_transformers=1,
        num_transformers_head=1,
        num_tokens=2,
        num_heads=2,
    )


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_checkpoint_roundtrip_and_finetune_filter(network, tmp_path):
    model = make_pretrain_model(network)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    ema_model = shadow_copy(model)
    wrapped = types.SimpleNamespace(module=model)

    save_checkpoint(
        wrapped, ema_model, 0, optimizer, 1.0, scheduler, str(tmp_path), "ckpt.pt"
    )

    # strict round trip into an identically configured model
    torch.manual_seed(1)
    fresh = make_pretrain_model(network)
    fresh.load_state_dict(
        {k: torch.zeros_like(v) for k, v in fresh.state_dict().items()}
    )
    # restore_checkpoint moves the model to the GPU when there is one
    restore_checkpoint(fresh, str(tmp_path), "ckpt.pt", 0)
    for (name, a), b in zip(fresh.state_dict().items(), model.state_dict().values()):
        torch.testing.assert_close(a, b.to(a.device), msg=name)

    # fine-tune restore into a classifier with a different task width
    torch.manual_seed(2)
    finetune = LOmniLearned(
        input_dim=4,
        mode="classifier",
        network=network,
        num_classes=3,
        hidden_s_channels=16,
        num_transformers=1,
        num_transformers_head=1,
        num_tokens=2,
        num_heads=2,
    )
    before_out = finetune.classifier.out.weight.clone()
    restore_checkpoint(finetune, str(tmp_path), "ckpt.pt", 0, fine_tune=True)

    # lgatr internals (incl. linear_out.*) were loaded from the checkpoint
    for name, param in finetune.classifier.net.state_dict().items():
        torch.testing.assert_close(
            param, model.classifier.net.state_dict()[name].to(param.device), msg=name
        )
    # the task readout was excluded and keeps its fresh initialization
    out_weight = finetune.classifier.out.weight
    torch.testing.assert_close(out_weight, before_out.to(out_weight.device))


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_generator_finetune_reinitializes_velocity_projection(network, tmp_path):
    model = make_pretrain_model(network)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    wrapped = types.SimpleNamespace(module=model)
    save_checkpoint(wrapped, None, 0, optimizer, 1.0, scheduler, str(tmp_path), "g.pt")

    torch.manual_seed(3)
    finetune = LOmniLearned(
        input_dim=4,
        mode="generator",
        network=network,
        num_classes=6,
        hidden_s_channels=16,
        num_transformers=1,
        num_transformers_head=1,
        num_tokens=2,
        num_heads=2,
    )
    fresh_out = {
        k: v.clone()
        for k, v in finetune.generator.state_dict().items()
        if k.startswith("net.linear_out.")
    }
    restore_checkpoint(finetune, str(tmp_path), "g.pt", 0, fine_tune=True)

    for name, param in finetune.generator.state_dict().items():
        if name.startswith("net.linear_out."):
            torch.testing.assert_close(
                param, fresh_out[name].to(param.device), msg=name
            )
        else:
            torch.testing.assert_close(
                param, model.generator.state_dict()[name].to(param.device), msg=name
            )


def test_finetune_lr_boost_covers_new_layers():
    model = make_pretrain_model("lgatr")
    groups = get_param_groups(model, wd=0.1, lr=1e-4, lr_factor=10, fine_tune=True)
    boosted = {id(p) for g in groups if g["lr"] == 1e-3 for p in g["params"]}
    named = dict(model.named_parameters())
    assert id(named["classifier.out.weight"]) in boosted
    assert id(named["body.net.linear_in.s2s.weight"]) in boosted
    assert any(id(p) in boosted for n, p in named.items() if n.startswith("generator."))
    assert id(named["body.net.blocks.0.attention.out_linear.weight"]) not in boosted


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_weight_decay_skips_1d_params(network):
    model = make_pretrain_model(network)
    groups = get_param_groups(model, wd=0.1, lr=1e-4, lr_factor=10, fine_tune=True)
    decay = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(decay) == len(params)
    for p in params:
        assert decay[id(p)] == (0.1 if p.squeeze().ndim > 1 else 0.0)
    assert 0.0 in decay.values() and 0.1 in decay.values()


@pytest.mark.parametrize("network", ["lgatr", "lgatr_slim"])
def test_model_size_presets_build_and_grow(network):
    counts = []
    for size in ["small", "medium", "large"]:
        torch.manual_seed(0)
        model = LOmniLearned(
            input_dim=4, mode="pretrain", network=network, **get_model_parameters(size)
        )
        counts.append(sum(p.numel() for p in model.parameters()))
    assert counts[0] < counts[1] < counts[2]
