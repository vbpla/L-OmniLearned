import types

import pytest
import torch

from lomnilearned.network import LGATrClassifier, LOmniLearned
from lomnilearned.utils import (
    filter_partial_model,
    get_model_parameters,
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
    restore_checkpoint(fresh, str(tmp_path), "ckpt.pt", 0)
    for (name, a), b in zip(fresh.state_dict().items(), model.state_dict().values()):
        torch.testing.assert_close(a, b, msg=name)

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
            param, model.classifier.net.state_dict()[name], msg=name
        )
    # the task readout was excluded and keeps its fresh initialization
    torch.testing.assert_close(finetune.classifier.out.weight, before_out)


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
