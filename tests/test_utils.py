import torch

from lomnilearned.network import LGATrClassifier, LOmniLearned
from lomnilearned.utils import filter_partial_model, get_model_parameters


def test_filter_partial_model_keeps_lgatr_linear_out():
    torch.manual_seed(0)
    head = LGATrClassifier(
        hidden_s_channels=16, num_transformers=1, num_heads=2, num_tokens=2, num_classes=3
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


def test_model_size_presets_build_and_grow():
    counts = []
    for size in ["small", "medium", "large"]:
        torch.manual_seed(0)
        model = LOmniLearned(input_dim=4, mode="pretrain", **get_model_parameters(size))
        counts.append(sum(p.numel() for p in model.parameters()))
    assert counts[0] < counts[1] < counts[2]
