import torch

from lomnilearned.network import LGATrClassifier
from lomnilearned.utils import filter_partial_model


def test_filter_partial_model_keeps_lgatr_linear_out():
    torch.manual_seed(0)
    head = LGATrClassifier(
        base_dim=16, num_transformers=1, num_heads=2, num_tokens=2, num_classes=3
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
