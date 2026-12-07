import os
import socket

import numpy as np
import torch
from copy import deepcopy
import torch.distributed as dist
from torch.distributed import init_process_group, get_rank
import requests


def get_model_parameters(model_size):
    # L-GATr sizes; "small" follows the reference tagging config
    # (hidden_mv=16, hidden_s=32, 8 heads). Heads stay at 8: lgatr sizes its
    # per-head multivector channels as hidden_mv // num_heads
    model_dict = {}
    if model_size == "small":
        model_dict["num_transformers"] = 8
        model_dict["num_transformers_head"] = 2
        model_dict["num_tokens"] = 4
        model_dict["num_heads"] = 8
        model_dict["hidden_mv_channels"] = 16
        model_dict["hidden_s_channels"] = 32
        model_dict["mlp_ratio"] = 2

    elif model_size == "medium":
        model_dict["num_transformers"] = 12
        model_dict["num_transformers_head"] = 2
        model_dict["num_tokens"] = 4
        model_dict["num_heads"] = 8
        model_dict["hidden_mv_channels"] = 32
        model_dict["hidden_s_channels"] = 64
        model_dict["mlp_ratio"] = 2

    elif model_size == "medium_slim":
        model_dict["num_transformers"] = 12
        model_dict["num_transformers_head"] = 0
        model_dict["num_tokens"] = 1
        model_dict["num_heads"] = 8
        model_dict["hidden_mv_channels"] = 32
        model_dict["hidden_s_channels"] = 96
        model_dict["mlp_ratio"] = 2
        model_dict["block_mlp_ratio"] = 2

    elif model_size == "medium_slim2":
        model_dict["num_transformers"] = 12
        model_dict["num_transformers_head"] = 2
        model_dict["num_tokens"] = 1
        model_dict["num_heads"] = 8
        model_dict["hidden_mv_channels"] = 32
        model_dict["hidden_s_channels"] = 96
        model_dict["mlp_ratio"] = 2
        model_dict["block_mlp_ratio"] = 2

    elif model_size == "large":
        model_dict["num_transformers"] = 20
        model_dict["num_transformers_head"] = 4
        model_dict["num_tokens"] = 4
        model_dict["num_heads"] = 8
        model_dict["hidden_mv_channels"] = 64
        model_dict["hidden_s_channels"] = 128
        model_dict["mlp_ratio"] = 2

    elif model_size == "reference":
        # L-GATr paper tagging network (Table 9, lorentz-gatr gatr_tagging.yaml):
        # one 12-block stack, a single global token and a linear readout
        model_dict["num_transformers"] = 12
        model_dict["num_transformers_head"] = 0
        model_dict["num_tokens"] = 1
        model_dict["num_heads"] = 8
        model_dict["hidden_mv_channels"] = 16
        model_dict["hidden_s_channels"] = 32
        model_dict["mlp_ratio"] = 2
        model_dict["attn_ratio"] = 2
        model_dict["head_scale"] = True
        model_dict["block_mlp_ratio"] = 2

    elif model_size == "reference2":
        # "reference" blocks with the "small" layout: 8 + 2 head blocks, 4 tokens
        model_dict["num_transformers"] = 8
        model_dict["num_transformers_head"] = 2
        model_dict["num_tokens"] = 4
        model_dict["num_heads"] = 8
        model_dict["hidden_mv_channels"] = 16
        model_dict["hidden_s_channels"] = 32
        model_dict["mlp_ratio"] = 2
        model_dict["attn_ratio"] = 2
        model_dict["head_scale"] = True
        model_dict["block_mlp_ratio"] = 2

    elif model_size == "reference3":
        # "reference" with 2 head blocks
        model_dict["num_transformers"] = 12
        model_dict["num_transformers_head"] = 2
        model_dict["num_tokens"] = 1
        model_dict["num_heads"] = 8
        model_dict["hidden_mv_channels"] = 16
        model_dict["hidden_s_channels"] = 32
        model_dict["mlp_ratio"] = 2
        model_dict["attn_ratio"] = 2
        model_dict["head_scale"] = True
        model_dict["block_mlp_ratio"] = 2
    else:
        raise ValueError(f"Invalid model size: {model_size}")

    return model_dict


def pad_array(tensor_list, M: int = 150) -> torch.Tensor:
    """
    Given a list of torch tensors, each of shape (B, N_i, F),
    pads or truncates each along dimension N to length M,
    and returns a single tensor of shape (I, M, F), where
      H = sum over list of B,
      M = target length,
      F = feature dimension.
    """
    # Determine total number of samples and feature dim
    H = sum(t.shape[0] for t in tensor_list)
    _, _, F = tensor_list[0].shape

    # Use the dtype/device of the first tensor
    device = tensor_list[0].device
    dtype = tensor_list[0].dtype

    # Allocate output buffer
    out = torch.zeros((H, M, F), dtype=dtype, device=device)

    idx = 0
    for t in tensor_list:
        B, N, F_ = t.shape
        assert F_ == F, "All tensors must have the same feature dimension F"

        if N < M:
            # create a (B, M, F) zero tensor and copy `t` into its first N slots
            padded = torch.zeros((B, M, F), dtype=dtype, device=device)
            padded[:, :N, :] = t
        else:
            # truncate to the first M points
            padded = t[:, :M, :]

        out[idx : idx + B] = padded
        idx += B

    return out


def get_class_loss(weight, pred, y, class_cost, use_event_loss=False, logs={}):
    loss = 0.0
    if use_event_loss:
        event_mask = y >= 200
        if event_mask.any():
            loss_event = torch.mean(
                weight[event_mask]
                * class_cost(pred[event_mask][:, 200:], y[event_mask] - 200)
            )
            logs["loss_class_event"] += loss_event.detach()
            loss = loss + loss_event
        if (~event_mask).any():
            loss_class = torch.mean(
                weight[~event_mask]
                * class_cost(pred[~event_mask][:, :200], y[~event_mask])
            )
            logs["loss_class"] += loss_class.detach()
            loss = loss + loss_class
    else:
        loss_class = torch.mean(weight * class_cost(pred, y))
        loss = loss + loss_class
        logs["loss_class"] += loss_class.detach()

    return loss


def get_loss(
    outputs,
    y,
    class_cost,
    gen_cost,
    use_event_loss,
    logs,
):
    loss = 0.0
    if outputs["y_pred"] is not None:
        counts = torch.bincount(y, minlength=outputs["y_pred"].shape[-1]).float()
        class_weights = 1.0 / (counts + 1e-6)
        weights = class_weights[y]
        weights = weights / weights.mean()

        loss_class = get_class_loss(
            weights, outputs["y_pred"], y, class_cost, use_event_loss, logs
        )

        loss = loss + loss_class

    if outputs["z_pred"] is not None:
        nonzero = (outputs["v"][:, :, 0] != 0).sum(1)
        loss_gen = outputs["v_weight"] * gen_cost(outputs["v"], outputs["z_pred"])
        loss_gen = loss_gen.sum((1, 2)) / nonzero
        loss_gen = loss_gen.mean()

        logs["loss_gen"] += loss_gen.detach()
        loss = loss + loss_gen

    logs["loss"] += loss.detach()
    return loss


def save_checkpoint(
    model,
    ema_model,
    epoch,
    optimizer,
    loss,
    lr_scheduler,
    checkpoint_dir,
    checkpoint_name,
):
    save_dict = {
        "body": model.module.body.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "loss": loss,
        "sched": lr_scheduler.state_dict(),
    }

    if model.module.classifier is not None:
        save_dict["classifier_head"] = model.module.classifier.state_dict()

    if model.module.generator is not None:
        save_dict["generator_head"] = model.module.generator.state_dict()
    if ema_model is not None:
        save_dict["ema_body"] = ema_model.body.state_dict()
        if model.module.generator is not None:
            save_dict["ema_generator"] = ema_model.generator.state_dict()

    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    torch.save(save_dict, os.path.join(checkpoint_dir, checkpoint_name))
    print(
        f"Epoch {epoch} | Training checkpoint saved at {os.path.join(checkpoint_dir, checkpoint_name)}"
    )


def filter_partial_model(state, model_state, is_main_node=False, exclude_prefixes=("out.",)):
    filtered_state = {}
    for k, v in state.items():
        if k.startswith(exclude_prefixes):
            if is_main_node:
                print(f"Skipping {k}: explicitly excluded from loading")
            continue

        if k in model_state and model_state[k].shape == v.shape:
            filtered_state[k] = v
        else:
            if is_main_node:
                print(
                    f"Skipping {k}: shape mismatch (checkpoint: {v.shape}, model: {model_state[k].shape if k in model_state else 'missing'})"
                )
    return filtered_state


def restore_checkpoint(
    model,
    checkpoint_dir,
    checkpoint_name,
    device,
    is_main_node=False,
    restore_ema_model=False,
    ema_model=None,
    fine_tune=False,
    optimizer=None,
    lr_scheduler=None,
):
    device = "cuda:{}".format(device) if torch.cuda.is_available() else "cpu"

    if fine_tune and not os.path.exists(os.path.join(checkpoint_dir, checkpoint_name)):
        print(f"Fetching pretrained checkpoint {checkpoint_name}")
        file_url = f"https://portal.nersc.gov/cfs/m4567/checkpoints/{checkpoint_name}"
        file_path = os.path.join(checkpoint_dir, checkpoint_name)
        with requests.get(file_url, stream=True) as r:
            r.raise_for_status()
            with open(file_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        print(f"Downloaded {checkpoint_name}")

    checkpoint = torch.load(
        os.path.join(checkpoint_dir, checkpoint_name),
        map_location=device,
    )

    base_model = model.module if hasattr(model, "module") else model
    base_model.to(device)

    if restore_ema_model:
        body_name = "ema_body"
        generator_name = "ema_generator"
    else:
        body_name = "body"
        generator_name = "generator_head"

    if not fine_tune:
        base_model.body.load_state_dict(checkpoint[body_name], strict=False)

        if base_model.classifier is not None and "classifier_head" in checkpoint:
            base_model.classifier.load_state_dict(
                checkpoint["classifier_head"], strict=True
            )

        if base_model.generator is not None:
            base_model.generator.load_state_dict(
                checkpoint[generator_name], strict=True
            )

        if lr_scheduler is not None:
            lr_scheduler.load_state_dict(checkpoint["sched"])
        # save_checkpoint stores epoch + 1, i.e. the number of epochs completed
        startEpoch = checkpoint["epoch"]
        best_loss = checkpoint["loss"]

    else:
        if base_model.body is not None and "body" in checkpoint:
            filtered_state = filter_partial_model(
                checkpoint["body"], base_model.body.state_dict(), is_main_node
            )
            base_model.body.load_state_dict(filtered_state, strict=False)

        if base_model.classifier is not None and "classifier_head" in checkpoint:
            filtered_state = filter_partial_model(
                checkpoint["classifier_head"],
                base_model.classifier.state_dict(),
                is_main_node,
            )
            base_model.classifier.load_state_dict(filtered_state, strict=False)

        if base_model.generator is not None:
            filtered_state = filter_partial_model(
                checkpoint["generator_head"],
                base_model.generator.state_dict(),
                is_main_node,
                exclude_prefixes=("out.", "net.linear_out."),
            )
            base_model.generator.load_state_dict(filtered_state, strict=False)

        startEpoch = 0.0
        best_loss = np.inf

    if ema_model is not None:
        if fine_tune:
            ema_model.load_state_dict(base_model.state_dict())
        elif "ema_body" in checkpoint:
            ema_model.body.load_state_dict(checkpoint["ema_body"], strict=True)

            if base_model.generator is not None:
                ema_model.generator.load_state_dict(
                    checkpoint["ema_generator"], strict=True
                )

    if optimizer is not None:
        try:
            optimizer.load_state_dict(checkpoint["optimizer"])
        except Exception:
            if is_main_node:
                print("Optimizer cannot be loaded back, skipping...")

    return startEpoch, best_loss


def shadow_copy(model):
    ema_model = deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    return ema_model


def get_param_groups(model, wd, lr, lr_factor=1.0, fine_tune=False):
    # (new_layer, decay) -> params; biases, norm gains and other 1D params are not decayed
    groups = {key: [] for key in [(False, True), (False, False), (True, True), (True, False)]}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_new_layer = name.startswith(
            (
                "classifier.out",
                "generator",
                "body.net.linear_in",
            )
        )
        groups[(is_new_layer, param.squeeze().ndim > 1)].append(param)

    # Adjust learning rate for new layer if fine-tuning
    new_layer_lr = lr * lr_factor if fine_tune else lr
    return [
        {
            "params": params,
            "weight_decay": wd if decay else 0.0,
            "lr": new_layer_lr if is_new_layer else lr,
        }
        for (is_new_layer, decay), params in groups.items()
        if params
    ]


def get_checkpoint_name(tag):
    return f"best_model_{tag}.pt"


def is_master_node():
    if "RANK" in os.environ:
        return int(os.environ["RANK"]) == 0
    else:
        return True


def ddp_setup():
    """
    Args:
        rank: Unique identifixer of each process
        world_size: Total number of processes
    """
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if "MASTER_ADDR" not in os.environ:
        os.environ["MASTER_ADDR"] = "localhost"
        with socket.socket() as sock:
            sock.bind(("localhost", 0))
            os.environ["MASTER_PORT"] = str(sock.getsockname()[1])
        os.environ["RANK"] = "0"
        init_process_group(backend=backend, rank=0, world_size=1)
        rank = local_rank = 0
    else:
        init_process_group(backend=backend, init_method="env://")
        # overwrite variables with correct values from env
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = get_rank()

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        torch.backends.cudnn.benchmark = True

    return local_rank, rank, dist.get_world_size()
