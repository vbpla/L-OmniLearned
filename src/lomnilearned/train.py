import json
import numpy as np
import torch
import torch.nn as nn
from lomnilearned.network import LOmniLearned
from lomnilearned.dataloader import load_data
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from pytorch_optimizer import Lion
from diffusers.optimization import get_cosine_schedule_with_warmup

from lomnilearned.utils import (
    is_master_node,
    ddp_setup,
    get_param_groups,
    get_checkpoint_name,
    shadow_copy,
    get_loss,
    save_checkpoint,
    restore_checkpoint,
    get_model_parameters,
)

import time
import os
import torch.amp as amp

torch.set_float32_matmul_precision("highest")
torch._dynamo.config.verbose = False


def get_logs(device):
    logs_buff = torch.zeros((4), dtype=torch.float32, device=device)
    logs = {}
    logs["loss"] = logs_buff[0].view(-1)
    logs["loss_class"] = logs_buff[1].view(-1)
    logs["loss_gen"] = logs_buff[2].view(-1)
    logs["loss_class_event"] = logs_buff[3].view(-1)
    return logs


def cycle(dataloader):
    # full passes back to back, so epochs shorter than a pass continue where the last one stopped
    while True:
        yield from dataloader


def train_step(
    model,
    data_iter,
    class_cost,
    gen_cost,
    optimizer,
    scheduler,
    device,
    iterations_per_epoch,
    use_event_loss=False,
    use_amp=False,
    gscaler=None,
    ema_model=None,
    ema_decay=0.9999,
    clip_grad=1.0,
    time_iterations=0,
):
    model.train()

    logs = get_logs(device)

    start = time.time()

    for batch_idx in range(iterations_per_epoch):
        batch = next(data_iter)

        optimizer.zero_grad()  # Zero the gradients

        X, y = batch["X"].to(device, dtype=torch.float), batch["y"].to(device)
        model_kwargs = {
            key: (batch[key].to(device) if batch[key] is not None else None)
            for key in ["cond", "pid", "add_info", "fourmomenta"]
            if key in batch
        }

        with amp.autocast(
            "cuda:{}".format(device) if torch.cuda.is_available() else "cpu",
            enabled=use_amp,
        ):
            outputs = model(X, y, **model_kwargs)
            loss = get_loss(
                outputs,
                y,
                class_cost,
                gen_cost,
                use_event_loss,
                logs,
            )

        if use_amp and gscaler is not None:
            gscaler.scale(loss).backward()
            gscaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)
            gscaler.step(optimizer)
            gscaler.update()
        else:
            loss.backward()  # Backward pass
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()  # Update parameters
        scheduler.step()

        if ema_model is not None:
            with torch.no_grad():
                for ema_p, model_p in zip(
                    ema_model.parameters(), model.module.parameters()
                ):
                    ema_p.mul_(ema_decay).add_(model_p, alpha=1.0 - ema_decay)

        # the first iteration (compilation, loader start-up) is timed apart from the next time_iterations
        if time_iterations > 0 and batch_idx in (0, time_iterations):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            if is_master_node():
                if batch_idx == 0:
                    print(f"Time taken for the first iteration is {time.time() - start:.1f} sec")
                else:
                    print(
                        f"Time taken for the next {time_iterations} iterations is {time.time() - start:.1f} sec"
                    )
            start = time.time()

    if dist.is_initialized():
        for key in logs:
            dist.all_reduce(logs[key].detach())
            logs[key] = float(logs[key] / dist.get_world_size() / iterations_per_epoch)

    return logs


def val_step(
    model,
    dataloader,
    class_cost,
    gen_cost,
    device,
    use_event_loss=False,
    iterations_per_epoch=-1,
):
    model.eval()

    logs = get_logs(device)

    if iterations_per_epoch < 0:
        iterations_per_epoch = len(dataloader)

    data_iter = iter(dataloader)
    for batch_idx in range(iterations_per_epoch):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        # for batch_idx, batch in enumerate(dataloader):
        X, y = batch["X"].to(device, dtype=torch.float), batch["y"].to(device)
        model_kwargs = {
            key: (batch[key].to(device) if batch[key] is not None else None)
            for key in ["cond", "pid", "add_info", "fourmomenta"]
            if key in batch
        }

        with torch.no_grad():
            outputs = model(X, y, **model_kwargs)
            get_loss(
                outputs,
                y,
                class_cost,
                gen_cost,
                use_event_loss,
                logs,
            )

    if dist.is_initialized():
        for key in logs:
            dist.all_reduce(logs[key].detach())
            logs[key] = float(logs[key] / dist.get_world_size() / iterations_per_epoch)

    return logs


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    lr_scheduler,
    num_epochs=1,
    device="cpu",
    patience=500,
    loss_class=nn.CrossEntropyLoss(),
    loss_gen=nn.MSELoss(),
    use_event_loss=False,
    output_dir="",
    save_tag="",
    iterations_per_epoch=-1,
    epoch_init=0,
    loss_init=np.inf,
    use_amp=False,
    run=None,
    ema_model=None,
    ema_decay=0.999,
    clip_grad=1.0,
):
    checkpoint_name = get_checkpoint_name(save_tag)

    losses = {
        "train_loss": [],
        "val_loss": [],
    }

    tracker = {"bestValLoss": loss_init, "bestEpoch": epoch_init}
    if use_amp:
        gscaler = amp.GradScaler()
    else:
        gscaler = None
    if iterations_per_epoch < 0:
        iterations_per_epoch = len(train_loader)
    train_iter = cycle(train_loader)
    for epoch in range(int(epoch_init), num_epochs):
        if isinstance(
            train_loader.sampler, torch.utils.data.distributed.DistributedSampler
        ):
            train_loader.sampler.set_epoch(epoch)

        start = time.time()
        train_logs = train_step(
            model,
            train_iter,
            loss_class,
            loss_gen,
            optimizer,
            lr_scheduler,
            device,
            use_event_loss=use_event_loss,
            iterations_per_epoch=iterations_per_epoch,
            use_amp=use_amp,
            gscaler=gscaler,
            ema_model=ema_model,
            ema_decay=ema_decay,
            clip_grad=clip_grad,
            time_iterations=1000 if epoch == int(epoch_init) else 0,
        )
        val_logs = val_step(
            model,
            val_loader,
            loss_class,
            loss_gen,
            device,
            use_event_loss=use_event_loss,
        )

        losses["train_loss"].append(train_logs["loss"])
        losses["val_loss"].append(val_logs["loss"])

        if is_master_node():
            print(
                f"Epoch [{epoch + 1}/{num_epochs}] Loss: {losses['train_loss'][-1]:.4f}, Val Loss: {losses['val_loss'][-1]:.4f} , lr: {lr_scheduler.get_last_lr()[0]}"
            )
            print(
                f"Class Loss: {train_logs['loss_class']:.4f}, Class Val Loss: {val_logs['loss_class']:.4f}"
            )
            if use_event_loss:
                print(
                    f"Class Event Loss: {train_logs['loss_class_event']:.4f}, Class Event Val Loss: {val_logs['loss_class_event']:.4f}"
                )
            print(
                f"Gen Loss: {train_logs['loss_gen']:.4f}, Gen Val Loss: {val_logs['loss_gen']:.4f}"
            )
            print(
                "Time taken for epoch {} is {} sec".format(epoch, time.time() - start)
            )

        if losses["val_loss"][-1] < tracker["bestValLoss"]:
            tracker["bestValLoss"] = losses["val_loss"][-1]
            tracker["bestEpoch"] = epoch

            if is_master_node():
                print("replacing best checkpoint ...")
                save_checkpoint(
                    model,
                    ema_model,
                    epoch + 1,
                    optimizer,
                    losses["val_loss"][-1],
                    lr_scheduler,
                    output_dir,
                    checkpoint_name,
                )

        if run is not None:
            for key in train_logs:
                run.log({f"train {key}": train_logs[key]})
            for key in val_logs:
                run.log({f"val {key}": val_logs[key]})

        if epoch - tracker["bestEpoch"] > patience:
            print(f"breaking on device: {device}")
            break

    if is_master_node():
        print(
            f"Training Complete, best loss: {tracker['bestValLoss']:.5f} at epoch {tracker['bestEpoch']}!"
        )
        # save losses
        json.dump(losses, open(f"{output_dir}/training_{save_tag}.json", "w"))


def wsd_rate(total_steps, pct_start, decay_frac=0.2):
    """LR multiplier for sched="wsd" (warmup-stable-decay).

    Linear warmup over pct_start of the steps, constant at lr, then a linear
    decay over the last decay_frac. Starts and ends where OneCycleLR's defaults
    do (lr / 25 and lr / 25 / 1e4), so the two differ only in the shape.
    """
    start, end = 1 / 25, 1 / 25 / 1e4
    warmup = pct_start * total_steps
    decay = (1 - decay_frac) * total_steps
    if not 0 <= warmup <= decay:
        raise ValueError("wsd needs pct_start <= 1 - decay_frac")

    def rate(step):
        if step < warmup:
            return start + (1 - start) * step / warmup
        if step < decay:
            return 1.0
        return 1 - (1 - end) * min(1.0, (step - decay) / (total_steps - decay))

    return rate


def run(
    outdir: str = "",
    save_tag: str = "",
    pretrain_tag: str = "pretrain",
    dataset: str = "top",
    path: str = "/pscratch/sd/v/vmikuni/datasets",
    wandb=False,
    fine_tune: bool = False,
    resuming: bool = False,
    num_feat: int = 4,
    model_size: str = "small",
    conditional: bool = False,
    num_cond: bool = 3,
    use_pid: bool = False,
    pid_idx: int = -1,
    pid_dim: int = 9,
    use_add: bool = False,
    num_add: int = 4,
    use_event_loss: bool = False,
    num_classes: int = 2,
    mode: str = "classifier",
    batch: int = 64,
    iterations: int = -1,
    epoch: int = 15,
    warmup_epoch: int = 1,
    use_amp: bool = False,
    optim: str = "lion",
    sched: str = "cosine",
    b1: float = 0.95,
    b2: float = 0.98,
    lr: float = 5e-4,
    lr_factor: float = 10.0,
    wd: float = 0.3,
    nevts: int = -1,
    mlp_drop: float = 0.1,
    feature_drop: float = 0.0,
    num_workers: int = 16,
    clip_inputs: bool = False,
    time_embed_dim: int = 8,
    beam_spurion: str = "lightlike",
    add_time_spurion: bool = True,
    beam_mirror: bool = True,
    spurion_scale: float = 1.0,
    momentum_scale: float = 1.0,
    network: str = "lgatr",
    torch_compile: bool = False,
    checkpoint_blocks: bool = False,
    clip_grad: float = 1.0,
    use_local: bool = False,
    local_interaction: bool = False,
    k: int = 10,
    stream: bool = False,
    fetch_step: float = 0.01,
    rest_frame: bool = False,
    aux_scalars: bool = True,
    pct_start: float = 0.1,
):
    local_rank, rank, size = ddp_setup()

    model_params = get_model_parameters(model_size)
    # set up model
    model = LOmniLearned(
        input_dim=num_feat,
        conditional=conditional,
        cond_dim=num_cond,
        pid=use_pid,
        pid_dim=pid_dim,
        add_info=use_add,
        add_dim=num_add,
        mode=mode,
        network=network,
        num_classes=num_classes,
        mlp_drop=mlp_drop,
        feature_drop=feature_drop,
        time_embed_dim=time_embed_dim,
        beam_spurion=beam_spurion,
        add_time_spurion=add_time_spurion,
        beam_mirror=beam_mirror,
        spurion_scale=spurion_scale,
        momentum_scale=momentum_scale,
        rest_frame=rest_frame,
        aux_scalars=aux_scalars,
        torch_compile=torch_compile,
        checkpoint_blocks=checkpoint_blocks,
        dataset=dataset,
        use_local=use_local,
        local_int=local_interaction,
        K=k,
        **model_params,
    )

    if rank == 0:
        d = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print("**** Setup ****")
        print(
            "Total params: %.2fM"
            % (sum(p.numel() for p in model.parameters()) / 1000000.0)
        )
        print(f"Training on device: {d}, with {size} GPUs")
        print("************")

    # load in train data
    train_loader = load_data(
        dataset,
        dataset_type="train",
        use_cond=conditional,
        use_pid=use_pid,
        pid_idx=pid_idx,
        use_add=use_add,
        num_add=num_add,
        path=path,
        batch=batch,
        num_workers=num_workers,
        rank=rank,
        size=size,
        clip_inputs=clip_inputs,
        mode=mode,
        nevts=nevts,
        stream=stream,
        fetch_step=fetch_step,
    )
    if rank == 0:
        print("**** Setup ****")
        print(f"Train dataset len: {len(train_loader)}")
        print("************")

    val_loader = load_data(
        dataset,
        dataset_type="val",
        use_cond=conditional,
        use_pid=use_pid,
        pid_idx=pid_idx,
        use_add=use_add,
        num_add=num_add,
        path=path,
        batch=batch,
        num_workers=num_workers,
        rank=rank,
        size=size,
        clip_inputs=clip_inputs,
        mode=mode,
        stream=stream,
        fetch_step=fetch_step,
    )

    param_groups = get_param_groups(
        model, wd, lr, lr_factor=lr_factor, fine_tune=fine_tune
    )

    if optim not in ["adam", "lion"]:
        raise ValueError(
            f"Optimizer '{optim}' not supported. Choose from adam or lion."
        )
    if sched not in ["cosine", "onecycle", "wsd"]:
        raise ValueError(
            f"Scheduler '{sched}' not supported. Choose from cosine, onecycle or wsd."
        )

    if optim == "lion":
        optimizer = Lion(param_groups, betas=(b1, b2))
    elif optim == "adam":
        optimizer = torch.optim.AdamW(param_groups)

    train_steps = len(train_loader) if iterations < 0 else iterations

    if sched == "onecycle":
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer=optimizer,
            total_steps=(train_steps * epoch),
            max_lr=lr,
            pct_start=pct_start,
        )
    elif sched == "wsd":
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, wsd_rate(train_steps * epoch, pct_start)
        )
    elif sched == "cosine":
        lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=train_steps * warmup_epoch,
            num_training_steps=(train_steps * epoch),
        )

    # Transfer model to GPU if available
    kwarg = {}
    if torch.cuda.is_available():
        device = local_rank
        model.to(local_rank)
        kwarg["device_ids"] = [device]
    else:
        model.cpu()
        device = "cpu"

    model = DDP(
        model,
        **kwarg,
    )

    # Set up EMA model
    ema_model = shadow_copy(model.module)

    epoch_init = 0
    loss_init = np.inf
    checkpoint_name = None

    if os.path.isfile(os.path.join(outdir, get_checkpoint_name(save_tag))) and resuming:
        if is_master_node():
            print(
                f"Continue training with checkpoint from {os.path.join(outdir, get_checkpoint_name(save_tag))}"
            )
        checkpoint_name = get_checkpoint_name(save_tag)
        fine_tune = False

    elif fine_tune:
        if is_master_node():
            print(
                f"Will fine-tune using checkpoint {os.path.join(outdir, get_checkpoint_name(pretrain_tag))}"
            )
        checkpoint_name = get_checkpoint_name(pretrain_tag)

    if checkpoint_name is not None:
        epoch_init, loss_init = restore_checkpoint(
            model,
            outdir,
            checkpoint_name,
            local_rank,
            is_main_node=is_master_node(),
            ema_model=ema_model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            fine_tune=fine_tune,
        )

    if wandb:
        import wandb

        if is_master_node():
            mode_wandb = None
            wandb.login()
        else:
            mode_wandb = "disabled"

        run = wandb.init(
            # Set the project where this run will be logged
            project="OmniBoone",
            name=save_tag,
            mode=mode_wandb,
            # Track hyperparameters and run metadata
            config={
                "learning_rate": lr,
                "epochs": epoch,
                "batch size": batch,
                "mode": mode,
            },
        )
    else:
        run = None

    loss_class = nn.CrossEntropyLoss(reduction="none")
    loss_gen = nn.MSELoss(reduction="none")

    train_model(
        model,
        train_loader,
        val_loader,
        optimizer,
        lr_scheduler,
        num_epochs=epoch,
        device=device,
        loss_class=loss_class,
        loss_gen=loss_gen,
        output_dir=outdir,
        save_tag=save_tag,
        use_event_loss=use_event_loss,
        iterations_per_epoch=iterations,
        epoch_init=epoch_init,
        loss_init=loss_init,
        use_amp=use_amp,
        run=run,
        ema_model=ema_model,
        clip_grad=clip_grad,
    )

    dist.destroy_process_group()
