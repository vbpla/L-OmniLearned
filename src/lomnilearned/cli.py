import typer

from lomnilearned.train import run as run_training
from lomnilearned.evaluate import run as run_evaluation
from lomnilearned.dataloader import load_data

app = typer.Typer(
    help="OmniLearned: A unified deep learning approach for particle physics",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)


@app.command()
def train(
    # General Options
    outdir: str = typer.Option(
        "", "--output_dir", "-o", help="Directory to output best model"
    ),
    save_tag: str = typer.Option("", help="Extra tag for checkpoint model"),
    pretrain_tag: str = typer.Option(
        "", help="Tag given to pretrained checkpoint model"
    ),
    dataset: str = typer.Option("top", help="Dataset to load"),
    path: str = typer.Option("/pscratch/sd/v/vmikuni/datasets", help="Dataset path"),
    wandb: bool = typer.Option(False, help="use wandb logging"),
    fine_tune: bool = typer.Option(False, help="Fine tune the model"),
    resuming: bool = typer.Option(False, help="Resume training"),
    # Model Options
    num_feat: int = typer.Option(
        4,
        help="Number of input kinematic features (not considering PID or additional features)",
    ),
    size: str = typer.Option(
        "small", "--size", "-s", help="Model size: small, medium, large or reference"
    ),
    conditional: bool = typer.Option(False, help="Use global conditional features"),
    num_cond: int = typer.Option(3, help="Number of global conditioning features"),
    use_pid: bool = typer.Option(False, help="Use particle ID for training"),
    pid_idx: int = typer.Option(4, help="Index of the PID in the input array"),
    pid_dim: int = typer.Option(9, help="Number of unique PIDs"),
    use_add: bool = typer.Option(
        False, help="Use additional features beyond kinematic information"
    ),
    num_add: int = typer.Option(4, help="Number of additional features"),
    use_event_loss: bool = typer.Option(
        False, help="Use additional classification loss between physics process"
    ),
    num_classes: int = typer.Option(
        2, help="Number of classes in the classification task"
    ),
    mode: str = typer.Option(
        "classifier", help="Task to run: classifier, generator, pretrain"
    ),
    network: str = typer.Option("lgatr", help="Network variant: lgatr or lgatr_slim"),
    time_embed_dim: int = typer.Option(64, help="Fourier time-embedding width (generator/pretrain)"),
    beam_spurion: str = typer.Option(
        "lightlike",
        help="Beam spurion type: lightlike, spacelike, timelike, none, or xyplane "
        "(lgatr only; the bivector the earlier lgatr runs were trained with)",
    ),
    add_time_spurion: bool = typer.Option(True, help="Include the time-direction spurion"),
    beam_mirror: bool = typer.Option(True, help="Include the mirrored (-z) beam spurion"),
    spurion_scale: float = typer.Option(1.0, help="Scale of the symmetry-breaking spurions"),
    momentum_scale: float = typer.Option(1.0, help="Fourmomentum rescale before embedding"),
    rest_frame: bool = typer.Option(
        False, help="Boost particles and spurions into each jet rest frame (float64)"
    ),
    aux_scalars: bool = typer.Option(
        True,
        "--aux-scalars/--no-aux-scalars",
        help="Add tagging-guide's 7 kinematic scalars (log pT, log E, relative to the jet, "
        "dphi, deta, dR) to the particle inputs; --no-aux-scalars for checkpoints trained without",
    ),
    # Training options
    batch: int = typer.Option(64, help="Batch size"),
    iterations: int = typer.Option(-1, help="Number of iterations per pass"),
    epoch: int = typer.Option(10, help="Number of epochs"),
    warmup_epoch: int = typer.Option(0, help="Number of learning rate warmup epochs"),
    use_amp: bool = typer.Option(False, help="Use amp"),
    clip_inputs: bool = typer.Option(
        False, help="Clip input dataset to be within R=0.8 and atl least 500 MeV"
    ),
    # Optimizer
    optim: str = typer.Option("lion", help="optimizer to use"),
    sched: str = typer.Option("cosine", help="lr scheduler to use: cosine, onecycle or wsd"),
    pct_start: float = typer.Option(
        0.1, help="onecycle and wsd: fraction of the training spent warming up"
    ),
    b1: float = typer.Option(0.95, help="Lion b1"),
    b2: float = typer.Option(0.98, help="Lion b2"),
    lr: float = typer.Option(5e-5, help="Learning rate"),
    lr_factor: float = typer.Option(
        1.0, help="Learning rate factor for new layers during fine-tuning"
    ),
    wd: float = typer.Option(0.0, help="Weight decay"),
    nevts: int = typer.Option(-1, help="Maximum number of events to use"),
    # Model
    mlp_drop: float = typer.Option(0.0, help="Dropout for mlp layers"),
    feature_drop: float = typer.Option(0.0, help="Dropout for input features"),
    num_workers: int = typer.Option(16, help="Number of workers for data loading"),
    torch_compile: bool = typer.Option(
        False, "--compile/--no-compile", help="torch.compile the L-GATr blocks (large activation saving)"
    ),
    checkpoint_blocks: bool = typer.Option(
        False, help="Gradient-checkpoint the L-GATr blocks (less memory, ~30%% slower)"
    ),
    clip_grad: float = typer.Option(1.0, help="Gradient-norm clipping threshold"),
    use_local: bool = typer.Option(
        False, "--local/--no-local", help="Add PET's k-nearest-neighbour local embedding block"
    ),
    local_interaction: bool = typer.Option(
        False, help="Add PET's pair features (log m, log dR, log kT) to the local block"
    ),
    k: int = typer.Option(10, "--k", help="Number of neighbours in the local block"),
    stream: bool = typer.Option(
        False, "--stream/--no-stream", help="Read the data in shuffled blocks (weaver-style) instead of jet by jet"
    ),
    fetch_step: float = typer.Option(0.01, help="Fraction of every file read per fetch with --stream"),
):
    run_training(
        outdir,
        save_tag,
        pretrain_tag,
        dataset,
        path,
        wandb,
        fine_tune,
        resuming,
        num_feat,
        size,
        conditional,
        num_cond,
        use_pid,
        pid_idx,
        pid_dim,
        use_add,
        num_add,
        use_event_loss,
        num_classes,
        mode,
        batch,
        iterations,
        epoch,
        warmup_epoch,
        use_amp,
        optim,
        sched,
        b1,
        b2,
        lr,
        lr_factor,
        wd,
        nevts,
        mlp_drop,
        feature_drop,
        num_workers,
        clip_inputs,
        time_embed_dim,
        beam_spurion,
        add_time_spurion,
        beam_mirror,
        spurion_scale,
        momentum_scale,
        network,
        torch_compile,
        checkpoint_blocks,
        clip_grad=clip_grad,
        use_local=use_local,
        rest_frame=rest_frame,
        aux_scalars=aux_scalars,
        pct_start=pct_start,
        local_interaction=local_interaction,
        k=k,
        stream=stream,
        fetch_step=fetch_step,
    )


@app.command()
def evaluate(
    # General Options
    indir: str = typer.Option(
        "", "--input_dir", "-i", help="Directory to input best model"
    ),
    outdir: str = typer.Option(
        "", "--output_dir", "-o", help="Directory to output evaluation results"
    ),
    save_tag: str = typer.Option("", help="Extra tag for checkpoint model"),
    dataset: str = typer.Option("top", help="Dataset to load"),
    path: str = typer.Option("/pscratch/sd/v/vmikuni/datasets", help="Dataset path"),
    # Model Options
    num_feat: int = typer.Option(
        4,
        help="Number of input kinematic features (not considering PID or additional features)",
    ),
    size: str = typer.Option(
        "small", "--size", "-s", help="Model size: small, medium, large or reference"
    ),
    conditional: bool = typer.Option(False, help="Use global conditional features"),
    num_cond: int = typer.Option(3, help="Number of global conditioning features"),
    use_pid: bool = typer.Option(False, help="Use particle ID for training"),
    pid_idx: int = typer.Option(4, help="Index of the PID in the input array"),
    use_add: bool = typer.Option(
        False, help="Use additional features beyond kinematic information"
    ),
    num_add: int = typer.Option(4, help="Number of additional features"),
    use_event_loss: bool = typer.Option(
        False, help="Use additional classification loss between physics process"
    ),
    num_classes: int = typer.Option(
        2, help="Number of classes in the classification task"
    ),
    mode: str = typer.Option(
        "classifier", help="Task to run: classifier, generator, pretrain"
    ),
    network: str = typer.Option("lgatr", help="Network variant: lgatr or lgatr_slim"),
    time_embed_dim: int = typer.Option(64, help="Fourier time-embedding width (generator/pretrain)"),
    beam_spurion: str = typer.Option(
        "lightlike",
        help="Beam spurion type: lightlike, spacelike, timelike, none, or xyplane "
        "(lgatr only; the bivector the earlier lgatr runs were trained with)",
    ),
    add_time_spurion: bool = typer.Option(True, help="Include the time-direction spurion"),
    beam_mirror: bool = typer.Option(True, help="Include the mirrored (-z) beam spurion"),
    spurion_scale: float = typer.Option(1.0, help="Scale of the symmetry-breaking spurions"),
    momentum_scale: float = typer.Option(1.0, help="Fourmomentum rescale before embedding"),
    rest_frame: bool = typer.Option(
        False, help="Boost particles and spurions into each jet rest frame (float64)"
    ),
    aux_scalars: bool = typer.Option(
        True,
        "--aux-scalars/--no-aux-scalars",
        help="Add tagging-guide's 7 kinematic scalars (log pT, log E, relative to the jet, "
        "dphi, deta, dR) to the particle inputs; --no-aux-scalars for checkpoints trained without",
    ),
    # Training options
    batch: int = typer.Option(128, help="Batch size"),
    clip_inputs: bool = typer.Option(
        False, help="Clip input dataset to be within R=0.8 and atl least 500 MeV"
    ),
    num_workers: int = typer.Option(16, help="Number of workers for data loading"),
    torch_compile: bool = typer.Option(
        False, "--compile/--no-compile", help="torch.compile the L-GATr blocks (large activation saving)"
    ),
    checkpoint_blocks: bool = typer.Option(
        False, help="Gradient-checkpoint the L-GATr blocks (less memory, ~30%% slower)"
    ),
    use_local: bool = typer.Option(
        False, "--local/--no-local", help="Add PET's k-nearest-neighbour local embedding block"
    ),
    local_interaction: bool = typer.Option(
        False, help="Add PET's pair features (log m, log dR, log kT) to the local block"
    ),
    k: int = typer.Option(10, "--k", help="Number of neighbours in the local block"),
    stream: bool = typer.Option(
        False, "--stream/--no-stream", help="Read the data in blocks (weaver-style) instead of jet by jet"
    ),
    fetch_step: float = typer.Option(0.01, help="Fraction of every file read per fetch with --stream"),
):
    run_evaluation(
        indir,
        outdir,
        save_tag,
        dataset,
        path,
        num_feat,
        size,
        conditional,
        num_cond,
        use_pid,
        pid_idx,
        use_add,
        num_add,
        use_event_loss,
        num_classes,
        mode,
        batch,
        num_workers,
        clip_inputs,
        time_embed_dim,
        beam_spurion,
        add_time_spurion,
        beam_mirror,
        spurion_scale,
        momentum_scale,
        network,
        torch_compile,
        checkpoint_blocks,
        use_local=use_local,
        rest_frame=rest_frame,
        aux_scalars=aux_scalars,
        local_interaction=local_interaction,
        k=k,
        stream=stream,
        fetch_step=fetch_step,
    )


@app.command()
def dataloader(
    dataset: str = typer.Option(
        "top", "--dataset", "-d", help="Dataset name to download"
    ),
    folder: str = typer.Option(
        "./", "--folder", "-f", help="Folder to save the dataset"
    ),
):
    for tag in ["train", "test", "val"]:
        print(tag)
        load_data(dataset, folder, dataset_type=tag, distributed=False)


if __name__ == "__main__":
    app()
