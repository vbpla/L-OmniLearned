# Architecture & Navigation Guide

A reading guide to the `lomnilearned` codebase: what each module does, the order
to read them in, and how the pieces connect. Line numbers are pointers and may
drift as the code evolves — use the symbol names as the source of truth.

> The package is small (~2.5k lines under `src/lomnilearned/`). Everything is
> driven by a single CLI with three commands: `train`, `evaluate`, `dataloader`.

## The 30-second mental model

```
CLI (cli.py)  →  run() (train.py / evaluate.py)  →  builds 3 things:
                   1. model = PET2          (network.py)
                   2. data  = load_data     (dataloader.py)
                   3. loop  = train_model   (train.py)
                            └─ get_loss      (utils.py)
                               └─ perturb / generate (diffusion.py)

PET2 = PET_body (backbone) + PET_classifier head + PET_generator head
       all built from primitives in layers.py
```

The model supports three task **modes**, which gate almost all branching:

| Mode         | Classifier head | Generator head | Objective                         |
| ------------ | --------------- | -------------- | --------------------------------- |
| `classifier` | yes             | no             | classification cross-entropy      |
| `generator`  | no              | yes            | diffusion (flow-matching) velocity |
| `pretrain`   | yes             | yes            | both, jointly                     |

## Call graph

```
lomnilearned train ...
└─ cli.train (cli.py)
   └─ train.run (train.py)
      ├─ PET2(...)            # network.py  — the model
      ├─ load_data(...)       # dataloader.py — train/val loaders
      ├─ get_param_groups / Lion / cosine schedule   # utils.py / libs
      ├─ DDP wrap + shadow_copy (EMA)                 # utils.py
      ├─ restore_checkpoint(...)  (if resume/fine-tune)  # utils.py
      └─ train_model(...)     # train.py — epoch loop
         ├─ train_step / val_step   # per-batch
         │  ├─ model(X, y, ...)  → PET2.forward
         │  └─ get_loss(...)      # utils.py
         │     └─ (pretrain/generator) perturb(...)   # diffusion.py
         └─ save_checkpoint(...) on best val          # utils.py

lomnilearned evaluate ...
└─ cli.evaluate → evaluate.run (evaluate.py)
   ├─ PET2(...) + restore_checkpoint(...)
   └─ test_step(...)
      ├─ classifier mode → model(...).["y_pred"]      → .npz
      └─ generator  mode → generate(...)              → .h5
                           └─ network_wrapper → body → generator head  # diffusion.py
```

## Recommended reading order

### Tier 1 — the spine

1. **`cli.py`** — start here. Pure argument plumbing: each flag is a
   `typer.Option`, forwarded to `train.run()` / `evaluate.run()`. The option list
   is the full set of knobs. Skim it.
2. **`network.py`** — the heart of the model. Read in this order:
   - `PET2` (class) and especially **`PET2.forward`** — the clearest summary of
     the whole model: sample a diffusion time, run the body on clean and/or
     noised inputs, route to the heads, return `{y_pred, z_pred, v, v_weight}`.
   - `PET_body` — the backbone: `InputBlock` embed → add optional
     PID / conditional / time tokens → prepend learnable CLS tokens → `AttBlock`
     transformer stack → norm. **This is the main surface for the equivariant
     rewrite.**
   - `PET_classifier` and `PET_generator` — the two task heads.
3. **`layers.py`** — the primitives the body and heads are built from:
   `InputBlock`, `MLP`, `AttBlock` (standard transformer block), `TokenAttBlock`
   (CLS-token cross-attention, used by the classifier), `DynamicTanh` (the norm),
   `NoScaleDropout`.

### Tier 2 — training & data

4. **`train.py`** — `run()` wires everything (model → loaders → optimizer/
   scheduler → DDP → EMA → optional checkpoint restore → `train_model`).
   `train_model` is the epoch loop; `train_step` / `val_step` call
   `model(...)` then `get_loss(...)`.
5. **`utils.py` → `get_loss`** — the objective in one function: classification
   cross-entropy on `y_pred` plus the diffusion velocity MSE on `z_pred`.
   `get_class_loss` holds the pretraining 200/10 event-label split.
6. **`dataloader.py`** — `HEPDataset.__getitem__` shows the exact input layout
   (`X` particle features, `y` label, optional `cond` / `pid` / `add_info`).
   `collate_point_cloud` and `load_data` handle batching, masking, and dataset
   download.

### Tier 3 — read when needed

7. **`diffusion.py`** — only for `generator` / `pretrain`. `perturb` builds the
   flow-matching target `v = ε − x`; `generate` is the ODE sampler used at eval;
   `MPFourier` is the time embedding.
8. **`evaluate.py`** — inference mirror of `train.py`: `test_step` runs the
   classifier (→ `.npz`) or the generator sampler (→ `.h5`).
9. **`utils.py` (rest)** — `save_checkpoint` / `restore_checkpoint`,
   `get_param_groups` (weight-decay + fine-tune LR groups), `ddp_setup`.

## Two conventions that recur everywhere

- **Validity mask**: a particle is real iff `X[:, :, 2] != 0` (feature index 2 =
  log pT). You'll see `mask = x[:, :, 2:3] != 0` and the derived `attn_mask`
  throughout `network.py` / `layers.py`.
- **Mode gating**: `self.mode ∈ {classifier, generator, pretrain}` decides which
  heads exist (`PET2.__init__`) and which branches run (`PET2.forward`).

## Module map

| File            | Role                                                                 |
| --------------- | -------------------------------------------------------------------- |
| `cli.py`        | Typer CLI: `train`, `evaluate`, `dataloader` commands                |
| `network.py`    | `PET2` + `PET_body` backbone + classifier / generator heads          |
| `layers.py`     | Attention / MLP / embedding / norm building blocks                   |
| `diffusion.py`  | Flow-matching perturb (train) and ODE generate (sample); time embed  |
| `train.py`      | Training loop, optimizer/scheduler, DDP, EMA, checkpointing          |
| `evaluate.py`   | Inference: classifier scores (`.npz`) or generated jets (`.h5`)      |
| `dataloader.py` | HDF5 point-cloud dataset, collate/masking, dataset download          |
| `utils.py`      | Losses, checkpoint save/restore, param groups, DDP setup             |

## Where to start for the equivariant version

`PET_body` and the `AttBlock` / `InputBlock` primitives in `layers.py` are the
surfaces to swap. The body's contract is simple — take
`(x, cond, pid, add_info, time)` and return a `[B, N, dim]` masked sequence — so
a Lorentz-equivariant embedding + attention can be introduced behind that same
interface without touching `PET2`, the heads, the losses, or the training loop.
