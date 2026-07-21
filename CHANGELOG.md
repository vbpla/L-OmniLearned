# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

L-OmniLearned was bootstrapped from the OmniLearned foundation-model codebase
([`ViniciusMikuni/OmniLearned`](https://github.com/ViniciusMikuni/OmniLearned),
arXiv:2510.24066) as a clean starting point for a Lorentz-equivariant version of
the model. All entries below describe how this repository diverges from that
upstream codebase. The model core is now fully Lorentz-equivariant, built on the
[`lgatr`](https://github.com/heidelberg-hepml/lgatr) package: an `LGATrBody`
shared backbone with `LGATrClassifier` / `LGATrGenerator` heads, orchestrated by
`LOmniLearned` and supporting the same three task modes — `classifier`,
`generator`, and `pretrain` — trained with a classification loss and a
flow-matching velocity loss.

### Added (L-GATr adaptation)

- **Equivariant model core** (`network.py`, new dependency `lgatr>=1.4`):
  - `LGATrBody`: non-conditional `LGATr` over dual multivector/scalar streams,
    items ordered [CLS tokens | spurions | particles], explicit mask threading,
    key-only SDPA attention masks (`attn_mask_kwargs`).
  - `LGATrClassifier`: `ConditionalLGATr` — the global tokens (query stream)
    cross-attend to the particles (condition); logits from the flattened token
    scalars + mv grade-0 through the invariant `fc`/`out` readout.
  - `LGATrGenerator`: non-conditional `LGATr` velocity head; class label enters
    as broadcast one-hot scalars at the head only (no pretrain label leakage).
- **`coords.py`**: collider `(eta, phi, log pT, log E)` ↔ 4-momenta
  `(E, px, py, pz)` transforms, the velocity jacobian
  (`velocity_fourmomenta_to_collider`), and `SCALAR_DIMS`.
- **`embedding.py`**: `embed_jets` builds the L-GATr input — `embed_vector`
  4-momenta (`/20` rescale), one-hot pid + `add_info` as invariant scalar
  channels, `cond` and an 8-dim Fourier time embedding broadcast to all items,
  beam/time spurions (`spurion_scale`), zero-multivector CLS tokens with
  one-hot scalar ids — plus `ScalarGroupDropout` (event-level modality dropout
  replacing `NoScaleDropout`).
- **Generation scheme** (matching the L-GATr paper's CFM): trajectories are
  straight in collider space; the network sees 4-momenta only at its input;
  the predicted 4-momentum velocity is jacobian-converted back, with the
  log pT / log E components overwritten by scalar output channels
  (`scalar_dims`).
- **L-GATr-native size presets** (`get_model_parameters`):
  `hidden_mv_channels`/`hidden_s_channels` pairs at 8 heads
  (small 16/32 ≈ 1.8M, medium 32/64 ≈ 9.5M, large 64/128 ≈ 65M params).
- **Test suite** (`tests/`): coordinate round-trips and jacobian
  finite-difference checks, embedding/padding invariants, end-to-end forward
  and sampling smokes, and a float64 boost-equivariance harness
  (`spurion_scale=0`) verifying invariant logits/scalars and covariant vectors
  at ~1e-9.
- **Fixes surfaced by training**: explicit `gloo`/`nccl` backend in
  `ddp_setup`; fine-tune checkpoint filter no longer drops lgatr `linear_out.*`
  weights; classifier readout consumes the head's mv output so DDP sees no
  unused parameters.

### Removed (L-GATr adaptation)

- The PET networks and layers: `PET2`/`PET_body`/`PET_classifier`/
  `PET_generator`, `InputBlock`, `AttBlock`, `TokenAttBlock`, `NoScaleDropout`
  (`layers.py` retains only `DynamicTanh` and `MLP`), the learnable CLS
  `nn.Parameter`, the feature-derived `-1e9` attention masks, and the
  embed-then-add auxiliary-input pathways.
- Hyperparameters without an L-GATr counterpart: `base_dim` (superseded by
  `hidden_mv_channels`/`hidden_s_channels`), `--attn_drop` (lgatr blocks share
  one `dropout_prob`, fed by `mlp_drop`), `no_weight_decay` and the zero-decay
  parameter groups.
- `ARCHITECTURE.md` untracked (described the PET-era architecture; kept as a
  local reference only).

### Changed

- **Project / package renamed** to `lomnilearned`:
  - Distribution name and import package are `lomnilearned`
    (`src/lomnilearned/`); console entry point is `lomnilearned`.
  - `pyproject.toml` rewired into a working `hatchling` build (src layout,
    upstream's `hatch-vcs` dynamic versioning retained) with all
    OmniLearned-specific metadata removed.
  - `train.sh` and all internal imports updated to the new package name.
  - The external NERSC dataset-download URL in `dataloader.py` was left
    unchanged (it points at hosted data, not the package).
- **`README.md`** reduced to a bare title stub (OmniLearned documentation and
  paper citation removed).

### Removed

- **OmniLearned branding / infrastructure**: package metadata, README content,
  and all GitHub Actions workflows (PyPI publish, pytest, ruff).
- **Repository extras**: image assets (`assets/`), documentation site (`docs/`),
  tests (`tests/`), and the dataset-specific shell scripts
  (`camels.sh`, `quijote.sh`, `fine_tune_camels.sh`, `fine_tune_quijote.sh`).
  `train.sh` and `export_ddp.sh` were kept.
- **Task modes** `segmentation`, `ftag`, and `regression`, along with the
  plumbing they exclusively used (`num_gen_classes`, per-particle `data_pid`
  labels, the `data_pid`/`vertex_pid` collate fields, and their loss branches).
  Only `classifier`, `generator`, and `pretrain` remain.
- **High-level (HL) generative pipeline**: the `MLPGEN` model, its training and
  evaluation scripts (`train_hl.py`, `evaluate_hl.py`) and CLI commands, and the
  HL diffusion helpers (`get_ad_eps_hl`, `perturb_hl`, `generate_hl`).
- **Local / interaction feature blocks**: `InteractionBlock` and
  `LocalEmbeddingBlock` were removed from `PET_body`, which now combines input
  embedding with plain padding-masked attention (no KNN local aggregation, no
  physics interaction-matrix attention bias). Their exclusive physics helpers
  (`get_mass`, `get_dr`, `get_kt`, `get_d3`, `get_dot`, `get_dot_diff`,
  `get_swd`) and the `einops` dependency were removed.
  - The associated flags/params were stripped end-to-end (model, CLI, scripts):
    `--interaction`/`use_int`, `--local-interaction`/`local_int`,
    `--interaction-type`/`int_type`, `--num-coord`/`num_coord`, `--K`/`K`, and
    the `PET_body` `num_transf_local` argument.
- **Perturbed-jet auxiliary losses**: the classification loss on the noised jet
  embedding (`y_perturb`) and the CLIP contrastive loss (`CLIPLoss`), together
  with their plumbing (`--use-clip`/`use_clip`, `clip_loss`, the `loss_clip` log
  entry, and the `x_body`/`z_body`/`alpha` model outputs they consumed).
- **Dead code cleanup**:
  - Unused helpers `print_metrics`, `sum_reduce`, `gather_tensors` (utils) and
    the unused `LayerScale` layer.
  - The no-op `--zero-add` flag.
  - The U-Net `skip` connection machinery in `PET_body`, `AttBlock`, and
    `TokenAttBlock` (never enabled).
  - The unreachable `freeze` branch in `get_param_groups` and the unused `mode`
    parameter of `get_loss`.

[Unreleased]: https://github.com/vbpla/L-OmniLearned
