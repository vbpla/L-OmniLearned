# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

L-OmniLearned was bootstrapped from the OmniLearned foundation-model codebase
([`ViniciusMikuni/OmniLearned`](https://github.com/ViniciusMikuni/OmniLearned),
arXiv:2510.24066) as a clean starting point for a Lorentz-equivariant version of
the model. All entries below describe how this repository diverges from that
upstream codebase. The model core is now a PET body (input embedding + plain
multi-head self-attention transformer blocks) with classifier and generator
heads, supporting three task modes — `classifier`, `generator`, and `pretrain` —
trained with a classification loss and a diffusion (flow-matching) velocity loss.

### Changed

- **Project / package renamed** to `lomnilearned`:
  - Distribution name and import package are `lomnilearned`
    (`src/lomnilearned/`); console entry point is `lomnilearned`.
  - `pyproject.toml` rewired into a working `hatchling` build (static version,
    src layout) with all OmniLearned-specific metadata removed.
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
