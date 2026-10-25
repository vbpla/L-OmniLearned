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

- **Equivariant model core** (`network.py`, new dependency `lgatr>=2.0`):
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
  4-momenta (`--momentum-scale` rescale), one-hot pid + `add_info` as invariant scalar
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
- **`lgatr_slim` network variant** (`--network {lgatr, lgatr_slim}`): raw
  Lorentz 4-vector streams instead of 16-component multivectors (~7x fewer
  parameters at the same size preset); lightlike beam spurions by default
  (`xyplane` is a bivector and raises for slim); Minkowski-norm readout
  invariant in the classifier. Includes `_ConditionalLGATrSlim`, a local
  override of `ConditionalLGATrSlim.forward` from lgatr 1.4.3, which drops
  `crossattn_kwargs` so the condition padding mask never reaches the blocks
  (to be reported upstream, along with its missing top-level export).
- **CLI exposure of the embedding/spurion knobs** on both `train` and
  `evaluate`: `--network`, `--time-embed-dim`, `--beam-spurion`
  (`auto` resolves per variant, `none` means time reference only),
  `--add-time-spurion`, `--beam-mirror`, `--spurion-scale`,
  `--momentum-scale`.
- **Explicit validity masks**: derived exactly once per entry point and
  threaded through `perturb`, the coordinate transforms, the body, and
  `network_wrapper`; the transforms and `embed_jets` now require the mask
  (no derive-if-None fallback), and the redundant per-step re-mask in the
  ODE loop was removed.
- **Fine-tune semantics**: the checkpoint filter takes exclusion prefixes —
  `out.` (task readouts) everywhere plus `net.linear_out.` for the generator
  head, so the velocity projection is reinitialized on fine-tune as in PET;
  the boosted-LR new-layer set is `classifier.out`, `generator`, and
  `body.net.linear_in` (the input layer whose scalar matrices cross-mode
  fine-tunes reinitialize by shape mismatch).
- **Fixes surfaced by training**: explicit `gloo`/`nccl` backend and a
  dynamically chosen single-process `MASTER_PORT` in `ddp_setup` (back-to-back
  CLI runs hit EADDRINUSE on the hardcoded port); `evaluate` forwards the
  per-rank device into `generate` (previously defaulted to `"cuda"`);
  fine-tune checkpoint filter no longer drops lgatr `linear_out.*` weights;
  classifier readout consumes the head's mv output so DDP sees no unused
  parameters.
- **`--compile` / `--checkpoint-blocks`** (train/evaluate): lgatr's
  `compile` (torch.compile of the blocks) and `checkpoint_blocks` (gradient
  checkpointing, less memory at ~30% more time) are threaded through the body
  and both heads.
- **`reference` model size** matching the L-GATr paper's tagger (arXiv:2411.00446,
  Table 9): 12 body blocks, 16 mv / 32 s channels, 8 heads with `attn_ratio=2`
  and `head_scale`, block MLP ratio 2, one global token, and no head stack —
  `num_transformers_head=0` makes `LGATrClassifier` a linear readout of the
  body's token invariants (classifier mode only). `attn_ratio`, `head_scale`
  and `block_mlp_ratio` are new model options (defaults keep the existing sizes
  unchanged). `attn_ratio` and `block_mlp_ratio` also reach the `lgatr_slim`
  body and heads (an unset `block_mlp_ratio` keeps LGATrSlim's own default of
  2); `head_scale` is full `lgatr` only, since lgatr's slim attention has no
  per-head scale.
- **`--clip-grad`** (train): gradient-norm threshold, previously fixed at 1.0.
- **Condition and time tokens** (`embedding.py`, `network.py`): as in PET, the
  jet-level conditions (`cond_embed` MLP) and the diffusion time (`MPFourier` +
  `time_embed` MLP) are embedded to `hidden_s_channels` and each enter as their
  own item — zero multivector, embedding in a dedicated scalar block — instead
  of being broadcast as raw channels onto every particle. Items are ordered
  [CLS tokens | condition tokens | spurions | particles] and `roles` gains a
  `"conditions"` count. The `--time-embed-dim` CLI default (train and
  evaluate) rises from 8 to 64 Fourier features. Checkpoints of conditional or
  generator/pretrain models from before this change no longer load (the body
  input width changed).
- **Physical, per-dataset base density** (`diffusion.py`): upstream's
  `get_eps(x, mask, dataset)` structure is restored — the dataset name reaches
  `perturb` and `generate` (`LOmniLearned(dataset=...)`, `self.dataset`) —
  replacing the hardcoded LHCO Gaussian that was used for every dataset.
  `BASE_STATS` holds upstream's `get_ad_eps` ("lhco") and `get_jetnet_eps`
  ("jetnet") moments; other datasets fall back to upstream's N(0, 1). All
  sampling goes through `get_physical_eps`: Gaussian (deta, dphi, log pT) and
  log E = log pT + d with d >= 0 half-normal, so noise states and every
  straight path to the data keep E >= pT. Before, ~43% of noise particles had
  E < pT, which `collider_to_fourmomenta` clamps, hiding their log E from the
  network. `base_name` fixes upstream's exact-name match, under which
  `jetnet150`/`jetnet30` never reached the JetNet moments.
- **PET local embedding block through an L-GATr-slim, optional** (`layers.py`,
  `network.py`): PET's `LocalEmbeddingBlock` keeps its neighbourhoods and
  features but replaces its MLP and `AttBlock`s with a small L-GATr-slim. Each
  particle's K nearest neighbours are chosen by distance in (deta, dphi), as in
  PET's jet runs (upstream's `--num-coord` is 2 for every jet dataset and only
  3 for its 3D cosmology/MicroBooNE point clouds, so it is fixed here). The
  neighbourhood network gets PET's features as scalars — centre-minus-neighbour
  differences of (deta, dphi, log pT, log E), plus log m, log dR and log kT
  (restored `get_mass`, `get_dr`, `get_kt`) with `--local-interaction` (off by
  default, as in upstream's CLI and its `pretrain_s/m/l` runs) — and the
  centre, neighbour and jet momenta as vectors. Averaging over the neighbours
  gives per-particle scalars (an extra scalar input group, dropped with
  `--feature-drop` like PET's `local_drop`) and 4-vectors (extra body input
  channels, embedded as multivectors for the full L-GATr). PET's features are
  lab-frame quantities, so with the block on the model respects only rotations
  about the beam: the full-Lorentz equivariance tests run without it, and new
  tests check the beam-rotation symmetry and that the scalar inputs equal an
  independent re-implementation of PET's. Upstream enables its block through
  the presets only; here `--local/--no-local` toggles it (default off), with
  `--local-interaction` and `--k`. The block's depth follows
  `num_transformers_head`, its widths are a quarter of the body's vector and
  half its scalar channels, and it honours `--compile` and
  `--checkpoint-blocks`.
- **`--stream`** (train, evaluate; `StreamingHEPDataset` in `dataloader.py`):
  reads the data the way weaver's `SimpleIterDataset` does with
  `fetch_by_files=False`, as in the L-GATr JetClass code, instead of jet by
  jet. Each (rank, worker) shard owns a fractional range of every file; every
  fetch loads one `--fetch-step` step (at least 100 jets) of that range from
  every file, in a random order per file and pass, so each fetch holds every
  file, and class, in equal shares. A fetch is shuffled in memory and served
  as batches while the next one loads in the background. Every jet is served
  once per pass, and batches equal `HEPDataset` + `collate_point_cloud`,
  zero padding included. It needs no `file_index.npy` and does not support
  `--nevts`. Off by default.
- **`--rest-frame`** (train, evaluate; `embed_jets`): boosts the particles,
  the local block's 4-vectors and the spurions together into each jet's rest
  frame, in float64, as tagging-guide's `canonicalize: rest`; the generator
  head boosts its velocity back to the lab frame. The boost is a Lorentz
  transformation of every input, so it only changes numerical precision; it
  needs vector spurions (not `xyplane`). Off by default.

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
- The unused `logsnr` computation and `shift` parameter in `diffusion.py`
  (`get_logsnr_alpha_sigma` → `get_alpha_sigma`).
- `ARCHITECTURE.md` untracked (described the PET-era architecture; kept as a
  local reference only).

### Changed

- **Migrated to `lgatr` 2.0** (`network.py`, `pyproject.toml`): dependency bumped
  to `lgatr>=2.0`; `ConditionalLGATrSlim` imported from the top level and the
  local `_ConditionalLGATrSlim` forward patch removed (the 1.4.3
  `crossattn_kwargs` bug is fixed upstream); conditional-network kwargs renamed
  (`condition_*_channels` → `*_channels_cond`, `scalars_condition` →
  `scalars_cond`); dropped the direct `einops` requirement (only lgatr 1.x
  needed it). Note the upstream 2.0 default changes: slim nets use
  `nonlinearity_v="sigmoid"`, norms gain elementwise-affine parameters (pre-2.0
  checkpoints no longer load strictly), and `sparse_gp=True`.
- **Coordinate maps reworked to jet-frame collider ↔ lab-frame 4-momenta**
  (`coords.py`): the stored features are treated as jet-centered
  `(deta, dphi, log pT, log E_lab)`. `collider_to_fourmomenta` reconstructs
  lab-frame massless 4-momenta — `|eta_lab| = arccosh(E/pT)` with the signed
  jet pseudorapidity recovered per jet and an unstored jet azimuth drawn
  uniformly at random — and `fourmomenta_to_collider` is its full inverse using
  the masked 4-momentum sum as the jet axis (the random azimuth cancels). Both
  maps now require `(batch, n_part, 4)`. The generation workflow (`network.py`
  forward, `diffusion.py` ODE steps) keeps its state in jet-frame collider
  coordinates and applies the reconstruction at every state → momenta
  conversion; `velocity_fourmomenta_to_collider` is unchanged and treats the
  per-jet axis as fixed. Tests updated to the new contract with
  self-consistent (massless, jet-clustered) fixtures.
- **Angular periodicity safeguard in the CFM** (`diffusion.py`, matching the
  reference eventgen `PhiCoordinates.get_trajectory`): the target velocity's
  dphi component follows the shortest angular path (`ensure_angle` wrap of
  `eps - x`), the training interpolant and the final generated sample are
  wrapped to `[-pi, pi)`. Intermediate ODE states stay unwrapped — the network
  input is 2pi-periodic in dphi by construction.
- **Full validation and continuous training passes** (`train.py`): every epoch
  validates on the whole validation set; upstream ran as many validation
  batches as `--iterations`, looping a small set or sampling part of a large
  one. Training draws from a single iterator for the whole run (`cycle`), so
  epochs shorter than a pass continue where the previous one stopped and every
  jet is seen once per pass, reshuffled each pass; before, each epoch started a
  fresh shuffled iterator and per-jet counts varied.
- **tagging-guide L-GATr-slim conventions**: 4-momenta enter in GeV
  (`--momentum-scale` default 1, was 20; models trained before need
  `--momentum-scale 20`), biases, norm gains and other 1D parameters are
  excluded from weight decay, and float32 matmuls run at `"highest"`
  precision (no TF32).
- **Lightlike beam spurions by default for both networks**: `--beam-spurion`
  defaults to `lightlike` for `lgatr` too (it was `auto`, which meant `xyplane`
  for `lgatr`); `auto` is gone and unknown values raise. `xyplane` stays
  available, and the `lgatr` models trained before need `--beam-spurion
  xyplane`.
- **Single-stream classifier readout, as tagging-guide's taggers**: `lgatr_slim`
  logits come from the token scalars alone (no vector-norm invariants), `lgatr`
  logits from the grade-0 parts of the token multivectors alone (no scalar
  outputs). The `lgatr_slim` head outputs no vectors and the `lgatr` head no
  scalars, but `hidden_s_channels` multivectors (was 1, kept only so DDP saw its
  parameters used); a headless classifier's body drops the unread stream too.
  lgatr freezes the slim last-block weights that then get no gradient.
  Classifier checkpoints trained before no longer load.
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
