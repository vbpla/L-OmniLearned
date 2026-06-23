# Implementation Plan: Equivariant (L-GATr) L-OmniLearned

Reference plan for replacing the PET backbone/heads with Lorentz-equivariant
L-GATr networks. **Status: planning only — no code written yet.**

Sources (local):
- `~/lgatr` — the L-GATr networks (Stage 1 source).
- `~/lorentz-gatr-pretrain-new` — head/CFM tooling and wrappers (Stage 2 & 3
  source; this is the L-GATr paper's experiment repo).

---

## 0. Key facts about the source packages

### `lgatr` — the networks

- `LGATr` (full): dual-stream transformer over **multivectors**
  `(…, items, mv_channels, 16)` + **scalars** `(…, items, s_channels)`.
  `forward(multivectors, scalars=None, **attn_kwargs) -> (mv_out, s_out)`.
- `LGATrSlim` (slim): same idea on **Lorentz 4-vectors**
  `(…, items, v_channels, 4)` + scalars. Cheaper; same `(v_out, s_out)` contract.
- `ConditionalLGATr`: adds geometric cross-attention to a condition stream
  (conditional generation).
- Interface: `embed_vector`/`extract_vector`, `embed_scalar`/`extract_scalar`,
  `embed_pseudoscalar`, `embed_axialvector`, `get_spurions`/`get_num_spurions`.
- Configs: `SelfAttentionConfig`, `CrossAttentionConfig`, `MLPConfig`.

### `lorentz-gatr-pretrain-new` — the wrappers/tools

> ⚠️ These wrappers are written against the repo's **embedded `gatr/`** package
> (older API, **sparse** `torch_geometric` `ptr`/`batch` layout + `xformers`
> `BlockDiagonalMask`, `get_spurion` singular). The standalone `lgatr` package
> we depend on uses the **newer API** (dense `(…, items, …)` tensors,
> `get_spurions` plural, config dataclasses). **We reuse the logic/patterns and
> re-target them to the `lgatr` API and to OmniLearned's dense `[B, N, F]`
> convention.** Treat them as reference implementations, not drop-in code.

**The wrappers do real token/batch bookkeeping — this is the part to port:**

- `experiments/tagging/embedding.py :: embed_tagging_data_into_ga`
  - 4-momenta `(E, px, py, pz)` → `embed_vector` → multivector channel.
  - optional scalar features (e.g. appends `pt`) → scalar channels.
  - **spurions** (`get_spurion(beam_reference, add_time_reference, two_beams)`)
    inserted either as extra **tokens** (`beam_token`) or extra **mv channels**.
  - **global tokens** (see below) prepended per jet.
  - returns `{"mv", "s", "is_global", "batch"}`.
- `experiments/tagging/wrappers.py :: TaggingGATrWrapper`
  - runs the net with an attention mask, then `extract_from_ga`:
    `extract_scalar(mv_out)` → logits read **at `is_global` positions**, or a
    mask-aware **mean aggregation** over constituents.
- `experiments/eventgen/wrappers.py :: GATrCFM` + `eventgen/cfm.py ::
  EventCFM/CFM`
  - `embed_into_ga`: 4-momenta → `embed_vector` (mv); type/process one-hot +
    Fourier time embedding → scalars; spurions appended.
  - `extract_from_ga`: `extract_vector(mv_out)` → per-particle velocity; scalar
    outputs available separately.
  - `scalar_dims` trick: overwrite the equivariantly-predicted velocity for
    log-transformed components (e.g. `m`, `pT`) with **scalar-channel** outputs
    to avoid large Jacobians.
  - CFM machinery: base distribution, coordinate transforms, `batch_loss`,
    `sample` (odeint), `log_prob`.

### `global_token` ≡ CLS token (confirmed)

`include_global_token` / `num_global_tokens` prepends N global tokens per jet:

- **multivector** is a **fixed equivariant reference** — a unit time vector
  (`mv[is_global, 0, 1] = 1`), **not** a free learnable parameter (a learnable
  multivector would break Lorentz equivariance).
- **identity/learnability** is carried by a **one-hot scalar channel** per global
  token (so `in_s_channels += num_global_tokens`); the network learns its
  behavior through attention + that scalar id.
- after the net, the classifier reads the **scalar (grade-0) output at the
  global-token positions** → logits.

**Consequence for us:** OmniLearned's multi-CLS design (`num_tokens`, a learnable
`nn.Parameter` read out by `TokenAttBlock` + concat + MLP) maps onto
`num_global_tokens`. The mapping is conceptual, not literal: in the equivariant
version the "CLS token" is a fixed reference multivector + learnable scalar id,
and the readout is an invariant-scalar extraction (optionally per-class tokens as
in the JetClass setup, or one token + MLP).

### Convention mismatches to bridge once

| Aspect        | OmniLearned (here)              | L-GATr wrappers (pretrain-new)        |
| ------------- | ------------------------------- | ------------------------------------- |
| Batching      | dense `[B, N, F]` + bool mask   | sparse flat list + `ptr`/`batch`      |
| Attention mask| derived from `X[:,:,2]!=0`      | `xformers` `BlockDiagonalMask`        |
| Particle repr | `(eta, phi, log pT, log E)`     | 4-momenta `(E, px, py, pz)`           |
| CLS/global    | learnable `nn.Parameter` tokens | fixed-ref mv + one-hot scalar id      |
| Spurions      | none                            | required (beam + time reference)      |

Good news: OmniLearned's `PET_body` **already prepends tokens densely**
(`x = torch.cat([token, x], 1)` for CLS/cond/time). Porting spurion + global-token
insertion to the **dense** convention is therefore straightforward (cat along the
items axis) and avoids adopting the sparse `ptr`/`xformers` stack.

---

## Stage 0 — Groundwork (prerequisite)

1. Add `lgatr` as a dependency (`pyproject.toml`); decide editable-install vs
   vendoring; reconcile torch/`xformers` pins.
2. **Network-selection config**: `--network {pet, lgatr, lgatr_slim}` (default
   `pet`), threaded `cli → run → model factory`. Keep `PET2` fully working; the
   equivariant path is additive.
3. **Coordinate adapter**: `(eta, phi, log pT, log E) ↔ (E, px, py, pz)` both
   directions; preserve the validity-mask column and confirm log conventions.
4. **Masking bridge**: confirm how `lgatr`'s attention consumes a mask and build
   it from the existing boolean mask. Resolve with a tiny standalone test
   **before** building on top — historically the highest-risk integration point,
   but see the `tagger-quantization` reference below: a materialized `torch`
   mask passed as `attn_mask` works through standard SDPA, so **xformers is not
   required**.
5. **Equivariance unit test** harness: boost inputs, assert classifier logits are
   invariant and generator velocities transform correctly. Reuse across stages.

---

## Stage 1 — Swap the PET backbone for L-GATr (full / slim)

**Goal:** a new equivariant body honoring the *same call contract* as `PET_body`
so `PET2` orchestration and the training loop stay intact.

1. New `LGATrBody` (e.g. `network_equivariant.py`) with signature
   `forward(x, cond, pid, add_info, time)`, returning the dual stream
   `(mv, s)` **with explicit `[B, N(+tokens), …]` dims** plus the token-role
   bookkeeping (which items are spurions / global tokens / real particles).
2. **Input embedding** (port `embed_tagging_data_into_ga` to dense + `lgatr` API):
   - 4-momenta → `embed_vector` (full: 16-dim mv channel; slim: 4-vec channel).
   - `pid` / `add_info` / `cond` → scalar channels (and/or condition stream).
   - diffusion `time` → Fourier scalars (generator/pretrain only).
   - **spurions** via `get_spurions(...)`; **global tokens** prepended.
3. **Variant switch**: factory builds `LGATr(...)` or `LGATrSlim(...)`; hide the
   full-vs-slim embed/extract differences (16-dim mv vs 4-vec) behind one
   interface so Stages 2–3 don't branch on variant.
4. Map size presets (`get_model_parameters` small/medium/large) → L-GATr hypers
   (`num_blocks`, `hidden_mv/v_channels`, `hidden_s_channels`, `num_heads`,
   `mlp_ratio`); expose `checkpoint_blocks`.
5. `PET2` holds `self.body = LGATrBody(...)` when `network != pet`.

**Stage 1 issues:**
- Heads still expect dense `[B, N, dim]`; Stage 1 won't run end-to-end until a
  head extraction exists — ship a thin `extract_scalar` shim so smoke tests pass.
- Track spurion/global-token indices so downstream extraction excludes them.
- Dense mask through L-GATr attention (Stage 0.4).

---

## Stage 2 — Adapt the classification task

**Goal:** class logits as Lorentz **scalars**, via the global-token readout.

1. Replace `PET_classifier` (TokenAttBlock + flatten-CLS) with the **global-token
   pattern**: prepend `num_global_tokens` global tokens at input (Stage 1.2);
   after the net, `extract_scalar(mv_out)` (and/or `s_out`) **at the global-token
   positions** → logits. Map OmniLearned `num_tokens` → `num_global_tokens`.
2. Provide **mean aggregation** as the alternative readout (mask-aware; excludes
   padded constituents *and* spurions), behind a flag.
3. Final invariant MLP scalar → `num_classes` logits. Decide per-class global
   tokens (JetClass style) vs single token + MLP.
4. **Loss path unchanged**: `get_loss`/`get_class_loss` already consume `y_pred`
   and handle the pretraining 200/10 event-label split — keep `y_pred` shape and
   no loss edits are needed.

**Stage 2 issues:**
- `use_event_loss` needs the full ≥210-logit width from the invariant head.
- Aggregation/readout must exclude padded constituents and spurions.
- Verify scalar output scale/normalization before the logit MLP.

---

## Stage 3 — Adapt the generation task

**Goal:** per-particle **velocity** for flow matching as a Lorentz **vector**.

1. Replace `PET_generator` with the **`GATrCFM` extraction**: `extract_vector(mv_out)`
   → per-particle 4-velocity; keep `s_out` for scalar-channel components.
2. **CFM substrate (design fork):**
   - **Option A (minimal, recommended first):** keep OmniLearned's flow-matching
     loop (`diffusion.perturb`/`generate`, target `v = ε − x`, midpoint odeint);
     only swap velocity *production* to L-GATr extraction. Reuses the existing
     `get_loss` diffusion branch.
   - **Option B (faithful):** port `EventCFM`/`CFM` (coordinate system,
     base distribution + rejection sampling, `batch_loss`, `sample`, `log_prob`).
3. **Port the `scalar_dims` trick** in both options: overwrite log-transformed
   velocity components (`m`, `pT`) with scalar-channel outputs; the body's scalar
   head must emit matching components.
4. **Conditional generation**: map OmniLearned's label + `cond` (incl. the
   multiplicity that sets how many particles to generate) onto scalar tokens or
   `ConditionalLGATr`'s condition stream; preserve multiplicity-driven masking in
   `diffusion.generate` (`cond[:, multiplicity_idx]`).
5. Spurions + **time reference are mandatory** (equivariant generation on the
   non-compact Lorentz group is impossible without symmetry breaking).

**Stage 3 issues:**
- **Base noise**: `get_ad_eps` uses fixed per-feature means/stds in
  `(eta,phi,logpT,logE)` space; re-fit in the chosen L-GATr coordinate system.
- Coordinate/Jacobian handling (the reason `scalar_dims` exists), esp. Option B.
- ODE sampler wiring: `generate`/`network_wrapper` must thread spurions, scalar
  embedding, and the coordinate adapter consistently with training.
- `evaluate.py` writers assume `(eta,phi,logpT,logE)` outputs — update the
  back-transform.

---

## Cross-cutting issues (preliminary)

1. **API port (biggest effort):** re-implement the pretrain-new wrappers against
   the `lgatr` API + dense convention; not copy-paste.
2. **Dense vs sparse / masks:** pick dense (matches OmniLearned, reuses the
   existing token-prepend pattern) and bridge once (Stage 0.4).
3. **Coordinates:** features ↔ 4-momenta consistent across body, loss, sampler,
   eval writer.
4. **Checkpoint/param-groups:** `save_checkpoint`/`restore_checkpoint` and
   `get_param_groups` key off `body`/`classifier_head`/`generator_head` and
   submodule name prefixes (`body.embed`, `body.cond`, …). New L-GATr submodule
   names break the fine-tune "new layer" LR grouping and partial-load filters —
   update those name lists.
5. **Performance:** full L-GATr (16-dim mv) is heavy; prefer `LGATrSlim` +
   `checkpoint_blocks`; dense padding may waste compute vs sparse.
6. **Dependencies:** `lgatr` may pull `xformers`/specific torch — reconcile pins.
7. **Equivariance tests** at every stage (Stage 0.5).

---

## Reference implementation: `~/tagger-quantization` (direct `lgatr`, xformers-optional)

A tagging codebase that drives the **new `lgatr` package directly**
(`from lgatr import embed_vector, extract_scalar`; `self.net(mv, s, **mask_kwarg)`)
with the attention backend decoupled from xformers. The clean reference classes
are `LGATrWrapper` / `LGATrSlimWrapper` in `experiments/tagging/wrappers.py`
(used with `framesnet=IdentityFrames`, i.e. no LLoCa frames machinery). Concrete
decisions we can lift:

- **Masking bridge — resolves Stage 0.4.**
  `experiments/misc.py::get_attention_mask(batch, attention_backend, dtype)`
  returns a **kwargs dict** spliced into `net(mv, s, **kwargs)`, with a backend
  switch: `xformers` (`attn_bias`), `flash` (`cu_seqlens`), `flex` (`block_mask`),
  and — crucially — a **CPU fallback that materializes a plain `torch.tensor`
  mask passed as `attn_mask`** (standard `scaled_dot_product_attention`). So
  **lgatr does not need xformers**; we can build/materialize our own mask.
- **Batching choice.** They keep a **flat token list + block-diagonal attention
  mask** (sparse `ptr`/`batch`, then `unsqueeze(0)` a single batch dim), not dense
  `[B, N]` padding. This is a third option for our dense-vs-sparse decision and
  avoids padding waste; the mask abstraction is what makes it backend-portable.
- **Global token ≡ CLS — confirmed on the new API.** When not mean-aggregating,
  prepend **one** global token per jet: a fixed reference fourmomentum (here set
  to **zero**, then `embed_vector`) + a **one-hot scalar id** (`in_s_channels += 1`).
  Read logits as `extract_scalar(mv_out)[..., 0]` at the `is_global` positions,
  with `MeanAggregation` as the alternative.
- **Classification head wiring — Stage 2.**
  - full `LGATr`: `out_mv_channels = num_classes`; logits = grade-0 of the output
    multivectors (`extract_scalar`).
  - slim `LGATrSlim`: `out_s_channels = num_classes`; logits = the **scalar output
    stream directly** (no multivector extraction).
- **Variant switch — Stage 1.** Parallel `LGATrWrapper` / `LGATrSlimWrapper` over a
  shared embedding confirm the full/slim split is clean on the new package.
- **Input normalization — Stage 0.3.** Rescale fourmomenta (`/20`, the L-GATr
  paper's ~20 GeV scale) **excluding spurions**.
- **Hyperparameter reference** (`config/model/tag_lgatr.yaml`): `in_mv_channels=1`,
  `hidden_mv_channels=16`, `hidden_s_channels=32`, `num_blocks=12`, attention
  `num_heads=8, multi_query=false, increase_hidden_channels=2, head_scale=true`,
  mlp `activation=gelu, increase_hidden_channels=2` — a starting point for the
  Stage 1.4 size-preset mapping.

**Net effect:** this repo is a direct template for **Stage 0.4 (masking)**, the
**Stage 1 variant switch**, and the **Stage 2 classification head** — all against
the exact `lgatr` API we target, and demonstrating xformers is optional. It does
not cover generation (Stage 3), so the `lorentz-gatr-pretrain-new` `GATrCFM`
remains the reference there.

---

## Suggested sequencing

Stage 0 → Stage 1 (with scalar-extraction shim) → Stage 2 (real classification;
validate on a small from-scratch tagging run) → Stage 3 Option A (equivariant
generator) → optional Stage 3 Option B (full CFM port). Each stage ends with a
smoke test + the equivariance unit test.
