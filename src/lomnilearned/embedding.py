import torch
import torch.nn as nn
import torch.nn.functional as F

from lgatr import embed_vector, extract_vector, get_spurions

# fourmomenta are O(20 GeV); rescale so multivector inputs are O(1)
# (the L-GATr paper's convention); spurions are added after the rescale
MOMENTUM_SCALE = 20.0


class ScalarGroupDropout(nn.Module):
    # Modality dropout without rescaling, one draw per event
    def __init__(self, rate):
        super().__init__()
        self.rate = rate

    def forward(self, groups):
        if not self.training or self.rate == 0:
            return groups
        out = []
        for g in groups:
            keep_shape = (g.shape[0],) + (1,) * (g.ndim - 1)
            keep = torch.empty(keep_shape, device=g.device).bernoulli_(1 - self.rate)
            out.append(g * keep)
        return out


def one_hot_pid(pid, pid_dim):
    # index 0 is the padding pid and maps to the zero vector (padding_idx analogue)
    onehot = F.one_hot(pid.long(), pid_dim).to(torch.get_default_dtype())
    return onehot * (pid != 0).unsqueeze(-1)


def add_spurions(
    mv,
    s,
    mask,
    beam_spurion="xyplane",
    add_time_spurion=True,
    beam_mirror=True,
    spurion_scale=1.0,
    slim=False,
):
    # prepend the symmetry-breaking reference multivectors as extra items,
    # with zero scalar channels and always-valid mask
    if slim and beam_spurion == "xyplane":
        raise ValueError(
            "beam_spurion 'xyplane' is a bivector and cannot be represented "
            "in lgatr_slim; use lightlike, spacelike, timelike, or none"
        )
    batch, _, channels, mv_dim = mv.shape
    spurions = (
        get_spurions(
            beam_spurion=beam_spurion,
            add_time_spurion=add_time_spurion,
            beam_mirror=beam_mirror,
            device=mv.device,
            dtype=mv.dtype,
        )
        * spurion_scale
    )
    if slim:
        spurions = extract_vector(spurions)
    num_spurions = spurions.shape[0]
    spurions = spurions.view(1, num_spurions, 1, mv_dim).expand(
        batch, num_spurions, channels, mv_dim
    )
    mv = torch.cat([spurions, mv], dim=1)
    s = torch.cat([s.new_zeros(batch, num_spurions, s.shape[-1]), s], dim=1)
    mask = torch.cat(
        [mask.new_ones(batch, num_spurions, 1), mask], dim=1
    )
    return mv, s, mask, num_spurions


def add_condition_tokens(mv, s, mask, embeddings):
    # prepend one item per per-event embedding (B, E_i): zero multivector, the
    # embedding in its own block of scalar channels (zero on every other item)
    batch, num_items, channels, mv_dim = mv.shape
    if not embeddings:
        return mv, s, mask, 0
    base = s.shape[-1]
    total = sum(e.shape[-1] for e in embeddings)
    rows, offset = [], 0
    for e in embeddings:
        width = e.shape[-1]
        rows.append(
            torch.cat(
                [e.new_zeros(batch, base + offset), e, e.new_zeros(batch, total - offset - width)],
                dim=-1,
            )
        )
        offset += width
    num_cond_tokens = len(rows)
    s = torch.cat([s, s.new_zeros(batch, num_items, total)], dim=-1)
    s = torch.cat([torch.stack(rows, dim=1).to(s.dtype), s], dim=1)
    mv = torch.cat([mv.new_zeros(batch, num_cond_tokens, channels, mv_dim), mv], dim=1)
    mask = torch.cat([mask.new_ones(batch, num_cond_tokens, 1), mask], dim=1)
    return mv, s, mask, num_cond_tokens


def add_global_tokens(mv, s, mask, num_tokens):
    # prepend CLS tokens: zero multivector, identity via one-hot scalar ids widening every item
    batch, num_items, channels, _ = mv.shape
    token_mv = mv.new_zeros(batch, num_tokens, channels, mv.shape[-1])
    token_id = torch.eye(num_tokens, device=s.device, dtype=s.dtype)
    token_s = torch.cat(
        [s.new_zeros(num_tokens, s.shape[-1]), token_id], dim=-1
    ).expand(batch, num_tokens, -1)
    s = torch.cat([s, s.new_zeros(batch, num_items, num_tokens)], dim=-1)
    mv = torch.cat([token_mv, mv], dim=1)
    s = torch.cat([token_s, s], dim=1)
    mask = torch.cat([mask.new_ones(batch, num_tokens, 1), mask], dim=1)
    return mv, s, mask, num_tokens


def embed_jets(
    fourmomenta,
    mask,
    pid=None,
    pid_dim=9,
    add_info=None,
    local_features=None,
    local_vectors=None,
    condition_embeds=None,
    num_tokens=4,
    beam_spurion="xyplane",
    add_time_spurion=True,
    beam_mirror=True,
    spurion_scale=1.0,
    momentum_scale=MOMENTUM_SCALE,
    slim=False,
    feature_dropout=None,
):
    """
    Build the L-GATr input streams from a batch of jets.

    Items are ordered [global tokens | condition tokens | spurions | particles];
    heads slice with the returned counts. Kinematics arrive as 4-momenta
    (B, N, 4) in (E, px, py, pz) — callers holding collider variables convert
    with coords.collider_to_fourmomenta first — with a boolean validity mask
    (B, N[, 1]). pid (B, N), add_info (B, N, num_add) and the local embedding
    block's invariant local_features (B, N, L) and covariant 4-vectors
    local_vectors (B, N, C, 4; extra input channels) are per-particle;
    condition_embeds is a list of already-embedded per-event vectors (B, E_i),
    e.g. the jet-level conditions and the diffusion time, each becoming its
    own token.

    Returns mv (B, I, 1 + C, 16), s (B, I, S), mask (B, I, 1) bool, and the
    dict of item counts {"tokens", "conditions", "spurions", "particles"}.
    """
    if mask.dim() == fourmomenta.dim() - 1:
        mask = mask.unsqueeze(-1)

    scaled = fourmomenta / momentum_scale
    mv = scaled.unsqueeze(-2) if slim else embed_vector(scaled).unsqueeze(-2)
    if local_vectors is not None:
        mv = torch.cat([mv, local_vectors if slim else embed_vector(local_vectors)], dim=-2)

    groups = []
    if pid is not None:
        groups.append(one_hot_pid(pid, pid_dim))
    if add_info is not None:
        groups.append(add_info)
    if local_features is not None:
        groups.append(local_features)
    if feature_dropout is not None:
        groups = feature_dropout(groups)

    s = (
        torch.cat(groups, dim=-1)
        if groups
        else fourmomenta.new_zeros(*fourmomenta.shape[:2], 0)
    )
    s = s * mask

    mv, s, mask, num_spurions = add_spurions(
        mv,
        s,
        mask,
        beam_spurion=beam_spurion,
        add_time_spurion=add_time_spurion,
        beam_mirror=beam_mirror,
        spurion_scale=spurion_scale,
        slim=slim,
    )
    mv, s, mask, num_conditions = add_condition_tokens(mv, s, mask, condition_embeds or [])
    mv, s, mask, num_tokens = add_global_tokens(mv, s, mask, num_tokens)

    roles = {
        "tokens": num_tokens,
        "conditions": num_conditions,
        "spurions": num_spurions,
        "particles": fourmomenta.shape[1],
    }
    return mv, s, mask, roles
