import torch
import torch.nn as nn
import torch.nn.functional as F

from lgatr import embed_vector, extract_vector, get_spurions

from lomnilearned.coords import EPS2, ensure_angle, get_eta, get_phi, get_pt

# fourmomenta in GeV, as in the tagging-guide L-GATr-slim tagger (units=1);
# spurions are added after the rescale
MOMENTUM_SCALE = 1.0

# Kinematic scalars of the tagging-guide L-GATr-slim tagger (get_auxiliary_scalars),
# standardised as (x - shift) * factor with the hand-set weaver values of ParT's data
# configs (identical for JetClass, TopLandscape and QuarkGluon; GeV, natural log):
# log pT, log E, log pT/pT_jet, log E/E_jet, dphi, deta, dR
AUX_SCALARS_PREPROCESSING = [
    (1.7, 0.7),
    (2.0, 0.7),
    (-4.7, 0.7),
    (-4.7, 0.7),
    (0.0, 1.0),
    (0.0, 1.0),
    (0.2, 4.0),
]
NUM_AUX_SCALARS = len(AUX_SCALARS_PREPROCESSING)


def aux_scalars(fourmomenta, mask, eps=EPS2):
    """Per-particle kinematic scalars from lab-frame 4-momenta (E, px, py, pz) in GeV.

    fourmomenta (B, N, 4), mask (B, N, 1) bool. The jet is the sum of the valid
    particles. deta has tagging-guide's sign, -(eta - eta_jet). Padded particles
    get zeros. Returns (B, N, 7).
    """
    jet = (fourmomenta * mask).sum(dim=1, keepdim=True)
    pt, jet_pt = get_pt(fourmomenta), get_pt(jet)
    energy, jet_energy = fourmomenta[..., 0], jet[..., 0]
    log_pt = pt.clamp(min=eps).log()
    log_energy = energy.clamp(min=eps).log()
    dphi = ensure_angle(get_phi(fourmomenta) - get_phi(jet))
    deta = -(get_eta(fourmomenta) - get_eta(jet))
    features = [
        log_pt,
        log_energy,
        log_pt - jet_pt.clamp(min=eps).log(),
        log_energy - jet_energy.clamp(min=eps).log(),
        dphi,
        deta,
        torch.sqrt((dphi**2 + deta**2).clamp(min=eps)),
    ]
    out = torch.stack(
        [(f - a) * b for f, (a, b) in zip(features, AUX_SCALARS_PREPROCESSING)], dim=-1
    )
    # where, not a product: padding would otherwise give log(eps) * 0 or nan * 0
    return torch.where(mask, out, torch.zeros_like(out))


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


def restframe_boost(fourmomenta):
    """Construct a Lorentz transformation that boosts four-momenta into their rest frame.

    Copied from lloca.utils.polar_decomposition.restframe_boost (without its
    debugging checks), which tagging-guide uses for canonicalize="rest".

    Parameters
    ----------
    fourmomenta : torch.Tensor
        Tensor of shape (..., 4) representing the four-momenta.

    Returns
    -------
    trafo : torch.Tensor
        Tensor of shape (..., 4, 4) representing the Lorentz transformation
        that boosts the four-momenta into their rest frame.
    """
    # compute relevant quantities
    t0 = fourmomenta.narrow(-1, 0, 1)
    beta = fourmomenta[..., 1:] / t0.clamp_min(1e-10)
    beta2 = beta.square().sum(dim=-1, keepdim=True)
    one_minus_beta2 = torch.clamp_min(1 - beta2, min=1e-10)
    gamma = torch.rsqrt(one_minus_beta2)
    boost = -gamma * beta

    # prepare rotation part
    eye3 = torch.eye(3, device=fourmomenta.device, dtype=fourmomenta.dtype)
    eye3 = eye3.reshape(*(1,) * len(fourmomenta.shape[:-1]), 3, 3).expand(
        *fourmomenta.shape[:-1], 3, 3
    )
    scale = (gamma - 1) / torch.clamp_min(beta2, min=1e-10)
    outer = beta.unsqueeze(-1) * beta.unsqueeze(-2)
    rot = eye3 + scale.unsqueeze(-1) * outer

    # collect trafo
    row0 = torch.cat((gamma, boost), dim=-1)
    lower = torch.cat((boost.unsqueeze(-1), rot), dim=-1)
    trafo = torch.cat((row0.unsqueeze(-2), lower), dim=-2)
    return trafo


def jet_restframe_boost(fourmomenta, mask):
    # float64 boost (B, 4, 4) into the rest frame of each jet's summed momentum
    if mask.dim() == fourmomenta.dim() - 1:
        mask = mask.unsqueeze(-1)
    return restframe_boost((fourmomenta.double() * mask).sum(dim=1))


def apply_boost(boost, vectors, inverse=False):
    # boost (B, 4, 4) acting on vectors (B, ..., 4) in float64, with tagging-guide's
    # einsum; the inverse of a pure boost flips the sign of its time-space entries
    if inverse:
        eta = torch.tensor([1.0, -1.0, -1.0, -1.0], device=boost.device, dtype=boost.dtype)
        boost = boost * eta.unsqueeze(-1) * eta
    boost = boost.view(boost.shape[0], *(1,) * (vectors.dim() - 2), 4, 4)
    out = torch.einsum("...jk,...k->...j", boost, vectors.double())
    return out.to(vectors.dtype)


def one_hot_pid(pid, pid_dim):
    # index 0 is the padding pid and maps to the zero vector (padding_idx analogue)
    onehot = F.one_hot(pid.long(), pid_dim).to(torch.get_default_dtype())
    return onehot * (pid != 0).unsqueeze(-1)


def add_spurions(
    mv,
    s,
    mask,
    beam_spurion="lightlike",
    add_time_spurion=True,
    beam_mirror=True,
    spurion_scale=1.0,
    slim=False,
    boost=None,
):
    # prepend the symmetry-breaking reference multivectors as extra items,
    # with zero scalar channels and always-valid mask; a per-jet boost
    # (B, 4, 4) moves them into the same frame as the particles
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
    num_spurions = spurions.shape[0]
    if boost is not None:
        vectors = extract_vector(spurions)
        if not slim and not torch.equal(embed_vector(vectors), spurions):
            raise ValueError(
                "the rest-frame boost needs vector spurions; use lightlike, "
                "spacelike, timelike, or none instead of xyplane"
            )
        spurions = apply_boost(boost, vectors.expand(batch, -1, -1))
        spurions = spurions if slim else embed_vector(spurions)
    else:
        spurions = extract_vector(spurions) if slim else spurions
        spurions = spurions.expand(batch, -1, -1)
    spurions = spurions.unsqueeze(2).expand(batch, num_spurions, channels, mv_dim)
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
    beam_spurion="lightlike",
    add_time_spurion=True,
    beam_mirror=True,
    spurion_scale=1.0,
    momentum_scale=MOMENTUM_SCALE,
    slim=False,
    feature_dropout=None,
    rest_frame=False,
    use_aux_scalars=False,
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
    own token. rest_frame boosts the particles, local_vectors and spurions
    together into each jet's rest frame (in float64), as tagging-guide's
    canonicalize="rest"; with an equivariant network this only changes
    numerical precision. use_aux_scalars prepends the 7 kinematic scalars of
    aux_scalars, computed from the lab-frame momenta and never feature-dropped.

    Returns mv (B, I, 1 + C, 16), s (B, I, S), mask (B, I, 1) bool, and the
    dict of item counts {"tokens", "conditions", "spurions", "particles"}.
    """
    if mask.dim() == fourmomenta.dim() - 1:
        mask = mask.unsqueeze(-1)

    aux = aux_scalars(fourmomenta, mask) if use_aux_scalars else None

    boost = None
    if rest_frame:
        boost = jet_restframe_boost(fourmomenta, mask)
        fourmomenta = apply_boost(boost, fourmomenta) * mask
        if local_vectors is not None:
            local_vectors = apply_boost(boost, local_vectors)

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
    if aux is not None:
        groups = [aux.to(fourmomenta.dtype)] + groups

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
        boost=boost,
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
