import torch
import torch.nn as nn
from lgatr import LGATrSlim

from lomnilearned.coords import fourmomenta_to_collider


class DynamicTanh(nn.Module):
    def __init__(self, normalized_shape, channels_last=True, alpha_init_value=0.5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.alpha_init_value = alpha_init_value
        self.channels_last = channels_last

        self.alpha = nn.Parameter(torch.ones(1) * alpha_init_value)
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x):
        x = torch.tanh(self.alpha * x)
        if self.channels_last:
            x = x * self.weight
        else:
            x = x * self.weight[:, None, None]
        return x

    def extra_repr(self):
        return f"normalized_shape={self.normalized_shape}, alpha_init_value={self.alpha_init_value}, channels_last={self.channels_last}"


class MLP(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.LeakyReLU,
        drop=0.0,
        norm_layer=None,
        bias=True,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        # Define layers
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop) if drop > 0.0 else nn.Identity()
        self.norm = (
            norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        )

    def forward(self, x, mask=None):
        # Apply the first linear layer, activation, dropout, and norm
        x = self.fc1(x)
        x = self.act(x)
        x = self.norm(x)
        x = self.drop(x)
        # Apply the second linear layer, norm, and dropout
        x = self.fc2(x)
        x = self.drop(x)
        if mask is not None:
            x = x * mask
        return x


class NoScaleDropout(nn.Module):
    """
    Dropout without rescaling.
    """

    def __init__(self, rate: float) -> None:
        super().__init__()
        self.rate = rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.rate == 0:
            return x
        else:
            mask_shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            mask = torch.empty(mask_shape, device=x.device).bernoulli_(1 - self.rate)
            return x * mask


# Pair features of jet-frame (deta, dphi, log pT, log E) constituents, as in PET's
# "lhc" interaction type
def get_mass(xi, xj, mask, is_log=False):
    m2 = (
        2
        * torch.exp(xi[:, :, :, 2])
        * torch.exp(xj[:, :, :, 2])
        * (
            torch.cosh(xi[:, :, :, 0] - xj[:, :, :, 0])
            - torch.cos(xi[:, :, :, 1] - xj[:, :, :, 1])
        )
    )
    if is_log:
        return torch.log(torch.where(m2 > 0, m2, 1.0)).unsqueeze(-1) * mask
    else:
        return torch.sqrt(m2).unsqueeze(-1) * mask


def get_dr(xi, xj, mask, is_log=True):
    d_eta = xi[:, :, :, 0] - xj[:, :, :, 0]
    d_phi = xi[:, :, :, 1] - xj[:, :, :, 1]
    dr2 = d_eta.square() + d_phi.square()
    if is_log:
        return 0.5 * torch.log(torch.where(dr2 > 0, dr2, 1.0)).unsqueeze(-1) * mask
    else:
        return torch.sqrt(dr2).unsqueeze(-1) * mask


def get_kt(xi, xj, mask, is_log=False):
    kt = torch.min(
        torch.stack([torch.exp(xi[:, :, :, 2:3]), torch.exp(xj[:, :, :, 2:3])], -1), -1
    )[0] * get_dr(xi, xj, mask, is_log=False)
    if is_log:
        return torch.log(torch.where(kt > 0, kt, 1.0)) * mask
    else:
        return kt


class LocalEmbeddingBlock(nn.Module):
    """
    PET's local embedding with an L-GATr-slim in place of its MLP and attention
    blocks. Each particle gathers its K nearest neighbours by distance in
    (deta, dphi), as in PET's jet runs (num_coord=2). The
    neighbourhood network gets PET's features as scalars (centre-minus-neighbour
    differences of deta, dphi, log pT, log E, plus log m, log dR and log kT with
    local_int) and the centre, neighbour and jet momenta as vectors; averaging
    over the neighbours gives per-particle scalars and 4-vectors.

    PET's features are defined in the lab frame, so the block respects only
    rotations about the beam, not general Lorentz transformations.
    """

    def __init__(
        self,
        hidden_v_channels=4,
        hidden_s_channels=16,
        out_v_channels=4,
        out_s_channels=32,
        num_heads=4,
        num_blocks=2,
        K=10,
        local_int=False,
        momentum_scale=20.0,
        dropout_prob=None,
        feature_drop=0.0,
        torch_compile=False,
        checkpoint_blocks=False,
    ):
        super().__init__()
        self.K = K
        self.local_int = local_int
        self.momentum_scale = momentum_scale
        self.net = LGATrSlim(
            num_blocks=num_blocks,
            in_v_channels=3,
            out_v_channels=out_v_channels,
            hidden_v_channels=hidden_v_channels,
            in_s_channels=7 if local_int else 4,
            out_s_channels=out_s_channels,
            hidden_s_channels=hidden_s_channels,
            num_heads=num_heads,
            dropout_prob=dropout_prob,
            compile=torch_compile,
            checkpoint_blocks=checkpoint_blocks,
        )
        self.feature_drop = (
            NoScaleDropout(feature_drop) if feature_drop > 0.0 else nn.Identity()
        )

    def forward(self, fourmomenta, mask):
        # fourmomenta (B, N, 4) as (E, px, py, pz), mask (B, N, 1) bool
        batch, num_points, _ = fourmomenta.shape
        # jets shorter than K + 1 slots use every other slot as a neighbour
        K = min(self.K, num_points - 1)
        valid = mask.squeeze(-1)
        p = fourmomenta * mask
        jet = p.sum(1, keepdim=True)
        features = fourmomenta_to_collider(p, mask)  # PET's (deta, dphi, log pT, log E)

        with torch.no_grad():
            points = features[..., :2]  # (deta, dphi)
            dist = ((points.unsqueeze(2) - points.unsqueeze(1)) ** 2).sum(-1)
            dist = dist.masked_fill(~valid.unsqueeze(1), 1e9)  # padding never a neighbour
            dist = dist.masked_fill(torch.eye(num_points, dtype=torch.bool, device=p.device), float("inf"))
            indices = dist.topk(K, dim=-1, largest=False).indices  # excludes self
            indices = indices + num_points * torch.arange(batch, device=p.device).view(-1, 1, 1)

        mask_neighbors = valid.reshape(-1)[indices].unsqueeze(-1)  # (B, N, K, 1)
        neighbors = p.reshape(batch * num_points, 4)[indices]  # (B, N, K, 4)
        center = p.unsqueeze(2).expand_as(neighbors)
        vectors = torch.stack([center, neighbors, jet.unsqueeze(2).expand_as(neighbors)], dim=-2)
        vectors = vectors / self.momentum_scale * mask_neighbors.unsqueeze(-1)

        # PET's local features
        x_j = features.reshape(batch * num_points, -1)[indices]
        x_i = features.unsqueeze(2).expand_as(x_j)
        s = x_i - x_j
        if self.local_int:
            x_int = torch.cat(
                [
                    get_mass(x_i, x_j, mask_neighbors, is_log=True),
                    get_dr(x_i, x_j, mask_neighbors, is_log=True),
                    get_kt(x_i, x_j, mask_neighbors, is_log=True),
                ],
                -1,
            )
            s = torch.cat([s, self.feature_drop(x_int)], -1)
        s = s * mask_neighbors

        # attend only to real neighbours; -1e9 keeps empty neighbourhoods finite
        attn_mask = (~mask_neighbors.reshape(batch * num_points, 1, 1, K)).to(p.dtype) * -1e9
        out_v, out_s = self.net(
            vectors.reshape(batch * num_points, K, -1, 4),
            scalars=s.reshape(batch * num_points, K, -1),
            attn_mask=attn_mask,
        )

        weight = mask_neighbors.reshape(batch * num_points, K, 1).to(p.dtype)
        norm = weight.sum(1).clamp(min=1e-9)
        out_s = (out_s * weight).sum(1) / norm
        out_v = (out_v * weight.unsqueeze(-1)).sum(1) / norm.unsqueeze(-1)
        out_s = out_s.view(batch, num_points, -1) * mask
        out_v = out_v.view(batch, num_points, -1, 4) * mask.unsqueeze(-1)
        return out_v, out_s
