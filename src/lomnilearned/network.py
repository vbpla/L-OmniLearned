import torch
import torch.nn as nn

from lgatr import ConditionalLGATr, LGATr, extract_vector, get_num_spurions

from lomnilearned.layers import (
    MLP,
    DynamicTanh,
)
from lomnilearned.coords import (
    SCALAR_DIMS,
    collider_to_fourmomenta,
    velocity_fourmomenta_to_collider,
)
from lomnilearned.diffusion import MPFourier, perturb
from lomnilearned.embedding import ScalarGroupDropout, broadcast_global, embed_jets


def attn_mask_kwargs(mask):
    # Validity mask (B, I[, 1]) -> key-only SDPA mask (B, 1, 1, I): queries
    # attend only valid keys; padded queries still attend somewhere, so softmax
    # never sees an all-masked row (their outputs are re-masked downstream)
    if mask.dim() == 3:
        mask = mask.squeeze(-1)
    return {"attn_mask": mask[:, None, None, :]}


class LOmniLearned(nn.Module):
    def __init__(
        self,
        input_dim,
        conditional=False,
        cond_dim=3,
        pid=False,
        pid_dim=9,
        add_info=False,
        add_dim=4,
        mode="classifier",
        num_classes=2,
        base_dim=128,
        num_transformers=2,
        num_transformers_head=2,
        num_tokens=4,
        num_heads=4,
        mlp_ratio=2,
        norm_layer=DynamicTanh,
        act_layer=nn.GELU,
        mlp_drop=0.0,
        attn_drop=0.0,
        feature_drop=0.0,
        spurion_scale=1.0,
    ):
        super().__init__()
        self.mode = mode
        if self.mode not in [
            "classifier",
            "generator",
            "pretrain",
        ]:
            raise ValueError(f"Mode '{self.mode}' not supported.")

        self.body = LGATrBody(
            input_dim,
            base_dim,
            num_transformers=num_transformers,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            norm_layer=norm_layer,
            act_layer=act_layer,
            mlp_drop=mlp_drop,
            attn_drop=attn_drop,
            feature_drop=feature_drop,
            num_tokens=num_tokens,
            conditional=conditional,
            cond_dim=cond_dim,
            pid=pid,
            pid_dim=pid_dim,
            add_info=add_info,
            add_dim=add_dim,
            use_time=self.mode in ["generator", "pretrain"],
            spurion_scale=spurion_scale,
        )

        self.num_add = self.body.num_add
        self.num_tokens = num_tokens
        self.classifier = None
        self.generator = None

        use_classifier = self.mode in ["classifier", "pretrain"]
        use_generator = self.mode in ["generator", "pretrain"]
        if use_classifier:
            self.classifier = LGATrClassifier(
                base_dim,
                num_transformers=num_transformers_head,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                norm_layer=norm_layer,
                act_layer=act_layer,
                mlp_drop=mlp_drop,
                attn_drop=attn_drop,
                num_tokens=num_tokens,
                num_classes=num_classes,
            )

        if use_generator:
            self.generator = LGATrGenerator(
                input_dim,
                base_dim,
                num_transformers=num_transformers_head,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                norm_layer=norm_layer,
                act_layer=act_layer,
                mlp_drop=mlp_drop,
                attn_drop=attn_drop,
                num_tokens=num_tokens,
                num_add=self.num_add,
                num_classes=num_classes,
                skip_pid=(num_classes == 1),
            )

        self.initialize_weights()

    def initialize_weights(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        # Only the classifier's invariant readout layers: every lgatr module
        # (body, both heads' nets) carries its own (non-default) initialization
        # that a blanket xavier pass over nn.Linear would clobber
        if self.classifier is not None:
            self.classifier.fc.apply(_init_weights)
            self.classifier.out.apply(_init_weights)

    def no_weight_decay(self):
        # Specify parameters that should not be decayed
        return {"norm", "token"}

    def forward(self, x, y, cond=None, pid=None, add_info=None):
        y_pred, z_pred, v, v_weight = None, None, None, None

        time = torch.rand(size=(x.shape[0],)).to(x.device)

        if self.mode in ["generator", "pretrain"]:
            # Trajectories (z, v) live in collider space; the body consumes
            # 4-momenta, converted once at the network boundary
            z, v, v_weight = perturb(x, time)
            z4 = collider_to_fourmomenta(z)
            mv, s, mask, roles = self.body(z4, cond, pid, add_info, time)
            z_pred = self.generator(mv, s, mask, roles, y, z4)

        if self.mode in ["classifier", "pretrain"]:
            mv, s, mask, roles = self.body(
                collider_to_fourmomenta(x), cond, pid, add_info, torch.zeros_like(time)
            )
            y_pred = self.classifier(mv, s, mask, roles)

        return {
            "y_pred": y_pred,
            "z_pred": z_pred,
            "v": v,
            "v_weight": v_weight,
        }


class LGATrClassifier(nn.Module):
    """
    ConditionalLGATr classifier head: the global tokens are the main/query
    stream (self-attention unmasked, all tokens are real); the remaining items
    are the read-only condition (padding-masked cross-attention). Logits come
    from the flattened token scalar outputs through the invariant fc/out layers.
    """

    def __init__(
        self,
        base_dim,
        num_transformers=2,
        num_heads=4,
        mlp_ratio=2,
        norm_layer=DynamicTanh,
        act_layer=nn.GELU,
        mlp_drop=0.1,
        attn_drop=0.1,
        num_tokens=4,
        num_classes=2,
    ):
        super().__init__()
        self.num_tokens = num_tokens

        self.net = ConditionalLGATr(
            num_blocks=num_transformers,
            in_mv_channels=1,
            condition_mv_channels=1,
            out_mv_channels=1,
            hidden_mv_channels=16,
            in_s_channels=base_dim,
            condition_s_channels=base_dim,
            out_s_channels=base_dim,
            hidden_s_channels=base_dim,
            attention={"num_heads": num_heads},
            crossattention={"num_heads": num_heads},
            mlp={},
            dropout_prob=mlp_drop if mlp_drop > 0 else None,
        )

        self.fc = MLP(
            base_dim * self.num_tokens,
            int(mlp_ratio * self.num_tokens * base_dim),
            act_layer=act_layer,
            drop=mlp_drop,
            norm_layer=norm_layer,
        )

        self.out = nn.Linear(self.num_tokens * base_dim, num_classes)

    def forward(self, mv, s, mask, roles):
        num_tokens = roles["tokens"]
        _, out_s = self.net(
            mv[:, :num_tokens],
            mv[:, num_tokens:],
            scalars=s[:, :num_tokens],
            scalars_condition=s[:, num_tokens:],
            crossattn_kwargs=attn_mask_kwargs(mask[:, num_tokens:]),
        )
        x = self.fc(out_s.reshape(out_s.shape[0], -1))
        return self.out(x)


class LGATrGenerator(nn.Module):
    """
    L-GATr generator head: conditions on the class label as broadcast one-hot
    scalars and returns the collider-space velocity — the extract_vector output
    jacobian-converted, with the SCALAR_DIMS components read from the scalar
    output channels instead.
    """

    def __init__(
        self,
        output_size,
        base_dim,
        num_transformers=2,
        num_heads=4,
        mlp_ratio=2,
        norm_layer=DynamicTanh,
        act_layer=nn.GELU,
        mlp_drop=0.1,
        attn_drop=0.1,
        num_tokens=4,
        num_add=1,
        num_classes=2,
        skip_pid=False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.skip_pid = skip_pid

        in_s_channels = base_dim
        if not self.skip_pid:
            # Class-label conditioning enters here, not in the shared body,
            # so pretrain-mode classification never sees the label
            in_s_channels += num_classes

        self.net = LGATr(
            num_blocks=num_transformers,
            in_mv_channels=1,
            out_mv_channels=1,
            hidden_mv_channels=16,
            in_s_channels=in_s_channels,
            out_s_channels=output_size,
            hidden_s_channels=base_dim,
            attention={"num_heads": num_heads},
            mlp={},
            dropout_prob=mlp_drop if mlp_drop > 0 else None,
        )

    def forward(self, mv, s, mask, roles, y, fourmomenta):
        if not self.skip_pid and y is not None:
            label = nn.functional.one_hot(y.long(), self.num_classes).to(s.dtype)
            s = broadcast_global(s, label) * mask

        mv_out, s_out = self.net(mv, scalars=s, **attn_mask_kwargs(mask))

        start = roles["tokens"] + roles["spurions"]
        particle_mask = mask[:, start:]
        v_fourmomenta = extract_vector(mv_out[:, start:]).squeeze(-2)

        v = velocity_fourmomenta_to_collider(
            v_fourmomenta, fourmomenta, particle_mask
        )
        v[..., SCALAR_DIMS] = s_out[:, start:][..., SCALAR_DIMS]
        return v * particle_mask


class LGATrBody(nn.Module):
    def __init__(
        self,
        input_dim,
        base_dim,
        num_transformers=2,
        num_heads=4,
        mlp_ratio=2,
        norm_layer=DynamicTanh,
        act_layer=nn.GELU,
        mlp_drop=0.1,
        attn_drop=0.1,
        feature_drop=0.0,
        num_tokens=4,
        conditional=False,
        cond_dim=3,
        pid=False,
        pid_dim=9,
        add_info=False,
        add_dim=4,
        use_time=False,
        spurion_scale=1.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.use_time = use_time
        self.conditional = conditional
        self.pid = pid
        self.pid_dim = pid_dim
        self.add_info = add_info
        self.num_tokens = num_tokens
        # spurion_scale=0 turns off the symmetry breaking (equivariance tests)
        self.spurion_scale = spurion_scale
        # Spurions replace the cond/time extra tokens as the non-CLS extra items
        self.num_add = get_num_spurions()

        self.feature_dropout = ScalarGroupDropout(feature_drop)
        if self.use_time:
            # Time embedding module for diffusion timesteps
            self.MPFourier = MPFourier(base_dim)

        # Scalar input channels, matching the embed_jets assembly order:
        # [pid one-hot | add_info | cond | time | token ids]
        in_s_channels = num_tokens
        if self.pid:
            in_s_channels += pid_dim
        if self.add_info:
            in_s_channels += add_dim
        if self.conditional:
            in_s_channels += cond_dim
        if self.use_time:
            in_s_channels += base_dim

        self.net = LGATr(
            num_blocks=num_transformers,
            in_mv_channels=1,
            out_mv_channels=1,
            hidden_mv_channels=16,
            in_s_channels=in_s_channels,
            out_s_channels=base_dim,
            hidden_s_channels=base_dim,
            attention={"num_heads": num_heads},
            mlp={},
            dropout_prob=mlp_drop if mlp_drop > 0 else None,
        )

    def forward(self, x, cond=None, pid=None, add_info=None, time=None):
        # x arrives as 4-momenta (E, px, py, pz); see embed_jets
        time_embed = (
            self.MPFourier(time) if self.use_time and time is not None else None
        )
        mv, s, mask, roles = embed_jets(
            x,
            pid=pid if self.pid else None,
            pid_dim=self.pid_dim,
            add_info=add_info if self.add_info else None,
            cond=cond if self.conditional else None,
            time_embed=time_embed,
            num_tokens=self.num_tokens,
            spurion_scale=self.spurion_scale,
            feature_dropout=self.feature_dropout,
        )
        mv_out, s_out = self.net(mv, scalars=s, **attn_mask_kwargs(mask))
        # Dual-stream output with padded items re-zeroed; items stay ordered
        # [tokens | spurions | particles] and roles carries the counts
        return mv_out * mask.unsqueeze(-1), s_out * mask, mask, roles
