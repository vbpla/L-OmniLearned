import torch
import torch.nn as nn

from lgatr import (
    ConditionalLGATr,
    ConditionalLGATrSlim,
    LGATr,
    LGATrSlim,
    extract_scalar,
    extract_vector,
    get_num_spurions,
)

from lomnilearned.layers import (
    MLP,
    DynamicTanh,
    LocalEmbeddingBlock,
)
from lomnilearned.coords import (
    SCALAR_DIMS,
    collider_to_fourmomenta,
    mass_from_fourmomenta,
    velocity_fourmomenta_to_collider,
)
from lomnilearned.diffusion import MPFourier, perturb
from lomnilearned.embedding import (
    MOMENTUM_SCALE,
    NUM_AUX_SCALARS,
    ScalarGroupDropout,
    apply_boost,
    embed_jets,
    jet_restframe_boost,
)


def block_configs(num_heads, attn_ratio=1, head_scale=False, block_mlp_ratio=None):
    attention = {"num_heads": num_heads, "attn_ratio": attn_ratio, "head_scale": head_scale}
    mlp = {} if block_mlp_ratio is None else {"mlp_ratio": block_mlp_ratio}
    return attention, mlp


def attn_mask_kwargs(mask):
    if mask.dim() == 3:
        mask = mask.squeeze(-1)
    return {"attn_mask": mask[:, None, None, :]}


def broadcast_global(s, glob):
    # append a per-event vector (B, G) to the scalar channels of every item
    return torch.cat([s, glob.unsqueeze(1).expand(-1, s.shape[1], -1)], dim=-1)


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
        network="lgatr",
        num_classes=2,
        hidden_mv_channels=16,
        hidden_s_channels=32,
        num_transformers=2,
        num_transformers_head=2,
        num_tokens=4,
        num_heads=4,
        mlp_ratio=2,
        attn_ratio=1,
        head_scale=False,
        block_mlp_ratio=None,
        norm_layer=DynamicTanh,
        act_layer=nn.GELU,
        mlp_drop=0.0,
        feature_drop=0.0,
        time_embed_dim=8,
        beam_spurion="lightlike",
        add_time_spurion=True,
        beam_mirror=True,
        spurion_scale=1.0,
        momentum_scale=MOMENTUM_SCALE,
        rest_frame=False,
        aux_scalars=True,
        torch_compile=False,
        checkpoint_blocks=False,
        dataset="top",
        use_local=False,
        local_int=False,
        K=10,
    ):
        super().__init__()
        self.mode = mode
        self.dataset = dataset
        if self.mode not in [
            "classifier",
            "generator",
            "pretrain",
        ]:
            raise ValueError(f"Mode '{self.mode}' not supported.")
        if network not in ["lgatr", "lgatr_slim"]:
            raise ValueError(f"Network '{network}' not supported.")
        if network == "lgatr_slim" and head_scale:
            raise ValueError("head_scale is only supported for network 'lgatr'")
        if self.mode in ["generator", "pretrain"] and num_transformers_head == 0:
            raise ValueError("The generator head needs num_transformers_head > 0.")
        blocks = {
            "attn_ratio": attn_ratio,
            "head_scale": head_scale,
            "block_mlp_ratio": block_mlp_ratio,
        }

        self.body = LGATrBody(
            input_dim,
            network=network,
            hidden_s_channels=hidden_s_channels,
            hidden_mv_channels=hidden_mv_channels,
            num_transformers=num_transformers,
            num_heads=num_heads,
            mlp_drop=mlp_drop,
            feature_drop=feature_drop,
            num_tokens=num_tokens,
            conditional=conditional,
            cond_dim=cond_dim,
            pid=pid,
            pid_dim=pid_dim,
            add_info=add_info,
            add_dim=add_dim,
            use_time=self.mode in ["generator", "pretrain"],
            time_embed_dim=time_embed_dim,
            beam_spurion=beam_spurion,
            add_time_spurion=add_time_spurion,
            beam_mirror=beam_mirror,
            spurion_scale=spurion_scale,
            momentum_scale=momentum_scale,
            rest_frame=rest_frame,
            aux_scalars=aux_scalars,
            torch_compile=torch_compile,
            checkpoint_blocks=checkpoint_blocks,
            use_local=use_local,
            local_int=local_int,
            K=K,
            num_transf_local=num_transformers_head,
            readout_only=self.mode == "classifier" and num_transformers_head == 0,
            **blocks,
        )

        self.num_add = self.body.num_add
        self.num_tokens = num_tokens
        self.classifier = None
        self.generator = None

        use_classifier = self.mode in ["classifier", "pretrain"]
        use_generator = self.mode in ["generator", "pretrain"]
        if use_classifier:
            self.classifier = LGATrClassifier(
                network=network,
                hidden_s_channels=hidden_s_channels,
                hidden_mv_channels=hidden_mv_channels,
                num_transformers=num_transformers_head,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                norm_layer=norm_layer,
                act_layer=act_layer,
                mlp_drop=mlp_drop,
                num_tokens=num_tokens,
                num_classes=num_classes,
                torch_compile=torch_compile,
                checkpoint_blocks=checkpoint_blocks,
                **blocks,
            )

        if use_generator:
            self.generator = LGATrGenerator(
                input_dim,
                network=network,
                hidden_s_channels=hidden_s_channels,
                hidden_mv_channels=hidden_mv_channels,
                num_transformers=num_transformers_head,
                num_heads=num_heads,
                mlp_drop=mlp_drop,
                num_classes=num_classes,
                skip_pid=(num_classes == 1),
                rest_frame=rest_frame,
                torch_compile=torch_compile,
                checkpoint_blocks=checkpoint_blocks,
                **blocks,
            )

        self.initialize_weights()

    def initialize_weights(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        if self.classifier is not None:
            self.classifier.fc.apply(_init_weights)
            self.classifier.out.apply(_init_weights)

    def forward(self, x, y, fourmomenta, cond=None, pid=None, add_info=None):
        """x: the exact jet-centered collider features (deta, dphi, log pT, log E);
        fourmomenta: the true lab-frame (E, px, py, pz) of the same particles in the same
        order, zero-padded. The classifier reads the four-momenta directly. The generator
        builds its noisy points and target velocity in collider space from x, and maps
        only the noisy points to four-momenta, with each particle's true mass."""
        y_pred, z_pred, v, v_weight = None, None, None, None

        time = torch.rand(size=(x.shape[0],)).to(x.device)
        mask = x[:, :, 2:3] != 0

        if self.mode in ["generator", "pretrain"]:
            z, v, v_weight = perturb(x, time, mask, self.dataset)
            z4 = collider_to_fourmomenta(z, mask, mass_from_fourmomenta(fourmomenta))
            mv, s, item_mask, roles = self.body(z4, mask, cond, pid, add_info, time)
            z_pred = self.generator(mv, s, item_mask, roles, y, z4)

        if self.mode in ["classifier", "pretrain"]:
            fmask = fourmomenta[:, :, 0:1] > 0
            mv, s, item_mask, roles = self.body(
                fourmomenta.to(x.dtype) * fmask,
                fmask,
                cond,
                pid,
                add_info,
                torch.zeros_like(time),
            )
            y_pred = self.classifier(mv, s, item_mask, roles)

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
    from the flattened token invariants through the invariant fc/out layers.

    With num_transformers=0 there is no head stack: the logits are a linear map
    of the body's token invariants, as in the L-GATr paper's tagger. As in
    tagging-guide, lgatr_slim reads out only the token scalars and lgatr only
    the grade-0 parts of the token multivectors.
    """

    def __init__(
        self,
        network="lgatr",
        hidden_s_channels=32,
        hidden_mv_channels=16,
        num_transformers=2,
        num_heads=4,
        mlp_ratio=2,
        attn_ratio=1,
        head_scale=False,
        block_mlp_ratio=None,
        norm_layer=DynamicTanh,
        act_layer=nn.GELU,
        mlp_drop=0.1,
        num_tokens=4,
        num_classes=2,
        torch_compile=False,
        checkpoint_blocks=False,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.slim = network == "lgatr_slim"
        attention, mlp = block_configs(num_heads, attn_ratio, head_scale, block_mlp_ratio)

        if num_transformers == 0:
            self.net = None
            readout = hidden_s_channels if self.slim else hidden_mv_channels
            readout_channels = readout * self.num_tokens
            self.fc = nn.Identity()
            self.out = nn.Linear(readout_channels, num_classes)
            return

        if self.slim:
            self.net = ConditionalLGATrSlim(
                num_blocks=num_transformers,
                in_v_channels=hidden_mv_channels,
                v_channels_cond=hidden_mv_channels,
                out_v_channels=0,
                hidden_v_channels=hidden_mv_channels,
                in_s_channels=hidden_s_channels,
                s_channels_cond=hidden_s_channels,
                out_s_channels=hidden_s_channels,
                hidden_s_channels=hidden_s_channels,
                num_heads=num_heads,
                attn_ratio=attn_ratio,
                **mlp,
                dropout_prob=mlp_drop if mlp_drop > 0 else None,
                compile=torch_compile,
                checkpoint_blocks=checkpoint_blocks,
            )
        else:
            self.net = ConditionalLGATr(
                num_blocks=num_transformers,
                in_mv_channels=hidden_mv_channels,
                mv_channels_cond=hidden_mv_channels,
                out_mv_channels=hidden_s_channels,
                hidden_mv_channels=hidden_mv_channels,
                in_s_channels=hidden_s_channels,
                s_channels_cond=hidden_s_channels,
                out_s_channels=0,
                hidden_s_channels=hidden_s_channels,
                attention=attention,
                crossattention=attention,
                mlp=mlp,
                dropout_prob=mlp_drop if mlp_drop > 0 else None,
                compile=torch_compile,
                checkpoint_blocks=checkpoint_blocks,
            )

        # hidden_s_channels invariants per token: slim scalars or lgatr mv grade-0 parts
        readout_channels = hidden_s_channels * self.num_tokens
        self.fc = MLP(
            readout_channels,
            int(mlp_ratio * readout_channels),
            act_layer=act_layer,
            drop=mlp_drop,
            norm_layer=norm_layer,
        )

        self.out = nn.Linear(readout_channels, num_classes)

    def forward(self, mv, s, mask, roles):
        num_tokens = roles["tokens"]
        if self.net is None:
            out_mv = mv[:, :num_tokens]
            out_s = None if s is None else s[:, :num_tokens]
        else:
            out_mv, out_s = self.net(
                mv[:, :num_tokens],
                mv[:, num_tokens:],
                scalars=s[:, :num_tokens],
                scalars_cond=s[:, num_tokens:],
                crossattn_kwargs=attn_mask_kwargs(mask[:, num_tokens:]),
            )
        features = out_s if self.slim else extract_scalar(out_mv).squeeze(-1)
        x = self.fc(features.reshape(features.shape[0], -1))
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
        network="lgatr",
        hidden_s_channels=32,
        hidden_mv_channels=16,
        num_transformers=2,
        num_heads=4,
        attn_ratio=1,
        head_scale=False,
        block_mlp_ratio=None,
        mlp_drop=0.1,
        num_classes=2,
        skip_pid=False,
        rest_frame=False,
        torch_compile=False,
        checkpoint_blocks=False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.skip_pid = skip_pid
        self.rest_frame = rest_frame
        self.slim = network == "lgatr_slim"
        attention, mlp = block_configs(num_heads, attn_ratio, head_scale, block_mlp_ratio)

        in_s_channels = hidden_s_channels
        if not self.skip_pid:
            in_s_channels += num_classes

        if self.slim:
            self.net = LGATrSlim(
                num_blocks=num_transformers,
                in_v_channels=hidden_mv_channels,
                out_v_channels=1,
                hidden_v_channels=hidden_mv_channels,
                in_s_channels=in_s_channels,
                out_s_channels=output_size,
                hidden_s_channels=hidden_s_channels,
                num_heads=num_heads,
                attn_ratio=attn_ratio,
                **mlp,
                dropout_prob=mlp_drop if mlp_drop > 0 else None,
                compile=torch_compile,
                checkpoint_blocks=checkpoint_blocks,
            )
        else:
            self.net = LGATr(
                num_blocks=num_transformers,
                in_mv_channels=hidden_mv_channels,
                out_mv_channels=1,
                hidden_mv_channels=hidden_mv_channels,
                in_s_channels=in_s_channels,
                out_s_channels=output_size,
                hidden_s_channels=hidden_s_channels,
                attention=attention,
                mlp=mlp,
                dropout_prob=mlp_drop if mlp_drop > 0 else None,
                compile=torch_compile,
                checkpoint_blocks=checkpoint_blocks,
            )

    def forward(self, mv, s, mask, roles, y, fourmomenta):
        if not self.skip_pid and y is not None:
            label = nn.functional.one_hot(y.long(), self.num_classes).to(s.dtype)
            s = broadcast_global(s, label) * mask

        mv_out, s_out = self.net(mv, scalars=s, **attn_mask_kwargs(mask))

        start = roles["tokens"] + roles["conditions"] + roles["spurions"]
        particle_mask = mask[:, start:]
        if self.slim:
            v_fourmomenta = mv_out[:, start:].squeeze(-2)
        else:
            v_fourmomenta = extract_vector(mv_out[:, start:]).squeeze(-2)
        if self.rest_frame:
            # back from the body's jet rest frame to the lab frame
            boost = jet_restframe_boost(fourmomenta, particle_mask)
            v_fourmomenta = apply_boost(boost, v_fourmomenta, inverse=True)

        v = velocity_fourmomenta_to_collider(
            v_fourmomenta, fourmomenta, particle_mask
        )
        v[..., SCALAR_DIMS] = s_out[:, start:][..., SCALAR_DIMS]
        return v * particle_mask


class LGATrBody(nn.Module):
    def __init__(
        self,
        input_dim,
        network="lgatr",
        hidden_s_channels=32,
        hidden_mv_channels=16,
        num_transformers=2,
        num_heads=4,
        mlp_drop=0.1,
        feature_drop=0.0,
        num_tokens=4,
        conditional=False,
        cond_dim=3,
        pid=False,
        pid_dim=9,
        add_info=False,
        add_dim=4,
        use_time=False,
        time_embed_dim=8,
        beam_spurion="lightlike",
        add_time_spurion=True,
        beam_mirror=True,
        spurion_scale=1.0,
        momentum_scale=MOMENTUM_SCALE,
        rest_frame=False,
        aux_scalars=True,
        attn_ratio=1,
        head_scale=False,
        block_mlp_ratio=None,
        torch_compile=False,
        checkpoint_blocks=False,
        use_local=False,
        local_int=False,
        K=10,
        num_transf_local=2,
        readout_only=False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.use_local = use_local
        self.use_time = use_time
        self.conditional = conditional
        self.pid = pid
        self.pid_dim = pid_dim
        self.add_info = add_info
        self.num_tokens = num_tokens
        self.slim = network == "lgatr_slim"
        if beam_spurion not in ["lightlike", "spacelike", "timelike", "xyplane", "none", None]:
            raise ValueError(f"Beam spurion '{beam_spurion}' not supported.")
        self.beam_spurion = None if beam_spurion == "none" else beam_spurion
        self.add_time_spurion = add_time_spurion
        self.beam_mirror = beam_mirror
        self.spurion_scale = spurion_scale
        self.momentum_scale = momentum_scale
        self.rest_frame = rest_frame
        self.aux_scalars = aux_scalars
        self.num_add = get_num_spurions(
            beam_spurion=self.beam_spurion,
            add_time_spurion=add_time_spurion,
            beam_mirror=beam_mirror,
        )

        self.feature_dropout = ScalarGroupDropout(feature_drop)
        in_mv_channels = 1
        if self.use_local:
            # PET's k-nearest-neighbour block through an L-GATr-slim: its scalars
            # are an extra scalar input group, its 4-vectors extra (multi)vector
            # channels
            local_mv_channels = max(hidden_mv_channels // 4, 1)
            self.local_physics = LocalEmbeddingBlock(
                hidden_v_channels=local_mv_channels,
                hidden_s_channels=max(hidden_s_channels // 2, 1),
                out_v_channels=local_mv_channels,
                out_s_channels=hidden_s_channels,
                num_heads=num_heads,
                num_blocks=num_transf_local,
                K=K,
                local_int=local_int,
                momentum_scale=momentum_scale,
                dropout_prob=mlp_drop if mlp_drop > 0 else None,
                feature_drop=feature_drop,
                torch_compile=torch_compile,
                checkpoint_blocks=checkpoint_blocks,
            )
            in_mv_channels += local_mv_channels
        # jet-level conditions and diffusion time are embedded as in PET and
        # each enter as their own token, in a dedicated block of scalar channels
        if self.conditional:
            self.cond_embed = MLP(
                cond_dim,
                hidden_s_channels,
                out_features=hidden_s_channels,
                act_layer=nn.GELU,
                norm_layer=DynamicTanh,
            )
        if self.use_time:
            self.MPFourier = MPFourier(time_embed_dim)
            self.time_embed = MLP(
                time_embed_dim,
                2 * hidden_s_channels,
                out_features=hidden_s_channels,
                act_layer=nn.GELU,
                norm_layer=DynamicTanh,
                bias=False,
            )

        # Scalar input channels, matching the embed_jets assembly order:
        # [aux kinematics | pid one-hot | add_info | local | cond token block |
        #  time token block | token ids]
        in_s_channels = num_tokens
        if self.aux_scalars:
            in_s_channels += NUM_AUX_SCALARS
        if self.pid:
            in_s_channels += pid_dim
        if self.add_info:
            in_s_channels += add_dim
        if self.use_local:
            in_s_channels += hidden_s_channels
        if self.conditional:
            in_s_channels += hidden_s_channels
        if self.use_time:
            in_s_channels += hidden_s_channels

        attention, mlp = block_configs(num_heads, attn_ratio, head_scale, block_mlp_ratio)
        if self.slim:
            self.net = LGATrSlim(
                num_blocks=num_transformers,
                in_v_channels=in_mv_channels,
                out_v_channels=0 if readout_only else hidden_mv_channels,
                hidden_v_channels=hidden_mv_channels,
                in_s_channels=in_s_channels,
                out_s_channels=hidden_s_channels,
                hidden_s_channels=hidden_s_channels,
                num_heads=num_heads,
                attn_ratio=attn_ratio,
                **mlp,
                dropout_prob=mlp_drop if mlp_drop > 0 else None,
                compile=torch_compile,
                checkpoint_blocks=checkpoint_blocks,
            )
        else:
            self.net = LGATr(
                num_blocks=num_transformers,
                in_mv_channels=in_mv_channels,
                out_mv_channels=hidden_mv_channels,
                hidden_mv_channels=hidden_mv_channels,
                in_s_channels=in_s_channels,
                out_s_channels=0 if readout_only else hidden_s_channels,
                hidden_s_channels=hidden_s_channels,
                attention=attention,
                mlp=mlp,
                dropout_prob=mlp_drop if mlp_drop > 0 else None,
                compile=torch_compile,
                checkpoint_blocks=checkpoint_blocks,
            )

    def forward(self, x, mask, cond=None, pid=None, add_info=None, time=None):
        # x arrives as 4-momenta (E, px, py, pz); see embed_jets
        condition_embeds = []
        if self.conditional and cond is not None:
            condition_embeds.append(self.cond_embed(cond))
        if self.use_time and time is not None:
            condition_embeds.append(self.time_embed(self.MPFourier(time)))
        local_v, local_s = None, None
        if self.use_local:
            particle_mask = mask if mask.dim() == x.dim() else mask.unsqueeze(-1)
            local_v, local_s = self.local_physics(x, particle_mask)
        mv, s, mask, roles = embed_jets(
            x,
            mask,
            pid=pid if self.pid else None,
            pid_dim=self.pid_dim,
            add_info=add_info if self.add_info else None,
            local_features=local_s,
            local_vectors=local_v,
            condition_embeds=condition_embeds,
            num_tokens=self.num_tokens,
            beam_spurion=self.beam_spurion,
            add_time_spurion=self.add_time_spurion,
            beam_mirror=self.beam_mirror,
            spurion_scale=self.spurion_scale,
            momentum_scale=self.momentum_scale,
            slim=self.slim,
            feature_dropout=self.feature_dropout,
            rest_frame=self.rest_frame,
            use_aux_scalars=self.aux_scalars,
        )
        mv_out, s_out = self.net(mv, scalars=s, **attn_mask_kwargs(mask))
        s_out = None if s_out is None else s_out * mask
        return mv_out * mask.unsqueeze(-1), s_out, mask, roles
