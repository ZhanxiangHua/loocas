"""The turbo engine: the same model, computed faster on one NVIDIA GPU. For forecasts only, not for training.

What makes it faster than the plain model:
  * Everything that depends only on the step length and the loop pass (modulation, LoRA, depth weights, gates) is computed once and
    merged into the weights (`FastStep.__init__`). The loop then has plain matrix products.
  * Constant inputs (orography, land-sea mask, location) are turned into fixed offsets, and sunlight is computed once for all members.
  * Small operations are joined into a few GPU kernels (kernels.py), and attention has a kernel for each GPU generation (attention.py).
  * Images keep their channels last, so nothing is transposed between convolutions.
  * In the full-resolution state, the 7x7 filters and their LayerNorm are one kernel, and the wide layer of the channel mixing never leaves
    the registers of the GPU.
  * A step is recorded once as a CUDA graph and then replayed without Python overhead.

The noise comes from the noise layers of the model itself. With the same seed and the same batch of members, the turbo engine and the
plain model therefore make the same forecast, up to rounding. All code in this file is our own.
"""
from __future__ import annotations

import math
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from loocas.config import HUMIDITY_INDEX
from loocas.data.stats import Normalizer
from loocas.inference.turbo import kernels as K
from loocas.inference.turbo.attention import attention, check_scores, pick_backend
from loocas.model.layers import Block, depth_of_pass, depth_weights
from loocas.model.network import Loocas
from loocas.model.sphere import sphere_pad
from loocas.rollout import past_hours

LOOPS = 4  # the highway kernel is written for the four passes of the released models


def _allow_custom_kernels_in_compile() -> None:
    """Tell torch.compile to call our kernels as they are. Without this, it spends minutes on describing them in a warning."""
    from torch._inductor.graph import get_layout_constraint_tag, tag_to_layout_constraint
    from torch._inductor.lowering import lowerings, make_fallback
    for name in dir(torch.ops.loocas):  # all kernels registered under "loocas::"
        packet = getattr(torch.ops.loocas, name)
        if isinstance(packet, torch._ops.OpOverloadPacket) and packet.default not in lowerings:
            tag = get_layout_constraint_tag(packet.default, with_default=True)
            make_fallback(packet.default, layout_constraint=tag_to_layout_constraint(tag), warn=False)


def merge_modulation(weight: torch.Tensor, bias: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Weight and bias of one linear layer that equals `linear(x * (1 + scale) + shift)`."""
    return weight * (1.0 + scale)[None, :], bias + weight @ shift


def interleave(x: torch.Tensor, group: int = 64) -> torch.Tensor:
    """Reorder the rows [all values, all gates] of the SwiGLU matrix to alternating groups of 64 values and 64 gates."""
    values, gates = (half.reshape(-1, group, *x.shape[1:]) for half in x.chunk(2))
    return torch.cat([values, gates], dim=1).reshape(x.shape)


def pad_to(x: torch.Tensor, size: int, dim: int) -> torch.Tensor:
    """Fill `x` with zeros up to `size` along `dim`. Matrix products are faster when sizes are multiples of 8 or 16."""
    missing = list(x.shape)
    missing[dim] = size - x.shape[dim]
    return torch.cat([x, x.new_zeros(missing)], dim=dim)


def patch_features(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """GELU features of 2x2 patches: (B, C, H, W) with weight (C, 6, 4) -> (B, tokens, 6 * C)."""
    b, c, h, w = x.shape
    patches = x.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, h * w // 4, c, 1, 4)
    return F.gelu((patches * weight).sum(-1) + bias).flatten(2)


class Constants(nn.Module):
    """A group of tensors that are moved and compiled together."""

    def __init__(self, **tensors: torch.Tensor) -> None:
        """Keep a contiguous copy of every tensor."""
        super().__init__()
        for name, x in tensors.items():  # the names become attributes
            self.keep(name, x)

    def keep(self, name: str, x: torch.Tensor, dtype: torch.dtype = torch.float32) -> None:
        """Store a copy as attribute `name`."""
        self.register_buffer(name, x.detach().to(dtype).clone().contiguous(), persistent=False)

    def keep_conv(self, name: str, weight: torch.Tensor, bias: Optional[torch.Tensor], dtype: torch.dtype) -> None:
        """Store a convolution with channels-last weights."""
        self.register_buffer(name + "_w", weight.detach().to(dtype).clone().to(memory_format=torch.channels_last), persistent=False)
        if bias is not None:
            self.keep(name + "_b", bias, dtype)


class FastStep(Constants):
    """One forecast step of a fixed length. States are physical values with the channels last: (members, H, W, 69), float32."""

    def __init__(self, model: Loocas, norm: Normalizer, step_hours: int, dtype: torch.dtype, backend: str) -> None:
        """Merge all weights for this step length."""
        super().__init__()
        c, self.dtype, self.backend = model.config, dtype, backend
        self.rows, self.columns, self.width, self.heads = model.rows, model.columns, c.width, c.heads
        self.head_dim, self.decoder_channels, self.grid_channels = c.width // c.heads, c.decoder_channels, c.grid_channels
        device = model.static_fields.device
        days = torch.full((1,), step_hours / 24.0, device=device)
        condition = model.step_embedder(days)
        self._bake_inputs(model, norm, step_hours)
        self._bake_attention(model)

        self.prelude = self._bake_block(model.core_a, model.prelude_modulation(condition), model.prelude_lora)
        self.coda = self._bake_block(model.core_b, model.coda_modulation(condition), model.coda_lora)
        self.pass_a, self.pass_b, self.passes = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        noise, highway, keys = model.loop_noise, model.loop_highway, []
        for r in range(LOOPS):  # the shared blocks get their own merged weights for every pass
            depth = depth_of_pass(r)
            w = depth_weights(depth, model.depth_centers)
            at_depth = lambda bases: torch.einsum("m,m...->...", w, bases)
            c_r = condition + model.depth_embedder(torch.full((1,), depth, device=device)) + at_depth(model.depth_condition)[None]
            self.pass_a.append(self._bake_block(model.core_a, model.core_a.modulation(c_r), None, c_r, depth, at_depth))
            self.pass_b.append(self._bake_block(model.core_b, model.core_b.modulation(c_r), None, c_r, depth, at_depth))
            keys.append(torch.einsum("m,mk->k", depth_weights(depth, highway.centers), highway.loop_keys))
            gate = torch.tanh(at_depth(model.stencil_gate)).flatten()
            mix = F.softmax(at_depth(noise.component_logits), 0) * noise.strength
            constants = Constants(dynamics_gate=torch.tanh(at_depth(model.dynamics_gate)).flatten(), thermo_gate=torch.tanh(at_depth(model.thermo_gate)).flatten(),
                                  stencil_w=model.stencil_conv.weight.flatten(1).T * gate, stencil_b=model.stencil_conv.bias * gate,
                                  noise_gain=noise.factor * (at_depth(noise.depth_gain) + noise.step_gain(days[None])[0]) * days.clamp_min(1e-3).sqrt())
            constants.keep("noise_w", torch.cat([m * noise.noise_proj.weight for m in mix], dim=1), dtype)  # mixes the draws and lifts them
            self.passes.append(constants)
        self.keep("highway_loop_keys", torch.stack(keys))
        self.keep("highway_gate", torch.tanh(highway.gate).flatten())
        self.keep("highway_k", highway.key_proj.weight, dtype)
        self.keep("highway_qk", torch.cat([highway.query_proj.weight, highway.key_proj.weight]), dtype)
        self.keep("coda_thermo_gate", torch.tanh(model.coda_thermo_gate).flatten())
        full = triton_width(c.width)
        self.keep("gate_down_w", pad_to(noise.gate_down.weight.T, full, 0), dtype)
        self.keep("gate_down_b", noise.gate_down.bias)
        self.keep("gate_up_w", pad_to(noise.gate_up.weight.T, full, 1), dtype)
        self.keep("gate_up_b", noise.gate_up.bias)
        self._bake_grid(model, condition)
        self._bake_decoder(model, condition, days)

    def _bake_grid(self, model: Loocas, condition: torch.Tensor) -> None:
        """The full-resolution state. Shift, scale and gate are merged into the two mixing layers of every block."""
        self.grid_passes, self.repeats = nn.ModuleList(), model.config.grid_state_repeats
        if not model.config.grid_state_channels:
            return
        # tokens hold the 4 pixels of a patch one after the other, each with all channels; in the plain model, the channels come first
        order = torch.arange(model.up.out_features, device=condition.device).view(-1, 4).T.flatten()
        self.keep("up_w", model.up.weight[order], self.dtype)
        self.keep("up_b", model.up.bias[order], self.dtype)
        self.keep("down_w", model.down.weight[:, order], self.dtype)
        self.keep("down_b", model.down.bias, self.dtype)
        for name, layer in (("grid_in", model.grid_in), ("grid_out", model.grid_out)):
            self.keep(name + "_w", layer.weight, self.dtype)
            self.keep(name + "_b", layer.bias, self.dtype)
        for r in range(LOOPS):  # every pass has its own filters
            blocks = nn.ModuleList()
            for block in model.grid_blocks:
                shift, scale, gate = block.modulation(condition)[0].chunk(3)
                w1, b1 = merge_modulation(block.mix_in.weight, block.mix_in.bias, shift, scale)
                gate = block.gate + gate
                out = Constants(filters=block.kernels[r].flatten(1).T, b1=b1, b2=block.mix_out.bias * gate)
                out.keep("w1", w1.T, self.dtype)
                out.keep("w2", block.mix_out.weight * gate[:, None], self.dtype)
                blocks.append(out)
            self.grid_passes.append(blocks)

    def _grid_pass(self, z: torch.Tensor, grid: torch.Tensor, blocks: nn.ModuleList) -> Tuple[torch.Tensor, torch.Tensor]:
        """`Loocas._grid_pass` of the plain model: (state at full resolution, tokens)."""
        grid = K.grid_enter(grid, F.linear(z.to(self.dtype), self.up_w, self.up_b))
        low = grid.to(self.dtype)
        for _ in range(self.repeats):
            for w in blocks:  # the same blocks in every repeat
                low = K.filter_norm(low, w.filters, self.dtype)
                if self.backend == "volta":  # Triton cannot use the matrix units of the V100, but PyTorch can
                    grid = grid + F.linear(F.gelu(F.linear(low, w.w1.T, w.b1.to(self.dtype))), w.w2, w.b2.to(self.dtype)).float()
                    low = grid.to(self.dtype)
                else:
                    grid, low = K.mix_channels(grid, low, w.w1, w.b1, w.w2, w.b2)
        grid, tokens = K.grid_leave(grid, self.dtype)
        return grid, z + F.linear(tokens, self.down_w, self.down_b).float()

    def _bake_inputs(self, model: Loocas, norm: Normalizer, step_hours: int) -> None:
        """Normalisation, stem and patch embedding. Channels: dynamics (state, change, static), then thermodynamics (state, change, static, sunlight)."""
        nd, nt, dtype = model.dynamics_index.numel(), model.thermo_index.numel(), self.dtype
        first_thermo = model.dynamics_channels
        varying = [*range(2 * nd), *range(first_thermo, first_thermo + 2 * nt)]
        static = [*range(2 * nd, first_thermo), first_thermo + 2 * nt]
        self.keep("dynamics_index", model.dynamics_index, torch.int32)
        self.keep("thermo_index", model.thermo_index, torch.int32)
        self.keep("pole_sign", model.pole_sign.flatten()[:2 * nd])
        self.keep("pole_offset", model.pole_offset.flatten()[:2 * nd])
        self.keep("mean", norm.mean.flatten())
        self.keep("inv_std", 1.0 / norm.std.flatten().double())
        self.keep("change_mean", norm.diff_mean[step_hours].flatten())
        self.keep("change_std", norm.diff_std[step_hours].flatten())
        self.keep("change_inv_std", 1.0 / norm.diff_std[step_hours].flatten().double())
        humid = torch.zeros(norm.mean.numel(), device=norm.mean.device)
        humid[HUMIDITY_INDEX] = 1
        self.keep("humid", humid, torch.uint8)

        weight, fields = model.stem_conv.conv.weight, model.static_fields
        statics = [fields[:, model.dynamics_static_index], fields[:, model.thermo_static_index]]
        self.keep_conv("stem", pad_to(weight[:, varying], 144, 1), None, dtype)
        self.keep("stem_static", F.conv2d(sphere_pad(torch.cat(statics, 1)), weight[:, static], model.stem_conv.conv.bias)[0].permute(1, 2, 0))

        n = model.config.patch_features
        w, b = model.patch_embed.weight.reshape(-1, n, 4), model.patch_embed.bias.reshape(-1, n)
        # the two variable groups: precompute what the constant fields add
        for name, layer, offset, count, x, size in (("dynamics", model.dynamics_embed, 0, 2 * nd, statics[0], 504), ("thermo", model.thermo_embed, first_thermo, 2 * nt, statics[1], 328)):
            mix, end = layer.weight.flatten(1), offset + count + x.shape[1]  # the static channels follow the varying ones
            self.keep(f"{name}_patch_w", w[offset:offset + count])
            self.keep(f"{name}_patch_b", b[offset:offset + count])
            self.keep(f"{name}_mix", pad_to(mix[:, :count * n], size, 1), dtype)
            self.keep(f"{name}_static", F.linear(patch_features(x, w[offset + count:end], b[offset + count:end]), mix[:, count * n:(end - offset) * n], layer.bias)[0])
        self.keep("stem_mix_w", model.stem_embed.weight.permute(0, 2, 3, 1).flatten(1), dtype)
        self.keep("stem_mix_b", model.stem_embed.bias, dtype)

        # What the loop is fed: LayerNorm and linear layer of [dynamics tokens, location]. The location half is constant except
        # for the mean and the standard deviation of the whole vector, so it can be prepared here (in float64).
        d = self.width
        location = model.location_embed(model.location.flatten(2).transpose(1, 2))[0].double()
        nw, nb, iw, ib = (x.double() for x in (model.dynamics_norm.weight, model.dynamics_norm.bias, model.dynamics_inject.weight, model.dynamics_inject.bias))
        self.keep("position", location + model.position[0])
        self.keep("location_sum", location.sum(-1))
        self.keep("location_sum2", (location * location).sum(-1))
        self.keep("dynamics_norm_w", nw[:d])
        self.keep("dynamics_norm_b", nb[:d])
        self.keep("inject_w", iw[:, :d], dtype)
        self.keep("inject_location", (location * nw[d:]) @ iw[:, d:].T)
        self.keep("inject_ones", nw[d:] @ iw[:, d:].T)
        self.keep("inject_b", ib + nb[d:] @ iw[:, d:].T)
        self.keep("thermo_inject_w", model.thermo_inject.weight, dtype)
        self.keep("thermo_inject_b", model.thermo_inject.bias, dtype)
        # copy weights and offsets of the layer norms
        for name, layer in (("token_norm", model.token_norm), ("thermo_norm", model.thermo_norm), ("stencil_norm", model.stencil_norm), ("gate_norm", model.loop_noise.gate_norm)):
            self.keep(name + "_w", layer.weight)
            self.keep(name + "_b", layer.bias)

    def _bake_attention(self, model: Loocas) -> None:
        """Rotation tables that include the RMS norm weights and, for queries, the scale of the softmax. Also the latitude tables."""
        cos, sin, half = model.rope.cos[0, 0], model.rope.sin[0, 0], self.head_dim // 2
        for name, block in (("a", model.core_a), ("b", model.core_b)):  # the two shared blocks
            check_scores(block.q_norm.weight, block.k_norm.weight, self.rows * self.columns)
            # one table for queries, one for keys
            for kind, p, factor in (("q", block.q_norm.weight, math.log2(math.e) / math.sqrt(self.head_dim)), ("k", block.k_norm.weight, 1.0)):
                self.keep(f"{kind}cos_{name}", p * cos * factor)
                self.keep(f"{kind}sin_{name}", torch.cat([p[half:], p[:half]]) * sin * factor)
            self.keep(f"latitude_scale_{name}", (1.0 + block.latitude_scale).reshape(self.rows, -1))
            self.keep(f"latitude_shift_{name}", block.latitude_shift.reshape(self.rows, -1))

    def _bake_block(self, block: Block, modulation: torch.Tensor, lora, condition: Optional[torch.Tensor] = None, depth: float = 0.0, at_depth=None) -> Constants:
        """Weights of a block with LoRA and modulation merged. `lora`: that of the prelude or coda; None for a pass of the loop."""
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation[0].chunk(6)
        layers = {"qkv": block.qkv, "attention_out": block.attention_out, "ffn_in": block.ffn_in, "ffn_out": block.ffn_out}
        if lora is None:
            w = {k: getattr(block, "lora_" + k).merged(layer.weight, depth) for k, layer in layers.items()}
        else:
            w = {k: getattr(lora, k).merged(layer.weight) for k, layer in layers.items()}
        qkv_w, qkv_b = merge_modulation(w["qkv"], block.qkv.bias, shift_a, scale_a)
        ffn_w, ffn_b = merge_modulation(w["ffn_in"], block.ffn_in.bias, shift_f, scale_f)
        out = Constants(gate_attention=gate_a, gate_ffn=gate_f)
        matrices = dict(qkv_w=qkv_w, qkv_b=qkv_b, out_w=w["attention_out"], out_b=block.attention_out.bias, ffn_in_w=interleave(ffn_w), ffn_in_b=interleave(ffn_b),
                        ffn_out_w=w["ffn_out"], ffn_out_b=block.ffn_out.bias)
        if lora is None:
            matrices.update(token_gate_w=block.token_gate.weight, token_gate_b=block.token_gate.bias + block.condition_gate(condition)[0])
            out.keep("anchor", torch.sigmoid(at_depth(block.kv_anchor)))
        for name, x in matrices.items():  # matrix products run in half precision
            out.keep(name, x, self.dtype)
        return out

    def _bake_decoder(self, model: Loocas, condition: torch.Tensor, days: torch.Tensor) -> None:
        """Both heads as one matrix, the full-resolution convolutions and the full-resolution noise."""
        heads = []
        for head in (model.coarse_head, model.decoder_head):  # coarse values, then channels of the full-resolution path
            shift, scale = head.modulation(condition)[0].chunk(2)
            heads.append(merge_modulation(head.linear.weight, head.linear.bias, shift, scale))
        self.fine_offset = 8 * math.ceil(heads[0][0].shape[0] / 8)
        self.keep("head_w", torch.cat([pad_to(heads[0][0], self.fine_offset, 0), heads[1][0]]), self.dtype)
        self.keep("head_b", torch.cat([pad_to(heads[0][1], self.fine_offset, 0), heads[1][1]]), self.dtype)
        stem, decoder, fuse, last = model.stem_block, model.decoder_block, model.decoder_fuse.conv, model.decoder_out.conv
        # the convolutions of the two residual blocks
        for name, conv in (("stem1", stem.conv1.conv), ("stem2", stem.conv2.conv), ("decoder1", decoder.conv1.conv), ("decoder2", decoder.conv2.conv)):
            self.keep_conv(name, conv.weight, conv.bias, self.dtype)
        self.keep_conv("fuse", fuse.weight[:, :self.decoder_channels + self.grid_channels], fuse.bias, self.dtype)  # sunlight is added later
        self.keep_conv("last", pad_to(last.weight, 72, 0), pad_to(last.bias, 72, 0), self.dtype)
        # copy weights and offsets of the group norms
        for name, layer in (("stem_gn", model.stem_norm), ("stem1_gn", stem.norm1), ("stem2_gn", stem.norm2), ("fuse_gn", model.decoder_norm), ("decoder1_gn", decoder.norm1), ("decoder2_gn", decoder.norm2)):
            self.keep(name + "_w", layer.weight)
            self.keep(name + "_b", layer.bias)
        noise = model.grid_noise
        for name, layer in (("grid_down", noise.gate_down), ("grid_up", noise.gate_up)):  # 1x1 convolutions are matrix products here
            self.keep(name + "_w", layer.weight.flatten(1), self.dtype)
            self.keep(name + "_b", layer.bias, self.dtype)
        self.keep("grid_noise_w", noise.noise_proj.weight.flatten(1), self.dtype)
        self.keep("grid_noise_gain", noise.factor * noise.strength * (noise.gain.flatten() + noise.step_gain(days[None])[0]) * days.clamp_min(1e-3).sqrt())

    def _conv(self, padded: torch.Tensor, name: str) -> torch.Tensor:
        """3x3 convolution of a padded image with the channels last."""
        out = F.conv2d(padded.permute(0, 3, 1, 2), getattr(self, name + "_w"), getattr(self, name + "_b", None))
        return out.permute(0, 2, 3, 1).contiguous()

    def _block(self, x: torch.Tensor, x_norm: torch.Tensor, gates: Optional[torch.Tensor], w: Constants, name: str, first: Optional[tuple], end: str, after: Optional[tuple] = None):
        """One Transformer block, `Block._run` of the plain model. The norm that follows it is computed on the way out.

        `end`: what comes next. "loop": the loop (RMS norm). "block": the next block, with token gates `after`. "stencil": a LayerNorm
        with weight and bias `after`. "decoder": nothing. Returns the results of that kernel and the first keys and values.
        """
        tables = [getattr(self, f"{t}_{name}") for t in ("qcos", "qsin", "kcos", "ksin")]
        q, k, v = K.qkv_rope(F.linear(x_norm, w.qkv_w, w.qkv_b), *tables, *(first or (None, None)), w.anchor if first else None, self.heads, self.head_dim)
        mixed = F.linear(attention(q, k, v, self.backend).reshape(x.shape), w.out_w, w.out_b)
        x, x_norm = K.residual_norm(x, mixed, w.gate_attention, gates, 0, self.dtype)
        h = K.swiglu_latitude(F.linear(x_norm, w.ffn_in_w, w.ffn_in_b), getattr(self, "latitude_scale_" + name), getattr(self, "latitude_shift_" + name), self.columns)
        h = F.linear(h, w.ffn_out_w, w.ffn_out_b)
        first = first or (k, v)
        if end == "block":
            return K.residual_norm_gate(x, h, w.gate_ffn, gates, 1, *after, self.dtype), first
        if end == "stencil":
            return K.residual_affine_norm(x, h, w.gate_ffn, gates, 1, *after, self.dtype), first
        return K.residual_only(x, h, w.gate_ffn, end == "loop", torch.float32 if end == "loop" else self.dtype), first

    def forward(self, now: torch.Tensor, before: torch.Tensor, stem_bias: torch.Tensor, thermo_bias: torch.Tensor, fuse_bias: torch.Tensor, loop_fields: Optional[torch.Tensor] = None,
                loop_style: Optional[torch.Tensor] = None, grid_fields: Optional[torch.Tensor] = None, grid_style: Optional[torch.Tensor] = None) -> torch.Tensor:
        """State after this step. `*_bias`: constant inputs and sunlight from `SunInputs`; the rest: noise, or None."""
        b, n, d, noisy = now.shape[0], self.rows * self.columns, self.width, loop_fields is not None
        inputs = (now, before, self.mean, self.inv_std, self.change_mean, self.change_inv_std, self.dynamics_index, self.thermo_index)

        # Stem at full resolution
        padded = K.stem_pad(*inputs, self.pole_sign, self.pole_offset, self.dtype, 144)
        skip, padded = K.group_norm_gelu_pad(self._conv(padded, "stem"), self.stem_gn_w, self.stem_gn_b, stem_bias, None, None, self.dtype, True, True)
        _, padded = K.group_norm_gelu_pad(self._conv(padded, "stem1"), self.stem1_gn_w, self.stem1_gn_b, None, None, None, self.dtype, False, True)
        features, _ = K.group_norm_gelu_pad(self._conv(padded, "stem2"), self.stem2_gn_w, self.stem2_gn_b, None, None, skip, self.dtype, True, False)

        # Tokens, and what the loop is fed at every pass
        dynamics, thermo = K.stem_patches(*inputs, self.dynamics_patch_w, self.dynamics_patch_b, self.thermo_patch_w, self.thermo_patch_b, self.dtype, 328)
        dynamics = F.linear(dynamics, self.dynamics_mix).float() + self.dynamics_static
        thermo = F.linear(thermo, self.thermo_mix).float() + thermo_bias
        patches = features.view(b, self.rows, 2, self.columns, 2, -1).permute(0, 1, 3, 2, 4, 5).reshape(b, n, -1).to(self.dtype)
        tokens = dynamics + thermo + F.linear(patches, self.stem_mix_w, self.stem_mix_b).float()
        x = F.layer_norm(tokens, (d,), self.token_norm_w, self.token_norm_b, 1e-6) + self.position
        half, moments = K.half_norm(dynamics, self.location_sum, self.location_sum2, self.dynamics_norm_w, self.dynamics_norm_b, self.dtype)
        inject = F.linear(half, self.inject_w).float() + moments[..., 0:1] * self.inject_location - moments[..., 1:2] * self.inject_ones + self.inject_b
        thermo = F.linear(F.layer_norm(thermo, (d,), self.thermo_norm_w, self.thermo_norm_b, 1e-6).to(self.dtype), self.thermo_inject_w, self.thermo_inject_b).float()

        start, _ = self._block(x, F.layer_norm(x, (d,), eps=1e-6).to(self.dtype), None, self.prelude, "a", None, "loop")
        z, first_a, first_b, states = start, None, None, []
        if len(self.grid_passes):
            grid = F.rms_norm(F.linear(features.to(self.dtype), self.grid_in_w, self.grid_in_b).float(), (self.grid_in_w.shape[0],), eps=1e-6)
        for r, (a, b_, p) in enumerate(zip(self.pass_a, self.pass_b, self.passes)):  # the loop: the same two blocks, four times
            if len(self.grid_passes):
                grid, z = self._grid_pass(z, grid, self.grid_passes[r])
            h, h_norm, gates = K.inject_norm_gate(z, inject, thermo, p.dynamics_gate, p.thermo_gate, a.token_gate_w, a.token_gate_b, self.dtype)
            (h, h_norm, gates), first_a = self._block(h, h_norm, gates, a, "a", first_a, "block", (b_.token_gate_w, b_.token_gate_b))
            (h, h_norm), first_b = self._block(h, h_norm, gates, b_, "b", first_b, "stencil", (self.stencil_norm_w, self.stencil_norm_b))
            z = K.sphere_stencil(h, h_norm, p.stencil_w, p.stencil_b, self.rows, self.columns, not noisy)
            if noisy:
                z = K.noise_gate_norm(z, F.linear(loop_fields, p.noise_w), self.gate_norm_w, self.gate_norm_b, self.gate_down_w, self.gate_down_b,
                                      self.gate_up_w, self.gate_up_b, loop_style * p.noise_gain)
            states.append(z)

        keys = [F.linear(s.to(self.dtype), self.highway_k) for s in (start, *states[:-1])]
        last = F.linear(z.to(self.dtype), self.highway_qk)
        x, x_norm = K.highway_norm(start, *states, thermo, *keys, last, self.highway_loop_keys, self.highway_gate, self.coda_thermo_gate, self.dtype)
        x, _ = self._block(x, x_norm, None, self.coda, "b", None, "decoder")

        # Decoder at full resolution
        if noisy:
            gate = F.linear(F.silu(F.linear(features.to(self.dtype), self.grid_down_w, self.grid_down_b)), self.grid_up_w, self.grid_up_b).float()
            features = features + F.linear(grid_fields, self.grid_noise_w).float() * (grid_style * self.grid_noise_gain)[:, None, None, :] * (1.0 + torch.tanh(gate))
        if len(self.grid_passes):
            features = features + F.linear(grid.to(self.dtype), self.grid_out_w, self.grid_out_b).float()
        heads = F.linear(x, self.head_w, self.head_b)
        padded = K.upsample_concat_pad(heads, features, self.fine_offset, self.decoder_channels, self.dtype)
        skip, padded = K.group_norm_gelu_pad(self._conv(padded, "fuse"), self.fuse_gn_w, self.fuse_gn_b, fuse_bias, None, None, self.dtype, True, True)
        _, padded = K.group_norm_gelu_pad(self._conv(padded, "decoder1"), self.decoder1_gn_w, self.decoder1_gn_b, None, None, None, self.dtype, False, True)
        _, padded = K.group_norm_gelu_pad(self._conv(padded, "decoder2"), self.decoder2_gn_w, self.decoder2_gn_b, None, None, skip, self.dtype, False, True)
        return K.state_update(now, heads, self._conv(padded, "last"), self.change_std, self.change_mean, self.humid)


def triton_width(width: int) -> int:
    """The next power of two: 448 -> 512."""
    return 1 << (width - 1).bit_length()


class SunInputs(Constants):
    """What sunlight adds to the first convolution, to the thermodynamics tokens and to the decoder, for all steps of a forecast."""

    def __init__(self, model: Loocas, dtype: torch.dtype) -> None:
        """Keep the parts of three layers that read the five sunlight channels."""
        super().__init__()
        n, first = model.config.patch_features, model.dynamics_channels + 2 * model.thermo_index.numel() + model.thermo_static_index.numel()
        self.dtype, self.sunlight = dtype, model.sunlight
        self.keep("stem_w", model.stem_conv.conv.weight[:, first:], dtype)
        self.keep("fuse_w", model.decoder_fuse.conv.weight[:, model.config.decoder_channels + model.config.grid_channels:], dtype)
        self.keep("patch_w", model.patch_embed.weight.reshape(-1, n, 4)[first:])
        self.keep("patch_b", model.patch_embed.bias.reshape(-1, n)[first:])
        self.keep("mix_w", model.thermo_embed.weight.flatten(1)[:, (first - model.dynamics_channels) * n:], dtype)

    def forward(self, t0_hours: torch.Tensor, steps: Sequence[Tuple[int, int]], fast: FastStep) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Three tensors whose first dimension is the forecast step. The constant inputs in `fast` are already added."""
        end = t0_hours.view(-1)[0] + torch.tensor([lead for _, lead in steps], dtype=torch.float64, device=t0_hours.device)
        length = torch.tensor([dt for dt, _ in steps], dtype=torch.float64, device=t0_hours.device)
        sun = self.sunlight(end - length, end)
        padded = sphere_pad(sun).to(self.dtype)
        stem, fuse = (F.conv2d(padded, w).float().permute(0, 2, 3, 1).contiguous() for w in (self.stem_w, self.fuse_w))
        patches = F.linear(patch_features(sun, self.patch_w, self.patch_b).to(self.dtype), self.mix_w).float()
        return stem + fast.stem_static, patches + fast.thermo_static, fuse


class TurboEngine:
    """Fast forecasts with a trained model. `run` yields the same values as `loocas.rollout.rollout`."""

    def __init__(self, model: Loocas, norm: Normalizer, dtype: Optional[torch.dtype] = None, backend: Optional[str] = None, compiled: bool = True, record: bool = True) -> None:
        """`dtype`, `backend`: chosen for the GPU by default. `compiled`: use torch.compile. `record`: use CUDA graphs.

        The first forecast with a new number of members compiles and records both step lengths, which takes a while.
        """
        assert torch.cuda.is_available(), "the turbo engine needs an NVIDIA GPU; use engine='standard' instead"
        assert model.config.loops == LOOPS, "the turbo engine is written for four loops"
        self.device = norm.mean.device
        with torch.cuda.device(self.device):  # Triton and the CUDA kernels work on the current GPU, not on the GPU of their inputs
            self.dtype = dtype or (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16)
            self.backend, self.model, self.record = backend or pick_backend(self.dtype), model, record
            self.graphs: Dict[tuple, tuple] = {}
            self.pool = torch.cuda.graph_pool_handle() if record else None
            self.stream = torch.cuda.Stream() if record else None  # PyTorch's own recording stream stays on the first GPU of the process
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                self.steps = {dt: FastStep(model, norm, dt, self.dtype, self.backend).eval() for dt in (12, 24)}
                self.sun = SunInputs(model, self.dtype)
            self.functions = self.steps
            if compiled:
                _allow_custom_kernels_in_compile()
                self.functions = {dt: torch.compile(step, fullgraph=True, dynamic=False) for dt, step in self.steps.items()}

    def _noise(self, members: int, generator: Optional[torch.Generator]) -> List[torch.Tensor]:
        """New noise for one step, drawn by the noise layers of the model in the same order as in the plain model."""
        loop, grid = self.model.loop_noise, self.model.grid_noise
        loop_fields, loop_style = loop.draw(members, 1, False, generator, torch.float32)
        grid_fields, grid_style = grid.draw(members, 1, False, generator, torch.float32)
        return [loop_fields.permute(1, 2, 0, 3).flatten(2).to(self.dtype).contiguous(), loop.style_proj(loop_style),
                grid_fields.permute(0, 2, 3, 1).to(self.dtype).contiguous(), grid.style_proj(grid_style)]

    def _step(self, dt: int, inputs: List[torch.Tensor]) -> torch.Tensor:
        """Run one step on the GPU of the model."""
        with torch.cuda.device(self.device):
            return self._step_on_current(dt, inputs)

    def _step_on_current(self, dt: int, inputs: List[torch.Tensor]) -> torch.Tensor:
        """Run one step, through a recorded graph if possible. A graph has fixed memory for its inputs and its result."""
        if not self.record:
            return self.functions[dt](*inputs)
        key = (dt, len(inputs), inputs[0].shape[0])
        if key not in self.graphs:
            fixed = [x.clone() for x in inputs]
            for _ in range(2):  # compile before recording
                self.functions[dt](*fixed)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool, stream=self.stream):
                result = self.functions[dt](*fixed)
            self.graphs[key] = graph, fixed, result
        graph, fixed, result = self.graphs[key]
        for target, x in zip(fixed, inputs):  # hand over the inputs
            target.copy_(x)
        graph.replay()
        return result.clone()

    @torch.no_grad()
    def run(self, observed: Mapping[int, torch.Tensor], t0_hours: torch.Tensor, steps: Sequence[Tuple[int, int]], members: int = 0,
            generator: Optional[torch.Generator] = None) -> Iterator[Tuple[int, torch.Tensor]]:
        """Yield (lead time in hours, physical states (members, 69, H, W)) for one start time. Arguments as in `rollout`.

        With members=0, `observed` may hold several states (B, 69, H, W) for the same start time, such as perturbed initial states.
        """
        with torch.amp.autocast("cuda", enabled=False):
            history = {h: observed[h].permute(0, 2, 3, 1).expand(members or observed[h].shape[0], -1, -1, -1).contiguous() for h in past_hours(steps)}
            sun, now = self.sun(t0_hours, steps, self.steps[12]), 0
            for i, (dt, lead) in enumerate(steps):  # one call per forecast step
                noise = self._noise(members, generator) if members else []
                history[lead] = self._step(dt, [history[now], history[now - dt], *(x[i] for x in sun), *noise])
                now = lead
                for h in [h for h in history if h < lead - 24]:  # no later step looks back more than 24 hours
                    del history[h]
                yield lead, history[lead].permute(0, 3, 1, 2).contiguous()
