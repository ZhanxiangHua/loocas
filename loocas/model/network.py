"""Loocas: a 9.9M-parameter looped neural network for global weather forecasts, with or without noise.

One forecast step:

    state, change, sunlight, orography
      -> stem (full resolution) and 2x2 patches (8,192 tokens)
      -> prelude                                 core block A with its own LoRA
      -> [ ConvNeXt blocks at full resolution -> core block A -> core block B -> 3x3 stencil -> + noise -> RMS norm ]  x K = 4
      -> loop highway -> coda                    core block B with its own LoRA
      -> decoder (full resolution, + noise)
      -> normalised change over the next 12 or 24 hours

The loop refines two states: the tokens, and features at full resolution (grid_state.py). With `grid_state_channels=0` it has only the
tokens, as in the first version of Loocas.

Where to find the parts of the paper (the names in the code are also the names in the checkpoints):

    entry block, exit block       prelude_*, coda_*          reuse core_a and core_b with their own LoRA and modulation
    Transformer blocks A and B    core_a, core_b             layers.Block, corrections per pass: layers.DepthLoRA
    state at full resolution      grid_in, up, grid_blocks, down, grid_out      grid_state.py
    input added at every pass     dynamics_*, thermo_*
    3x3 convolution on tokens     stencil_*
    weighted mean of the passes   loop_highway               layers.LoopHighway
    noise layer                   loop_noise, grid_noise     noise.py

Shapes: B forecasts (members x starts), N = 64 * 128 = 8,192 tokens, d = 448 channels per token, H x W = 128 x 256 grid cells.
Images are (B, C, H, W), tokens (B, N, d), and the state at full resolution is (B, H, W, 192).

Where the ideas come from:
  * tokens per variable group, prediction of the normalised change, step length as a condition: Stormer
    (https://github.com/tung-nd/stormer).
  * prelude, repeated core and coda, RMS norm after every pass, random number of loops (first version only):
    Huginn (Geiping et al. 2025, https://arxiv.org/abs/2502.05171, https://github.com/seal-rg/recurrent-pretraining).
    The first looped Transformer is the Universal Transformer (https://arxiv.org/abs/1807.03819).
  * feeding the input again at every pass: Loopback (https://arxiv.org/abs/2611.07226).
  * separate paths for dynamics and thermodynamics: Sonny / StepsNet (https://arxiv.org/abs/2603.21284).
All code in this file is our own.
"""
from __future__ import annotations

from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from loocas.config import (DYNAMICS_INDEX, DYNAMICS_STATIC_INDEX, GRID_LAT, GRID_LON, NUM_SOLAR, STATIC_VARS, THERMO_INDEX,
                           THERMO_STATIC_INDEX, VARIABLES, WIND_INDEX, ModelConfig)
from loocas.model.grid_state import ConvBlock, exchange
from loocas.model.layers import (Block, BlockLoRA, LoopHighway, LowRankAdaLN, ModulatedHead, ScalarEmbedder, SphereRoPE, depth_of_pass,
                                 depth_weights, init_weight, rms_norm, sincos_2d)
from loocas.model.noise import GridNoise, LoopNoise
from loocas.model.solar import Sunlight
from loocas.model.sphere import SphereConv, SphereResBlock, sphere_pad, upsample_2x

NUM_VARS = len(VARIABLES)


class Loocas(nn.Module):
    """The network. `forward` makes one step; `loocas.rollout.rollout` chains steps into a forecast.

    The deterministic and the ensemble model are the same network. The deterministic checkpoint is run with `members=0`.
    """

    def __init__(self, config: ModelConfig = ModelConfig()) -> None:
        """Build the network with initial weights. Use `loocas.model.checkpoint.load_model` for trained ones."""
        super().__init__()
        self.config = c = config
        d, self.rows, self.columns = c.width, GRID_LAT // c.patch, GRID_LON // c.patch
        self.checkpoint_blocks = False                    # recompute the Transformer blocks in the backward pass to save memory
        self.recompute_grid = False                       # the same for the work at full resolution

        # The 147 input channels in two groups: state and last change of every variable, constant fields, sunlight
        self.dynamics_channels = 2 * len(DYNAMICS_INDEX) + len(DYNAMICS_STATIC_INDEX)          # 87: wind, geopotential, pressure, orography
        self.thermo_channels = 2 * len(THERMO_INDEX) + len(THERMO_STATIC_INDEX) + NUM_SOLAR    # 60: temperature, humidity, land, sunlight
        channels = self.dynamics_channels + self.thermo_channels
        groups = {"dynamics_index": DYNAMICS_INDEX, "thermo_index": THERMO_INDEX,
                  "dynamics_static_index": DYNAMICS_STATIC_INDEX, "thermo_static_index": THERMO_STATIC_INDEX}
        for name, index in groups.items():                # positions of the variables of each group
            self.register_buffer(name, torch.tensor(index), persistent=False)

        # Wind changes sign across the poles (see sphere.py). The wind channels of the state and of its last change:
        wind = [i for i, v in enumerate(DYNAMICS_INDEX) if v in WIND_INDEX]
        sign = torch.ones(1, channels, 1, 1)
        sign[0, wind + [len(DYNAMICS_INDEX) + i for i in wind]] = -1.0
        self.register_buffer("pole_sign", sign, persistent=False)
        self.register_buffer("pole_offset", torch.zeros(1, channels, 1, 1), persistent=False)  # filled by set_normalization
        self.register_buffer("static_fields", torch.zeros(1, len(STATIC_VARS), GRID_LAT, GRID_LON))
        self.sunlight = Sunlight()
        self.rope = SphereRoPE(self.rows, self.columns, d // c.heads)

        # Stem: features of every grid cell
        self.stem_conv, self.stem_norm = SphereConv(channels, c.grid_channels), nn.GroupNorm(8, c.grid_channels)
        self.stem_block = SphereResBlock(c.grid_channels)

        # Tokens: each input channel has its own small patch embedding, then each variable group is mixed
        self.patch_embed = nn.Conv2d(channels, channels * c.patch_features, kernel_size=c.patch, stride=c.patch, groups=channels)
        self.dynamics_embed = nn.Conv2d(self.dynamics_channels * c.patch_features, d, kernel_size=1)
        self.thermo_embed = nn.Conv2d(self.thermo_channels * c.patch_features, d, kernel_size=1)
        self.stem_embed = nn.Conv2d(c.grid_channels, d, kernel_size=c.patch, stride=c.patch)
        self.token_norm = nn.LayerNorm(d, eps=1e-6)
        position = torch.from_numpy(sincos_2d(d, self.rows, self.columns).astype("float32")).unsqueeze(0)
        self.register_buffer("position", position, persistent=False)
        self.location = nn.Parameter(torch.zeros(1, c.location_channels, self.rows, self.columns))
        self.location_embed = nn.Linear(c.location_channels, d, bias=False)
        self.step_embedder = ScalarEmbedder(d, c.embedder_width)

        # Loop: two shared blocks. The entry block is A and the exit block is B, each with a LoRA and a modulation of its own.
        # What changes from pass to pass is a smooth function of the depth: a weighted mean of `depth_bases` learned values.
        centers = torch.linspace(0.15, 0.92, c.depth_bases, dtype=torch.float32)
        self.register_buffer("depth_centers", centers.clone(), persistent=False)
        block = lambda: Block(d, c.heads, c.ffn_width, self.rows, c.modulation_rank, c.core_lora_rank, centers)
        self.core_a, self.core_b = block(), block()
        self.prelude_lora, self.prelude_modulation = BlockLoRA(d, c.ffn_width, c.end_lora_rank), LowRankAdaLN(d, c.modulation_rank, 6 * d)
        self.coda_lora, self.coda_modulation = BlockLoRA(d, c.ffn_width, c.end_lora_rank), LowRankAdaLN(d, c.modulation_rank, 6 * d)
        # tells the blocks which pass they are in
        self.depth_embedder = ScalarEmbedder(d, c.embedder_width)
        self.depth_condition = nn.Parameter(torch.zeros(c.depth_bases, d))
        # the input that is added again at every pass, with a gate for each group of variables
        self.dynamics_norm, self.dynamics_inject = nn.LayerNorm(2 * d, eps=1e-6), nn.Linear(2 * d, d)
        self.dynamics_gate = nn.Parameter(torch.zeros(c.depth_bases, 1, 1, d))
        self.thermo_norm, self.thermo_inject = nn.LayerNorm(d, eps=1e-6), nn.Linear(d, d)
        self.thermo_gate = nn.Parameter(torch.zeros(c.depth_bases, 1, 1, d))
        self.coda_thermo_gate = nn.Parameter(torch.zeros(1, 1, d))
        # 3x3 convolution on the tokens, and the weighted mean of all passes
        self.stencil_norm, self.stencil_conv = nn.LayerNorm(d, eps=1e-6), nn.Conv2d(d, d, kernel_size=3, groups=d)
        self.stencil_gate = nn.Parameter(torch.zeros(c.depth_bases, d, 1, 1))
        self.loop_highway = LoopHighway(d, centers)

        # The loop's second state, at full resolution
        g = c.grid_state_channels
        if g:
            self.grid_in, self.grid_out = nn.Linear(c.grid_channels, g), nn.Linear(g, c.grid_channels)
            self.up, self.down = nn.Linear(d, c.patch * c.patch * g), nn.Linear(c.patch * c.patch * g, d)
            self.grid_blocks = nn.ModuleList(ConvBlock(g, d, c.loops) for _ in range(c.grid_state_blocks))

        # Decoder: a coarse path (2x2 values per token) plus a full-resolution path with the stem as skip connection
        self.coarse_head = ModulatedHead(d, c.patch * c.patch * NUM_VARS, c.modulation_rank)
        self.decoder_head = ModulatedHead(d, c.decoder_channels, c.modulation_rank)
        self.decoder_fuse = SphereConv(c.decoder_channels + c.grid_channels + NUM_SOLAR, c.decoder_channels)
        self.decoder_norm = nn.GroupNorm(8, c.decoder_channels)
        self.decoder_block = SphereResBlock(c.decoder_channels)
        self.decoder_out = SphereConv(c.decoder_channels, NUM_VARS)

        # Noise for the ensemble
        self.loop_noise = LoopNoise(d, centers, self.rows, self.columns, c.noise_channels, c.noise_components, c.style_dim,
                                    c.noise_gate_rank, c.noise_factor, c.loop_noise_spectrum)
        self.grid_noise = GridNoise(c.grid_channels, GRID_LAT, GRID_LON, c.grid_noise_channels, c.grid_style_dim,
                                    c.noise_gate_rank, c.noise_factor, c.grid_noise_spectrum)
        self.reset()

    # ---- set-up --------------------------------------------------------------------------------------------------------
    def reset(self) -> None:
        """Initial weights. The first prediction of the untrained network is exactly "no change"."""
        for m in self.modules():                          # default for all linear and convolution layers
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                init_weight(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for block in (self.core_a, self.core_b):          # the two shared blocks
            block.reset()
        # adaLN starts at zero
        for modulation in (self.prelude_modulation, self.coda_modulation, self.coarse_head.modulation, self.decoder_head.modulation):
            modulation.reset()
        init_weight(self.location)
        init_weight(self.depth_condition)
        init_weight(self.dynamics_inject.weight, 0.01)
        init_weight(self.thermo_inject.weight, 0.01)
        with torch.no_grad():
            self.dynamics_gate.fill_(0.08)
            self.stencil_gate.fill_(0.08)
            self.thermo_gate.copy_(torch.linspace(0.02, 0.20, len(self.thermo_gate)).view(-1, 1, 1, 1))
            self.coda_thermo_gate.fill_(0.15)
        silent = [self.stencil_conv, self.coarse_head.linear, self.decoder_out.conv]
        if self.config.grid_state_channels:               # at the start, the second state has no influence on the rest
            silent += [self.grid_out, self.down]
            for block in self.grid_blocks:
                block.reset()
        for layer in silent:                              # zero output at the start
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.loop_noise.reset()
        self.grid_noise.reset()

    @torch.no_grad()
    def set_normalization(self, state_mean: torch.Tensor, state_std: torch.Tensor) -> None:
        """Tell the padding what zero wind is in normalised units. Needed once before use; both arguments have 69 values."""
        mean, std = state_mean.double().flatten().cpu(), state_std.double().flatten().cpu()
        for i, v in enumerate(DYNAMICS_INDEX):            # the last change of the wind needs no offset
            if v in WIND_INDEX:
                self.pole_offset[0, i] = float(-2.0 * mean[v].item() / std[v].item())

    def noise_parameters(self) -> List[nn.Parameter]:
        """The parameters of the two noise layers; all others belong to the deterministic model."""
        return [*self.loop_noise.parameters(), *self.grid_noise.parameters()]

    # ---- one forecast step ---------------------------------------------------------------------------------------------
    def _recompute(self, f, *args):
        """Call f(*args), without storing its activations if `checkpoint_blocks` is on."""
        if self.checkpoint_blocks and self.training and torch.is_grad_enabled():
            return checkpoint(f, *args, use_reentrant=False)
        return f(*args)

    def _grid_pass(self, r: int, z: torch.Tensor, grid: torch.Tensor, condition: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """The work at full resolution at the beginning of pass r. Returns both states."""
        assert r < self.config.loops, "every pass has its own filters"
        return exchange(grid, z, self.up, self.down, self.grid_blocks, self.config.grid_state_repeats, condition, r)

    def _encode(self, state: torch.Tensor, change: torch.Tensor, step_hours: torch.Tensor, t_hours: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """The input layers. Returns

        features         (B, 64, H, W) features of every grid cell
        sunlight         (B, 5, H, W)
        x0               (B, N, d) tokens, the input of the entry block
        condition        (B, d) the step length as a vector
        inject_dynamics, inject_thermo   (B, N, d) what is added to the tokens at every pass, one for each group of variables
        """
        b = state.shape[0]
        # all 147 channels, first the dynamics group, then the thermodynamics group
        sunlight = self.sunlight(t_hours, t_hours + step_hours, dtype=state.dtype)
        static = self.static_fields.expand(b, -1, -1, -1).to(dtype=state.dtype)
        dynamics = [state.index_select(1, self.dynamics_index), change.index_select(1, self.dynamics_index),
                    static.index_select(1, self.dynamics_static_index)]
        thermo = [state.index_select(1, self.thermo_index), change.index_select(1, self.thermo_index),
                  static.index_select(1, self.thermo_static_index), sunlight]
        x = torch.cat(dynamics + thermo, dim=1)

        # every grid cell
        features = self.stem_block(F.gelu(self.stem_norm(self.stem_conv(x, self.pole_sign, self.pole_offset))))
        tokens = lambda y: y.flatten(2).transpose(1, 2)   # (B, C, h, w) -> (B, h * w, C)

        # patches of 2x2 cells: every channel by itself, then the channels of each group together
        patches = F.gelu(self.patch_embed(x))
        split = self.dynamics_channels * self.config.patch_features
        dynamics_tokens, thermo_tokens = tokens(self.dynamics_embed(patches[:, :split])), tokens(self.thermo_embed(patches[:, split:]))
        from_stem = tokens(self.stem_embed(features))
        location = self.location_embed(tokens(self.location))
        x0 = self.token_norm(dynamics_tokens + thermo_tokens + from_stem) + self.position.to(dtype=dynamics_tokens.dtype) + location

        condition = self.step_embedder(step_hours.float() / 24.0)
        inject_dynamics = self.dynamics_inject(self.dynamics_norm(torch.cat([dynamics_tokens, location.expand(b, -1, -1)], dim=-1)))
        inject_thermo = self.thermo_inject(self.thermo_norm(thermo_tokens))
        return features, sunlight, x0, condition, inject_dynamics, inject_thermo

    def _loop_pass(self, r: int, z: torch.Tensor, condition: torch.Tensor, inject_dynamics: torch.Tensor, inject_thermo: torch.Tensor,
                   first: Optional[tuple], step_days: torch.Tensor, noise: Optional[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, tuple]:
        """The work on tokens in pass r = 0, 1, 2, 3. Returns the new tokens (B, N, d) and `first`.

        first   keys and values of both blocks in pass 0, which later passes mix with their own; None in pass 0
        noise   random fields and style vectors of this forecast step; None without noise
        """
        b, n, d = z.shape
        depth = depth_of_pass(r)
        w = depth_weights(depth, self.depth_centers)
        at_depth = lambda bases: torch.einsum("m,m...->...", w.to(bases.dtype), bases)    # value of a learned function at this depth

        # 1. add the input again
        gate_dynamics, gate_thermo = torch.tanh(at_depth(self.dynamics_gate)), torch.tanh(at_depth(self.thermo_gate))
        h = z + gate_dynamics.to(dtype=z.dtype) * inject_dynamics + gate_thermo.to(dtype=z.dtype) * inject_thermo

        # 2. Transformer blocks A and B; the condition c holds the step length and the depth of this pass
        c = condition + self.depth_embedder(torch.full((b,), depth, device=z.device, dtype=torch.float32))
        c = c + at_depth(self.depth_condition).unsqueeze(0).to(dtype=condition.dtype)
        # `first_a` and `first_b` must keep their values: a recomputed block runs again in the backward pass and reads them then
        first_a, first_b = first if first is not None else (None, None)
        h, kv_a = self._recompute(lambda x_, c_: self.core_a.loop_pass(x_, c_, self.rope, depth, w, first_a), h, c)
        z, kv_b = self._recompute(lambda x_, c_: self.core_b.loop_pass(x_, c_, self.rope, depth, w, first_b), h, c)

        # 3. a 3x3 convolution on the grid of tokens: exchange with the direct neighbours
        grid = self.stencil_norm(z).transpose(1, 2).reshape(b, d, self.rows, self.columns)
        local = self.stencil_conv(sphere_pad(grid, 1))
        gate_stencil = torch.tanh(at_depth(self.stencil_gate).unsqueeze(0))
        z = z + (gate_stencil.to(dtype=local.dtype) * local).flatten(2).transpose(1, 2)

        # 4. noise, then rescale the tokens to a root mean square of 1
        if noise is not None:
            z = z + self.loop_noise(z, w, step_days, *noise)
        return rms_norm(z), (kv_a, kv_b)

    def _unpatch(self, x: torch.Tensor) -> torch.Tensor:
        """(B, tokens, 2 * 2 * variables) -> (B, variables, H, W)."""
        b, p = x.shape[0], self.config.patch
        x = x.reshape(b, self.rows, self.columns, p, p, NUM_VARS)
        return torch.einsum("bhwpqc->bchpwq", x).reshape(b, NUM_VARS, GRID_LAT, GRID_LON)

    def _decode(self, x: torch.Tensor, condition: torch.Tensor, features: torch.Tensor, sunlight: torch.Tensor,
                grid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Tokens and full-resolution features -> normalised change of all variables. `grid`: the second state after the loop."""
        if grid is not None:
            features = features + self.grid_out(grid).permute(0, 3, 1, 2)
        # coarse path: every token gives the values of its 2x2 cells
        coarse = self._unpatch(self.coarse_head(x, condition))
        # fine path: tokens brought to full resolution, together with the features of every cell
        up = self.decoder_head(x, condition).transpose(1, 2).reshape(x.shape[0], self.config.decoder_channels, self.rows, self.columns)
        up = upsample_2x(up)
        h = F.gelu(self.decoder_norm(self.decoder_fuse(torch.cat([up, features, sunlight], dim=1))))
        return coarse + self.decoder_out(self.decoder_block(h))

    def forward(self, state: torch.Tensor, change: torch.Tensor, step_hours: torch.Tensor, t_hours: torch.Tensor, loops: Optional[int] = None,
                members: int = 0, paired: bool = False, generator: Optional[torch.Generator] = None, grad_loops: Optional[int] = None,
                auxiliary: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Predict the normalised change over the next `step_hours`.

        state      (B, 69, H, W) normalised state now
        change     (B, 69, H, W) normalised change over the previous `step_hours`
        step_hours (B,) 12 or 24
        t_hours    (B,) time of `state` in hours since 1970-01-01 00 UTC
        loops      number of loop passes; default 4, and at most 4 with a full-resolution state
        members    0 = no noise. M > 0 = the batch holds M members of B / M starts (all first members first), with noise
        paired     members 2k and 2k + 1 get opposite noise (used in training only)
        grad_loops train only through the last `grad_loops` passes
        auxiliary  also return a prediction from the middle of the loop (first training stage)
        """
        loops = loops or self.config.loops
        training = self.training and torch.is_grad_enabled()
        assert not training or loops >= 2, "one loop would leave some parameters without a gradient"

        # 1. input layers
        features, sunlight, x0, condition, inject_dynamics, inject_thermo = self._encode(state, change, step_hours, t_hours)
        step_days = (step_hours.float() / 24.0).view(-1, 1)

        # 2. entry block: block A with its own LoRA and modulation
        entry = lambda x_, c_: self.core_a.end_pass(x_, c_, self.rope, self.prelude_lora, self.prelude_modulation)
        start = rms_norm(self._recompute(entry, x0, condition))

        # 3. random numbers of this forecast step; all passes use the same ones
        noise = None
        if members and self.loop_noise.strength:
            assert state.shape[0] % members == 0, "the batch must hold every member of every start"
            noise = self.loop_noise.draw(members, state.shape[0] // members, paired, generator, start.dtype)

        # 4. the loop. It refines the tokens `z` and the state at full resolution `grid`; `passes` keeps the tokens after every pass
        z, first, passes, depths = start, None, [], []
        grid = rms_norm(self.grid_in(features.permute(0, 2, 3, 1))) if self.config.grid_state_channels else None
        first_trained = max(0, loops - grad_loops) if training and grad_loops else 0
        for r in range(loops):                            # the same blocks, K times
            with torch.set_grad_enabled(torch.is_grad_enabled() and r >= first_trained):
                # first every grid cell, then the tokens
                if grid is not None and self.recompute_grid and torch.is_grad_enabled():
                    grid, z = checkpoint(self._grid_pass, r, z, grid, condition, use_reentrant=False)
                elif grid is not None:
                    grid, z = self._grid_pass(r, z, grid, condition)
                z, first = self._loop_pass(r, z, condition, inject_dynamics, inject_thermo, first, step_days, noise)
            if r < first_trained and torch.is_autocast_enabled(z.device.type):
                torch.clear_autocast_cache()              # do not reuse weights that were cast without gradients
            passes.append(z)
            depths.append(depth_of_pass(r))

        # 5. exit block: block B with its own LoRA and modulation. It reads the last tokens and a weighted mean of all passes
        h = self.loop_highway(start, z, passes, depths)
        h = h + torch.tanh(self.coda_thermo_gate).to(dtype=h.dtype) * inject_thermo
        leave = lambda x_, c_: self.core_b.end_pass(x_, c_, self.rope, self.coda_lora, self.coda_modulation)
        out = self._recompute(leave, h, condition)

        # 6. decoder, with a second, finer noise for the features of every grid cell
        if members and self.grid_noise.strength:
            fine_noise = self.grid_noise.draw(members, state.shape[0] // members, paired, generator, features.dtype)
            features = self.grid_noise(features, step_days, *fine_noise)
        prediction = self._decode(out, condition, features, sunlight, grid)
        if auxiliary:
            middle = first_trained + max(0, (loops - first_trained) // 2 - 1)
            return prediction, self._unpatch(self.coarse_head(passes[middle], condition))
        return prediction


def count_parameters(model: nn.Module) -> int:
    """Number of trainable values."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
