"""Writes docs/film-data.js: what happens inside the trained ensemble model during one real forecast step, for the film on the project page.

    python docs/make_film.py record --data-dir data/era5 --out runs/globe/film.npz                  # CPU is enough, ERA5 of 2021
    python docs/make_film.py pack --recording runs/globe/film.npz --design runs/figures/design_data.npz

The start is that of the design figure, 25 June 2021 at 00 UTC. The token whose attention is shown lies over British Columbia, in the heatwave
that began then. `design_data.npz` (experiments/paper_figures/design_data.py) is only used for the three members at day 5.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
START, PLACE = "2021-06-25T00", (50.0, 239.0)      # latitude and longitude of the token whose attention is recorded
ROWS, COLUMNS = 64, 128
TOKEN = int((PLACE[0] + 90) / 180 * ROWS) * COLUMNS + int(PLACE[1] / 360 * COLUMNS)


def record(a: argparse.Namespace) -> None:
    """Run one step of 12 hours with one member and keep the values of every part."""
    import torch
    import torch.nn.functional as F
    from loocas.config import NUM_SOLAR, VAR_INDEX, steps_to
    from loocas.data.store import ERA5Store
    from loocas.inference.forecast import Forecaster
    from loocas.model.layers import depth_of_pass, depth_weights

    store, f, out = ERA5Store(a.data_dir, [2021]), Forecaster(a.checkpoint, "cpu"), {}
    model, start = f.model, store.index_of(np.datetime64(START, "h"))
    keep = lambda name, x: out.setdefault(name, []).append(x.detach().float().cpu().numpy().copy())

    def watch(owner, name: str, after) -> None:
        """Call `after(inputs, output)` whenever the method `name` of `owner` has run."""
        original = getattr(owner, name)

        def call(*inputs, **options):
            """The original method, then the recorder."""
            result = original(*inputs, **options)
            after(inputs, result)
            return result
        setattr(owner, name, call)

    def attention(block, name: str) -> None:
        """Attention weights of the chosen token in the loop passes, computed again from its query and all keys."""
        original = block._attention

        def call(x, w_qkv, w_out, rope, first, anchor):
            """The original attention, then the weights of one query."""
            result, (k, v) = original(x, w_qkv, w_out, rope, first, anchor)
            q = F.linear(x, w_qkv, block.qkv.bias)[..., :x.shape[-1]].reshape(1, -1, block.heads, block.head_dim).permute(0, 2, 1, 3)
            q = rope(F.rms_norm(q, (block.head_dim,), block.q_norm.weight.to(dtype=q.dtype), 1e-6))[0, :, TOKEN]
            if name == "attention_a" and len(out.get(name, [])) == 1:  # first pass of the loop; the call before it is the entry block
                keep("qkv", torch.stack([q.flatten(), k[0][:, TOKEN].flatten(), v[0][:, TOKEN].flatten()]))
            keep(name, torch.softmax(torch.einsum("hd,hnd->hn", q.float(), k[0].float()) / block.head_dim ** 0.5, -1))
            return result, (k, v)
        block._attention = call

    def on_grid(x):
        """Four cells per token -> (1, 128, 256, channels)."""
        return F.pixel_shuffle(x.transpose(1, 2).reshape(1, -1, ROWS, COLUMNS), 2).permute(0, 2, 3, 1)

    def widened(i, _):
        """The two wide copies of the chosen token in the feed-forward layer; the first call is the entry block."""
        x, w_in, _ = i
        value, gate = F.linear(x, w_in, model.core_a.ffn_in.bias)[0, TOKEN].chunk(2)
        keep("wide", torch.stack([value, F.silu(gate)]))
    watch(model.core_a, "_feed_forward", widened)
    attention(model.core_a, "attention_a")
    attention(model.core_b, "attention_b")

    def encoded(_, r):
        """Inputs of the loop."""
        for name, x in zip(("features", "sunlight", "tokens", "condition", "inject_motion", "inject_heat"), r):  # one array per output
            keep(name, x[0])
    watch(model, "_encode", encoded)
    for name, block in (("a", model.core_a), ("b", model.core_b)):  # both blocks, inside and outside of the loop
        watch(block, "loop_pass", lambda i, r, name=name, block=block: (keep("in_" + name, i[0][0]), keep("out_" + name, r[0][0]),
              keep("token_gate_" + name, (2 * torch.sigmoid(block.token_gate(i[0]) + block.condition_gate(i[1]).unsqueeze(1)))[0])))
        watch(block, "end_pass", lambda i, r, name=name: (keep("end_in_" + name, i[0][0]), keep("end_out_" + name, r[0])))
    # the second state at full resolution: before and after every pass, and the first pass in more detail
    watch(model, "_grid_pass", lambda i, r: (keep("grid_before", i[2][0]), keep("grid_after", r[0][0]), keep("met", r[1][0])))
    watch(model.up, "forward", lambda i, r: keep("up", on_grid(r)[0]))
    watch(model.down, "forward", lambda i, r: keep("down", r[0]))
    for k, block in enumerate(model.grid_blocks):  # two blocks, three calls each per pass
        watch(block, "forward", lambda i, r, k=k: keep(f"grid_block{k}", r[0]) if i[2] == 0 else None)
        keep("filters", block.kernels[:, :, 0])
    watch(model.loop_noise, "forward", lambda i, r: (keep("before_noise", i[0][0]), keep("noise", r[0])))
    watch(model.loop_noise, "draw", lambda i, r: (keep("fields", r[0][:, 0, :, 0]), keep("style", model.loop_noise.style_proj(r[1])[0])))
    watch(model.loop_highway, "forward", lambda i, r: ([keep("passes", x[0]) for x in i[2]], keep("start", i[0][0]), keep("highway", r[0])))
    watch(model.grid_noise, "forward", lambda i, r: keep("grid_noise", (r - i[0])[0]))
    watch(model.coarse_head, "forward", lambda i, r: keep("coarse", model._unpatch(r)[0, VAR_INDEX["specific_humidity_700"]]))
    watch(model.decoder_out, "forward", lambda i, r: keep("fine", r[0, VAR_INDEX["specific_humidity_700"]]))
    with torch.no_grad():
        for lead, state in f.run(store, start, steps_to(12), members=1):  # one step only
            keep("next_q700", state[0, VAR_INDEX["specific_humidity_700"]])
        now, past = (torch.from_numpy(store.read([start - k]))[0] for k in (0, 2))
        for short, name in (("q700", "specific_humidity_700"), ("t2m", "2m_temperature"), ("z500", "geopotential_500"), ("u850", "u_component_of_wind_850")):
            keep("now_" + short, now[VAR_INDEX[name]])
            keep("change_" + short, now[VAR_INDEX[name]] - past[VAR_INDEX[name]])
        keep("static", model.static_fields[0])
        centers, noise = model.depth_centers, model.loop_noise
        for r in range(model.config.loops):  # numbers that depend on the pass only
            w = depth_weights(depth_of_pass(r), centers).float()
            keep("mix", torch.softmax(w @ noise.component_logits, 0))
            keep("strength", (w @ noise.depth_gain + noise.step_gain(torch.tensor([0.5]))) * 0.5 ** 0.5)
            keep("gate_motion", torch.tanh(torch.einsum("m,m...->...", w, model.dynamics_gate)).flatten())
            keep("gate_heat", torch.tanh(torch.einsum("m,m...->...", w, model.thermo_gate)).flatten())
            merged = model.core_a.lora_qkv.merged(model.core_a.qkv.weight, depth_of_pass(r))
            keep("correction", torch.stack([(merged - model.core_a.qkv.weight).norm() / model.core_a.qkv.weight.norm()]))
            if r == 0:  # a corner of the real matrices
                keep("weights", torch.stack([model.core_a.qkv.weight[:40, :40], (merged - model.core_a.qkv.weight)[:40, :40], merged[:40, :40]]))
        for r in range(len(out["before_noise"])):  # the gate of the noise layer
            state = torch.from_numpy(out["before_noise"][r])
            keep("noise_gate", 1 + torch.tanh(noise.gate_up(F.silu(noise.gate_down(noise.gate_norm(state))))))
        q, h = model.loop_highway.query_proj(torch.from_numpy(out["passes"][-1])), model.loop_highway
        score = [(q * (h.key_proj(torch.from_numpy(z - out["start"][0])) + depth_weights(depth_of_pass(r), centers).float() @ h.loop_keys)).sum(-1) / h.key_dim ** 0.5 for r, z in enumerate(out["passes"])]
        keep("pass_weights", torch.softmax(torch.stack(score), 0))
        keep("latitude_scale", model.core_a.latitude_scale[0, :, 0])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **{k: np.stack(v) for k, v in out.items()})
    print({k: (len(v), v[0].shape) for k, v in out.items()})


PALETTES = {  # colours for a dark page
    "water": ["#6b4a2b", "#c9a77c", "#f2ead9", "#8cc7dd", "#1f6fae", "#0b2c5e"], "warm": ["#27418c", "#4f86c6", "#a9d0e4", "#f4eed6", "#f3b562", "#d9552b", "#6e0f1f"],
    "both": ["#3f8df0", "#24507f", "#132333", "#8a4a22", "#ff9a55"], "land": ["#132333", "#3b5064", "#8fa7b8", "#e6eef1"], "sun": ["#132333", "#5d4a24", "#c79a35", "#ffe08a"],
    "glow": ["#132333", "#22497f", "#3f8df0", "#a9d0ff", "#ffffff"], "noise": ["#132333", "#5f3015", "#c2500d", "#ff8d47", "#ffe3cc"], "violet": ["#132333", "#43357f", "#8a6cf0", "#d9ccff", "#ffffff"],
    "green": ["#132333", "#1c5a4a", "#3fbf8f", "#c4f3dc", "#ffffff"]}


def picture(x: np.ndarray) -> str:
    """An RGB picture (rows from the south) as text, with at most 255 colours."""
    from PIL import Image

    file = io.BytesIO()
    Image.fromarray(x[::-1]).quantize(255, dither=Image.Dither.NONE).save(file, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()


def paint(x: np.ndarray, palette: str, low: float, high: float) -> np.ndarray:
    """Values to colours."""
    colours = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in PALETTES[palette]], float)
    place = np.clip((x - low) / (high - low), 0, 1) * (len(colours) - 1)
    return np.stack([np.interp(place, np.arange(len(colours)), colours[:, i]) for i in range(3)], -1).round().astype(np.uint8)


def pack(a: argparse.Namespace) -> None:
    """Write docs/film-data.js."""
    z, design = np.load(a.recording), np.load(a.design)
    maps, tokens = {}, lambda x: x.reshape(ROWS, COLUMNS)

    def add(name: str, x: np.ndarray, palette: str, low: float = None, high: float = None, both: bool = False) -> None:
        """One map with its colours. Without limits: 0.5 to 99.5%, or symmetric around 0 with `both`."""
        if both:
            high = high or float(np.quantile(np.abs(x), 0.99))
            low = -high
        maps[name] = picture(paint(x, palette, np.quantile(x, 0.005) if low is None else low, np.quantile(x, 0.995) if high is None else high))

    # inputs and outputs on the full grid
    add("now_q700", z["now_q700"][0], "water", 0, 0.010)
    add("next_q700", z["next_q700"][0], "water", 0, 0.010)
    add("now_t2m", z["now_t2m"][0], "warm", 253, 317)
    add("now_z500", z["now_z500"][0], "warm")
    add("now_u850", z["now_u850"][0], "both", both=True)
    for name in ("q700", "t2m", "z500", "u850"):  # changes over the last 12 hours
        add("change_" + name, z["change_" + name][0], "both", both=True)
    for i, name in enumerate(("height", "mask", "rough")):  # fixed maps
        add(name, z["static"][0][i], "land")
    for i in range(3):  # the sunlight that changes from place to place
        add(f"sun{i}", z["sunlight"][0][i], "sun")
    for i, k in enumerate((3, 20, 33, 50)):  # four of the 64 maps of the full-resolution path
        add(f"feature{i}", z["features"][0][k], "violet")
    change = z["coarse"][0] + z["fine"][0]
    for name, x in (("coarse", z["coarse"][0]), ("fine", 5 * z["fine"][0]), ("change", change)):  # both paths of the decoder; the fine one is small and shown 5 times stronger
        add(name, x, "both", high=float(np.quantile(np.abs(change), 0.99)), both=True)

    # token sheets: three main patterns of all states, without the mean of each latitude, which would hide the weather
    scaled = lambda x: x / np.sqrt((x ** 2).mean(-1, keepdims=True))
    def free(x: np.ndarray) -> np.ndarray:
        """Tokens of size 1 without the mean of their latitude."""
        x = scaled(x).reshape(ROWS, COLUMNS, -1)
        return (x - x.mean(1, keepdims=True)).reshape(ROWS * COLUMNS, -1)

    mixture = np.array([[72, 14, -76], [42, 56, 36], [-28, 36, -6]], float)  # first pattern blue to orange, second dark to light, third purple to green
    states = {"tokens": z["tokens"][0], "entry": z["start"][0], "fed": z["in_a"][0], "after_a": z["out_a"][0], "after_b": z["out_b"][0], "after_3x3": z["before_noise"][0],
              "noisy": z["before_noise"][0] + z["noise"][0], **{f"pass{r + 1}": z["passes"][r] for r in range(4)}, "gathered": z["highway"][0], "exit": z["end_out_b"][0], "met": z["met"][0]}
    _, _, axes = np.linalg.svd(np.concatenate([free(x)[::9] for x in states.values()]), full_matrices=False)
    for name, x in states.items():  # each sheet with its own limits, because its spread changes from part to part
        parts = free(x) @ axes[:3].T
        low, high = np.quantile(parts, [0.02, 0.98], axis=0)
        place = 2 * np.clip((parts - low) / (high - low), 0, 1) - 1
        maps[name] = picture(np.clip([118, 125, 140] + place @ mixture, 0, 255).astype(np.uint8).reshape(ROWS, COLUMNS, 3))

    # the state at full resolution, coloured in the same way by three main patterns of its own
    def level(x: np.ndarray) -> np.ndarray:
        """Cells of size 1 without the mean of their latitude."""
        x = scaled(x)
        return (x - x.mean(1, keepdims=True)).reshape(-1, x.shape[-1])

    fine = {"grid_start": z["grid_before"][0], "grid_fed": z["grid_before"][0] + z["up"][0], **{f"grid{r + 1}": z["grid_after"][r] for r in range(4)}}
    _, _, axes = np.linalg.svd(np.concatenate([level(x)[::37] for x in fine.values()]), full_matrices=False)
    for name, x in fine.items():  # each sheet with its own limits
        parts = level(x) @ axes[:3].T
        low, high = np.quantile(parts, [0.02, 0.98], axis=0)
        place = 2 * np.clip((parts - low) / (high - low), 0, 1) - 1
        maps[name] = picture(np.clip([118, 125, 140] + place @ mixture, 0, 255).astype(np.uint8).reshape(2 * ROWS, 2 * COLUMNS, 3))
    size_of = lambda x: np.sqrt((x ** 2).mean(-1))
    add("from_grid", tokens(size_of(z["down"][0])), "green")

    for name, heads in (("a", z["attention_a"][1]), ("b", z["attention_b"][0])):  # first pass; index 0 of block A is the entry block
        add("attention_" + name, tokens(heads.mean(0) ** 0.4), "glow", 0)
        for h in range(14):  # the root makes weak links visible
            add(f"head_{name}{h}", tokens(heads[h] ** 0.4), "glow", 0)
    add("gate_a", tokens(z["token_gate_a"][0][:, 0]), "violet")   # gate of the attention; that of the feed-forward layer is open everywhere
    add("local", tokens(np.sqrt(((z["before_noise"][0] - z["out_b"][0]) ** 2).mean(-1))), "glow")
    size = np.sqrt((z["noise"] ** 2).mean(-1))
    for r in range(4):  # one scale for all passes
        add(f"noise{r + 1}", tokens(size[r]), "noise", 0, float(np.quantile(size[0], 0.995)))
        add(f"share{r + 1}", tokens(z["pass_weights"][0][r]), "glow", 0, 0.9)
    mixed = np.tensordot(z["mix"][0], z["fields"][0], 1)
    for i in range(3):  # the independent draws, and their mixture in the first pass
        add(f"field{i}", tokens(z["fields"][0][i]), "both", high=2.6, both=True)
    add("mixed", tokens(mixed), "both", high=2.6, both=True)
    add("noise_gate", tokens((z["noise_gate"][0] * np.abs(z["strength"][0])).sum(-1) / np.abs(z["strength"][0]).sum()), "noise")
    for i in range(3):  # members at day 5, as in the design figure
        add(f"member{i}", design["members_q700"][i], "water", 0, 0.010)

    unit = lambda x: np.clip(0.5 + x / (2 * np.quantile(np.abs(x), 0.95)), 0, 1).round(3).tolist()
    order = np.argsort(-np.abs(z["strength"][0]))[np.linspace(0, 447, 64).astype(int)]
    smooth = lambda x: np.convolve(np.pad(x, 3, "edge"), np.ones(7) / 7, "valid")
    listened, links = tokens(z["attention_a"][1].mean(0)).copy(), []
    for _ in range(26):  # the places with the largest attention, not too close to each other
        r, c = np.unravel_index(listened.argmax(), listened.shape)
        links.append([int(r), int(c), round(float(listened[r, c]), 5)])
        listened[max(0, r - 2):r + 3, max(0, c - 2):c + 3] = 0
    rows = z["latitude_scale"][0]
    filters = z["filters"][0][0]                     # (channels, 7, 7) of the first block in the first pass
    strongest = np.argsort(-np.sqrt((filters ** 2).sum((1, 2))))[:6]
    lat, lon = (np.deg2rad(x) for x in np.divmod(np.arange(ROWS * COLUMNS), COLUMNS))
    lat, lon = lat * 180 / ROWS + np.deg2rad(90 / ROWS - 90), lon * 360 / COLUMNS
    way = np.sin(lat) * np.sin(lat[TOKEN]) + np.cos(lat) * np.cos(lat[TOKEN]) * np.cos(lon - lon[TOKEN])
    close = 6371 * np.arccos(np.clip(way, -1, 1)) < 2000
    near = lambda heads: (100 * heads[:, close].sum(1)).round().astype(int).tolist()      # percent of the attention within 2,000 km, per head
    noisy = z["before_noise"][0] + z["noise"][0]
    numbers = {
        "filters": [unit(filters[k]) for k in strongest], "near": {"a": near(z["attention_a"][1]), "b": near(z["attention_b"][0])}, "size": round(float(size_of(noisy[TOKEN])), 1),
        "noise": (100 * size.mean(1) / size[0].mean()).round().astype(int).tolist(),
        "token": [TOKEN // COLUMNS, TOKEN % COLUMNS], "links": links, "qkv": [unit(x[:56]) for x in z["qkv"][0]], "wide": [unit(x[:56]) for x in z["wide"][1]], "weights": [unit(x) for x in z["weights"][0]],
        "strip": {k: unit(states[k][TOKEN][:56]) for k in ("tokens", "entry", "fed", "after_a", "after_b", "noisy", "pass1")},
        "raw": {k: states[k][TOKEN][:56].round(2).tolist() for k in ("noisy", "pass1")},
        "mix": z["mix"][0].round(2).tolist(), "correction": (100 * z["correction"][:, 0]).round().astype(int).tolist(), "share": (100 * z["pass_weights"][0].mean(1)).round().astype(int).tolist(),
        "style": unit(z["style"][0][:56]), "strength": (np.stack([smooth(np.abs(x[order])) for x in z["strength"]]) / np.abs(z["strength"][0]).max()).round(3).tolist(),
        "latitude": [rows[:, i].round(3).tolist() for i in np.argsort(-rows.std(0))[:3]]}
    (ROOT / "docs/film-data.js").write_text("// written by docs/make_film.py\nconst FILM = " + json.dumps({"maps": maps, **numbers}, separators=(",", ":")) + ";\n")
    print("kB", round(sum(map(len, maps.values())) / 1000), len(maps), {k: numbers[k] for k in ("token", "mix", "correction", "share", "near", "size", "noise")}, "mix of all passes", z["mix"].round(2).tolist())


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    r = sub.add_parser("record")
    r.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/loocas-ensemble.safetensors")
    r.add_argument("--data-dir", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.set_defaults(call=record)
    k = sub.add_parser("pack")
    for name in ("--recording", "--design"):  # both are needed
        k.add_argument(name, type=Path, required=True)
    k.set_defaults(call=pack)
    a = p.parse_args()
    a.call(a)


if __name__ == "__main__":
    main()
