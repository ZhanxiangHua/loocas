"""The design figure (Figure 2). All globes and curves show real numbers from the trained model, see design_data.py.

    uv run --with matplotlib python experiments/paper_figures/make_design.py runs/figures/design_data.npz figures/design.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.ndimage import map_coordinates

from make_figures import coastline

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("data", type=Path, help="output of design_data.py")
p.add_argument("out", type=Path)
a = p.parse_args()

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42})
W, H = 1000, 660  # drawing units; the figure is 6.5 inches wide
INK, SOFT, A, B, GRAY, NOISE, EDGE = "#16202c", "#5a6675", "#bcd6f7", "#6fa5ea", "#eef1f5", "#fbd0ae", "#2a3a4d"
RUST, BLUE = "#c2500d", "#1d5fb4"
WATER = LinearSegmentedColormap.from_list("water", ["#6b4a2b", "#c9a77c", "#f2ead9", "#8cc7dd", "#1f6fae", "#0b2c5e"])
CHANGE = LinearSegmentedColormap.from_list("change", ["#5a3510", "#b98544", "#f6f3ec", "#4aa79c", "#0a4f4a"])
HEAT = LinearSegmentedColormap.from_list("heat", ["#fdf8f3", "#fbd0ae", "#f08a3c", "#c2500d", "#5e1c00"])
DIVERGING = LinearSegmentedColormap.from_list("noise", ["#0c3a75", "#5b9be6", "#f4f4f4", "#f39a63", "#8f3405"])
data = np.load(a.data)
fig = plt.figure(figsize=(6.5, 6.5 * H / W))
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
ax.axis("off")


def globe(x: float, y: float, size: float, field: np.ndarray, colours, low: float, high: float, view=(38, -125), coast="white", z=3, cells=False) -> None:
    """A field (latitude from the south, longitude from 0) on a globe with its top left corner at (x, y). `cells`: show single grid cells."""
    n = 360
    v, u = np.mgrid[1:-1:n * 1j, -1:1:n * 1j]
    r2, a = u * u + v * v, np.deg2rad(view[0])
    d = np.sqrt(np.clip(1 - r2, 0, 1))
    lat = np.rad2deg(np.arcsin(np.clip(v * np.cos(a) + d * np.sin(a), -1, 1)))
    lon = (np.rad2deg(np.arctan2(u, d * np.cos(a) - v * np.sin(a))) + view[1]) % 360
    rows, columns = field.shape
    if cells:
        value = field[np.clip(((lat + 90) / 180 * rows).astype(int), 0, rows - 1), (lon / 360 * columns).astype(int) % columns]
    else:  # linear interpolation, going around the date line
        wide = np.concatenate([field[:, -1:], field, field[:, :1]], axis=1)
        value = map_coordinates(wide, [(lat + 90) / 180 * rows - 0.5, lon / 360 * columns + 0.5], order=1, mode="nearest")
    image = colours(np.clip((value - low) / (high - low), 0, 1))
    image[..., :3] *= (0.70 + 0.30 * d)[..., None]  # shading, so that it looks round
    image[..., 3] = r2 < 1
    ax.imshow(image, extent=(x, x + size, y + size, y), zorder=z, interpolation="bilinear")
    for line in coastline() if coast else ():  # the visible part of every coast
        if len(line) < 25:
            continue
        p, q = np.deg2rad(line[:, 1]), np.deg2rad(line[:, 0] - view[1])
        px, py = np.cos(p) * np.sin(q), np.sin(p) * np.cos(a) - np.cos(p) * np.cos(q) * np.sin(a)
        hidden = np.sin(p) * np.sin(a) + np.cos(p) * np.cos(q) * np.cos(a) < 0.03
        ax.plot(np.where(hidden, np.nan, x + size * (1 + px) / 2), np.where(hidden, np.nan, y + size * (1 - py) / 2), color=coast, lw=0.35, zorder=z + 0.1)
    ring = plt.Circle((x + size / 2, y + size / 2), size / 2, fill=False, ec=EDGE, lw=0.6, zorder=z + 0.2)
    ax.add_patch(ring)


def text(x: float, y: float, s: str, size=7.4, colour=INK, ha="center", bold=False, rotation=0, z=6) -> None:
    """One piece of text, centred vertically."""
    ax.text(x, y, s, fontsize=size, color=colour, ha=ha, va="center", weight="bold" if bold else "normal", rotation=rotation, zorder=z, linespacing=1.05)


def box(x: float, y: float, w: float, h: float, s="", colour=GRAY, edge=EDGE, size=8, rotation=0, lw=0.9, z=3, style="-") -> None:
    """A rounded box with bold text."""
    ax.add_patch(FancyBboxPatch((x + 5, y + 5), w - 10, h - 10, boxstyle="round,pad=5", fc=colour, ec=edge, lw=lw, zorder=z, ls=style))
    text(x + w / 2, y + h / 2, s, size, bold=True, rotation=rotation)


def arrow(points, colour=EDGE, lw=1.0, style="-|>", z=5) -> None:
    """A line through the points with a head at the end."""
    for p, q in zip(points[:-2], points[1:-1]):
        ax.plot(*zip(p, q), color=colour, lw=lw, zorder=z, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle=style, mutation_scale=7, color=colour, lw=lw, shrinkA=0, shrinkB=0, zorder=z))


def panel(x: float, y: float, w: float, h: float, title: str) -> None:
    """Frame and title of one part of the figure."""
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=EDGE, lw=0.9, zorder=0))
    text(x + 10, y + 17, title, 9, ha="left", bold=True)


# (a) one forecast step --------------------------------------------------------------------------------------------------
panel(3, 3, 994, 322, "(a) One forecast step: two sets of weights, ten block calls")
moist = lambda x: x * 1000  # g/kg
text(72, 46, "Weather now", 8.4, bold=True)
globe(20, 57, 104, moist(data["now_q700"]), WATER, 0, 10)
text(72, 180, "Past 12 h change", 8.4, bold=True)
globe(20, 191, 104, moist(data["change_q700"]), CHANGE, -5, 5, coast="#777777")
text(72, 308, "69 variables each", 7.2, SOFT)
ax.plot([126, 140, 140, 126], [109, 109, 243, 243], color=EDGE, lw=1.0, zorder=5)  # both are inputs
arrow([(140, 156), (160, 156)])
box(160, 100, 40, 112, "Input layers", rotation=90)
arrow([(200, 156), (218, 156)])
box(218, 100, 48, 112, "Entry\nblock\nA", A)
ax.add_patch(FancyBboxPatch((292, 74), 366, 164, boxstyle="round,pad=6", fc="#f3f8fe", ec=BLUE, lw=1.3, ls=(0, (4, 2)), zorder=1))
arrow([(266, 156), (302, 156)])
box(302, 100, 72, 112, "Shared\nblock\nA", A, size=8.6)
box(388, 100, 72, 112, "Shared\nblock\nB", B, size=8.6)
box(474, 100, 44, 112, "3×3 conv.", rotation=90)
box(532, 100, 50, 112, "Noise\nlayer", NOISE, RUST)
box(596, 100, 44, 112, "Rescale", rotation=90)
for x in (374, 460, 518, 582):  # between the parts of the loop
    arrow([(x, 156), (x + 14, 156)])
arrow([(618, 100), (618, 58), (338, 58), (338, 99)], BLUE, 1.8)
ax.add_patch(plt.Circle((478, 58), 17, fc=BLUE, ec="white", lw=1.2, zorder=6))
text(478, 58, "×4", 9.5, "white", bold=True, z=7)
text(504, 44, "same weights in every pass", 7.6, BLUE, ha="left", bold=True)
arrow([(180, 212), (180, 262), (322, 262), (322, 213)], SOFT)
text(251, 276, "the input is added again at every pass", 7.2, SOFT)
arrow([(618, 212), (618, 262), (700, 262), (700, 213)], SOFT)
text(690, 276, "the exit block also reads every pass", 7.2, SOFT)
arrow([(640, 156), (676, 156)])
box(676, 100, 48, 112, "Exit\nblock\nB", B)
arrow([(724, 156), (740, 156)])
box(740, 100, 40, 112, "Decoder", rotation=90)
for y, name, field, colours, low, high, coast in ((57, "Ensemble members", "members_q700", WATER, 0, 10, "white"), (191, "Their change", "members_change_q700", CHANGE, -5, 5, "#777777")):
    text(894, y - 11, name, 8.4, bold=True)  # the new state and its change are both inputs of the next step
    arrow([(780, 156), (791, 156), (791, y + 52), (805, y + 52)])
    for i in (2, 1, 0):  # three members, the first one in front
        globe(806 + 36 * i, y, 104, moist(data[field][i]), colours, low, high, coast=coast, z=3 + 0.5 * (2 - i))
text(894, 308, "both are the next input", 7.2, SOFT)
for x, colour, s in ((152, A, "weights A"), (252, B, "weights B"), (352, NOISE, "noise: 0.7% of the parameters, off for the deterministic forecast")):  # legend
    ax.add_patch(Rectangle((x, 298), 16, 12, fc=colour, ec=EDGE, lw=0.6, zorder=3))
    text(x + 22, 304, s, 7.4, SOFT, ha="left")

# (b) the noise layer ----------------------------------------------------------------------------------------------------
top = 331
panel(3, top, 548, 326, "(b) The noise layer: a product of four factors")
white = np.random.default_rng(1).standard_normal((64, 128))
globe(18, top + 56, 104, data["field"], DIVERGING, -2.6, 2.6, coast=None)
text(70, top + 42, "Random field", 8.4, RUST, bold=True)
text(70, top + 188, "new at every step,\nsimilar values at\nnearby points", 7.2, SOFT)
scale = np.quantile(np.abs(data["style"]), 0.95)
for i, row in enumerate(data["style"][:4, :22]):  # four members, 22 of 448 channels
    colours = DIVERGING(np.clip(row / (2 * scale) + 0.5, 0, 1))
    for j, c in enumerate(colours):
        ax.add_patch(Rectangle((154 + 4.7 * j, top + 62 + 25 * i), 4.7, 17, fc=c, ec="none", zorder=3))
    ax.add_patch(Rectangle((154, top + 62 + 25 * i), 4.7 * 22, 17, fill=False, ec=EDGE, lw=0.5, zorder=4))
text(206, top + 42, "Member style", 8.4, RUST, bold=True)
text(206, top + 188, "one random factor\nper channel, own set\nfor each member", 7.2, SOFT)
order = np.argsort(np.abs(data["strength"][0]))[::-1]
size = np.abs(data["strength"])[:, order]
for r in range(4):  # one line per pass: channels sorted by their strength
    y = top + 158 - 92 * size[r] / size.max()
    ax.plot(np.linspace(290, 392, len(y)), np.convolve(np.pad(y, 7, "edge"), np.ones(15) / 15, "valid"), color=plt.cm.colors.to_rgba(RUST, 1 - 0.23 * r), lw=1.3, zorder=4)
ax.plot([290, 290, 392], [top + 62, top + 160, top + 160], color=EDGE, lw=0.7, zorder=4)
text(341, top + 42, "Learned strength", 8.4, RUST, bold=True)
text(356, top + 80, "pass 1 to 4", 6.8, SOFT)
text(341, top + 188, "trained size per\nchannel, pass and\nstep length", 7.2, SOFT)
globe(428, top + 56, 104, data["gate"][1], HEAT, 0.3, 1.9)
text(480, top + 42, "State gate", 8.4, RUST, bold=True)
text(480, top + 188, "small network reads\nthe state, gives a\nfactor from 0 to 2", 7.2, SOFT)
for x in (138, 274, 411):  # multiplication signs between the factors
    text(x, top + 110, "×", 13, INK, bold=True)
ax.plot([20, 534], [top + 216, top + 216], color="#cfd6de", lw=0.7)
globe(20, top + 226, 84, white, DIVERGING, -2.6, 2.6, coast=None, cells=True)
globe(290, top + 226, 84, data["field"], DIVERGING, -2.6, 2.6, coast=None)
text(114, top + 242, "Cell-by-cell noise", 7.8, ha="left", bold=True)
text(114, top + 278, "neighbours are unrelated,\nand the pattern shrinks\ntowards the poles", 7.2, SOFT, ha="left")
text(384, top + 242, "Loocas", 7.8, RUST, ha="left", bold=True)
text(384, top + 278, "nearby points are similar,\nwith the same pattern size\nin km everywhere", 7.2, SOFT, ha="left")

# (c) what the trained loop does ------------------------------------------------------------------------------------------
panel(557, top, 440, 326, "(c) Noise added by the trained model")
high = np.quantile(data["loop"][0], 0.995)
mean, weight = [], np.cos(np.deg2rad(-90 + (np.arange(64) + 0.5) * 180 / 64))
for r in range(4):  # one globe and one bar per pass
    x = 571 + 105 * r
    text(x + 49, top + 42, f"Pass {r + 1}", 8.4, BLUE, bold=True)
    globe(x, top + 54, 98, data["loop"][r], HEAT, 0, high)
    mean.append((data["loop"][r].mean(1) * weight).sum() / weight.sum())
text(777, top + 166, "Size of the added noise at each location (dark = larger)", 7.4, SOFT)
for r in range(4):  # share of the first pass
    x, h = 571 + 105 * r, 62 * mean[r] / mean[0]
    ax.add_patch(Rectangle((x + 24, top + 262 - h), 50, h, fc=NOISE, ec=RUST, lw=0.9, zorder=3))
    text(x + 49, top + 262 - h - 9, f"{100 * mean[r] / mean[0]:.0f}%", 8, bold=True)
ax.plot([575, 981], [top + 262, top + 262], color=EDGE, lw=0.7)
text(777, top + 276, "global mean of the maps above, relative to pass 1", 7.2, SOFT)
text(777, top + 304, "Most noise enters in the first two passes", 8.6, INK, bold=True)

a.out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out, dpi=400)
print("mean noise by pass", np.round(mean, 4), "relative", np.round(np.array(mean) / mean[0], 3))
