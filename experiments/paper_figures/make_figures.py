"""All figures and number tables of the paper, from the result files. Run it again whenever a result arrives.

    uv run --with matplotlib python experiments/paper_figures/make_figures.py --out figures --ref-dir data/reference --loop-dir runs/loop
    ... make_figures.py scorecard ssr --out figures --ref-dir data/reference      # only some: frontier ssr scorecard passes loop heatwave

A figure or table whose results do not exist yet is skipped. README.md lists the command that makes each result.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from loocas.evaluation.compare import scores
from loocas.evaluation.grid import SCORED
from loocas.training.validate import IFS_2020

REPO = Path(__file__).resolve().parents[2]
END = "_vs_era5_240x121_2020.nc"
OURS_DET, OURS_ENS = REPO / f"scores/loocas_det{END}", REPO / f"scores/loocas_ens{END}"
COAST = Path.home() / ".local/share/cartopy/shapefiles/natural_earth/physical/ne_50m_coastline.shp"  # where cartopy keeps it
PLACES = argparse.Namespace()  # folders with results, filled by main
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, INK, SOFT, GRID = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#191919", "#666666", "#e4e4e4"
EIGHT = {"geopotential_500": "Z500", "temperature_850": "T850", "specific_humidity_700": "Q700", "u_component_of_wind_850": "U850",
         "v_component_of_wind_850": "V850", "2m_temperature": "T2m", "10m_u_component_of_wind": "U10", "mean_sea_level_pressure": "MSLP"}
INDEX = [SCORED.index(v) for v in EIGHT]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "text.color": INK, "xtick.color": SOFT,
                     "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.titlesize": 8})


def official() -> Path:
    """Folder with the official WeatherBench scores."""
    return PLACES.ref_dir / "scores"


def score_file(source) -> Path:
    """The file behind an entry of the two lists of models."""
    if isinstance(source, Path):
        return source
    kind, name = source.split(":")
    return (official() if kind == "official" else PLACES.skill_dir) / (name + END)


def table(path, metric: str, days) -> np.ndarray:
    """(days, 23) scores of one file."""
    with xr.open_dataset(score_file(path), decode_timedelta=True) as d:
        return np.array([scores(d, metric, day) for day in days], dtype=float)


def skill(path, metric: str, reference: str) -> float:
    """Improvement over the reference in percent: mean over days 1-10 and the eight variables that the file has."""
    days = range(1, 11)
    return float(np.nanmean((1 - table(path, metric, days) / table(official() / (reference + END), metric, days))[:, INDEX]) * 100)


def seconds(name: str):
    """Time for 50 forecasts at the fastest batch size and time per step, or None if the model has not been timed."""
    path = PLACES.timing_dir / f"{name}.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    best = min(t["seconds_50_members"] for t in d["times"] if "seconds_50_members" in t)
    return best, best * 1000 / 50 / d["steps"]


def turbo_time(name: str):
    """Time and time per step in our own inference engine."""
    return seconds(f"{name}_turbo")


# name: (timing file, parameters in millions, score file, marker). Score files: ours, official:<name>, or run:<name> from skill.py
DETERMINISTIC = {
    "Loocas (ours)": ("loocas_deterministic", 9.92, OURS_DET, "*"), "Sonny": ("sonny", 23.6, "run:sonny", "o"),
    "GraphCast": ("graphcast", 36.7, "official:graphcast", "s"), "Pangu-Weather": ("pangu", 64.0, "official:pangu", "D"),
    "ArchesWeather-Mx4": ("archesweather", 338.6, "official:arches_weather_mx4", "^"), "Stormer": ("stormer", 468.8, "run:stormer", "v"),
    "FuXi": ("fuxi", 3130.0, "official:fuxi", "P")}
ENSEMBLE = {
    "Loocas (ours)": ("loocas_ensemble", 9.92, OURS_ENS, "*"), "GenCast": ("gencast", 57.0, "official:gencast", "s"),
    "ArchesWeatherGen": ("archesweathergen", 383.8, "official:arches_weather_gen", "^"), "U-Cast": ("u_cast", 3580.0, "run:u_cast", "o")}


def frontier() -> None:
    """Figure 1: size against time, colour = skill; and the table with the numbers behind it."""
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.75), constrained_layout=True)
    ramp = LinearSegmentedColormap.from_list("skill", ["#d6e7fb", "#7fb3ef", "#257de0", "#0c3a75"])
    rows = []
    for ax, models, metric, ref, title in ((axes[0], DETERMINISTIC, "rmse", "hres", "(a) Deterministic forecasts: RMSE skill vs IFS-HRES"), (axes[1], ENSEMBLE, "crps", "ens", "(b) Ensembles: CRPS skill vs IFS-ENS")):
        points = []
        for name, (file, size, path, marker) in models.items():  # one point per model that has both a time and a score
            path = score_file(path)
            own, fast = seconds(file), seconds(f"{file}_compile") or seconds(file)
            value = skill(path, metric, ref) if path.exists() else None
            cell = lambda x, f: r"\pending{running}" if x is None else format(x, f)
            rows.append((ref, name, size, cell(own and own[0], ",.1f"), cell(fast and fast[0], ",.1f"), cell(fast and fast[1], ",.1f"), cell(value, "+.1f")))
            if fast and value is not None:
                points.append((name, size, fast[0], value, marker, file))
        values = [p[3] for p in points]
        norm = plt.Normalize(0, max(values) * 1.02)
        for name, size, t, value, marker, file in points:
            ours = "ours" in name
            ax.scatter(t, size, s=150 if ours else 60, marker=marker, c=[ramp(norm(value))], edgecolors=INK, linewidths=0.6, zorder=3)
            ax.annotate(f"{name}  {value:+.1f}%", (t, size), xytext=(8, 1) if ours else (0, -16 if name == "GraphCast" else 9), textcoords="offset points", ha="left" if ours else "center",
                        fontsize=6.6, weight="bold" if ours else "normal")
            if ours:  # our own engine changes the time of the same model and not its skill, so it is a note and not a second point
                turbo, turbo_step = turbo_time(file)
                ax.annotate(f"{t:.0f} s; {turbo:.1f} s with our engine", (t, size), xytext=(8, -7), textcoords="offset points", ha="left", fontsize=6.2, color=SOFT)
                rows.append((ref, "Loocas, our engine", size, "--", f"{turbo:,.1f}", f"{turbo_step:,.1f}", cell(value, "+.1f")))
        ax.set(xscale="log", yscale="log", xlim=(3.5, 9000 if ref == "hres" else 900000), ylim=(4, 9000), xlabel="Time for 50 ten-day forecasts on one A100 (s)", title=title)
        ax.set_ylabel("Parameters (millions)" if ax is axes[0] else "")
        ax.grid(color=GRID, lw=0.5, zorder=0)
        bar = fig.colorbar(plt.cm.ScalarMappable(norm, ramp), ax=ax, shrink=0.8, pad=0.02, aspect=22)
        bar.set_label("Skill (%)", fontsize=6.5)
        bar.outline.set_visible(False)
    fig.savefig(PLACES.out / "frontier.pdf")
    head = {"hres": r"\multicolumn{6}{l}{\emph{Deterministic forecasts, RMSE against IFS-HRES}}\\", "ens": r"\multicolumn{6}{l}{\emph{Ensembles, CRPS against IFS-ENS}}\\"}
    lines, last = [], None
    for ref, name, size, *cells in rows:  # one table row per model
        if ref != last:
            lines += ([r"\midrule"] if last else []) + [head[ref]]
        last = ref
        lines.append(f"{name} & {size:,.1f} & " + " & ".join(cells) + r"\\")
    (PLACES.out / "speed_rows.tex").write_text("\n".join(lines) + "\n")


def ssr() -> None:
    """Figure: spread-skill ratio by lead time, Loocas and IFS-ENS, eight variables."""
    days = range(1, 15)
    ours = table(OURS_ENS, "unbiased_spread_skill", days)[:, INDEX]
    ens = 1 / table("official:ens", "unbiased_spread_skill", days)[:, INDEX]  # the official files store error / spread (checked with the IFS members)
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 2.9), sharex=True, sharey=True, constrained_layout=True)
    for i, (ax, name) in enumerate(zip(axes.flat, EIGHT.values())):  # one panel per variable
        ax.axhline(1, color=SOFT, lw=0.7, ls=(0, (4, 3)))
        ax.plot(days, ens[:, i], color=ORANGE, lw=1.6, label="IFS-ENS")
        ax.plot(days, ours[:, i], color=BLUE, lw=1.6, label="Loocas")
        ax.set_title(name, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set(xticks=[1, 5, 10, 14], ylim=(0.5, 1.15), yticks=[0.6, 0.8, 1.0])
    axes[0, 0].legend(frameon=False, fontsize=6.8, loc="lower right")
    fig.supxlabel("Lead time (days)", fontsize=7.5)
    fig.supylabel("Spread / error", fontsize=7.5)
    fig.savefig(PLACES.out / "ssr.pdf")


def scorecard() -> None:
    """Figure: change against IFS for 19 variables, days 1 to 10. Wind speeds are left out, because U and V are shown."""
    rows = [i for i, v in enumerate(SCORED) if "wind_speed" not in v]
    days, short = range(1, 11), {"geopotential": "Z", "temperature": "T", "u_component_of_wind": "U", "v_component_of_wind": "V", "specific_humidity": "Q"}
    label = {"2m_temperature": "T2m", "mean_sea_level_pressure": "MSLP", "10m_u_component_of_wind": "U10", "10m_v_component_of_wind": "V10"}
    names = [label.get(v) or short[v.rsplit("_", 1)[0]] + v.rsplit("_", 1)[1] for v in (SCORED[i] for i in rows)]
    ramp = LinearSegmentedColormap.from_list("d", ["#0c3a75", "#257de0", "#a9cbf3", "#f0f0f0", "#f9c3a5", "#f47230", "#8f3405"])
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.9), constrained_layout=True, sharey=True)
    for ax, path, metric, ref, title, top in ((axes[0], OURS_DET, "rmse", "hres", "(a) Deterministic forecast vs IFS-HRES: RMSE", 20), (axes[1], OURS_ENS, "crps", "ens", "(b) Ensemble vs IFS-ENS: CRPS", 10)):
        x = ((table(path, metric, days) / table(official() / (ref + END), metric, days)) - 1).T[rows] * 100
        im = ax.imshow(x, cmap=ramp, norm=TwoSlopeNorm(0, -top, top), aspect="auto")
        for (i, j), v in np.ndenumerate(x):  # the number in every cell
            ax.text(j, i, f"{v:+.0f}" if metric == "rmse" else f"{v:+.1f}", ha="center", va="center", fontsize=5.4, color="white" if abs(v) > 0.62 * top else INK)
        ax.set(xticks=range(10), xticklabels=days, yticks=range(len(rows)), yticklabels=names, xlabel="Lead time (days)")
        ax.set_title(title, fontsize=7.6)
        ax.set_xticks(np.arange(-0.5, 10), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
        ax.grid(which="minor", color="white", lw=1)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        bar = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.75, aspect=30, pad=0.01)
        bar.set_label("Change of the error (%), blue = Loocas better", fontsize=6.5)
        bar.outline.set_visible(False)
    fig.savefig(PLACES.out / "scorecard.pdf")


SIZES = {"x0.25": 2.67, "x0.5": 5.32, "x1": 9.86, "x2": 20.1, "flat_same_size": 9.73}


def loop_runs(folder: Path) -> list:
    """[(size, rule, flat, seed, {K: score})] of all finished runs of the loop study."""
    found = []
    for path in sorted(folder.glob("*_s4[23]*/k_best.json")):  # one folder per run
        head, _, rest = path.parent.name.partition("_s4")
        size, _, rule = head.rpartition("_")
        found.append((size, rule, rest.endswith("_flat"), "4" + rest[0], k_scores(path.parent)))
    return found


def loop() -> None:
    """Figure and table of the loop study. The first column of the table shows the mark of the run in panel (b)."""
    runs = loop_runs(PLACES.loop_dir)
    main = [r for r in runs if r[0] == "x1" and not r[2] and r[3] == "42"]
    if len(main) < 3:
        (PLACES.out / "loop_rows.tex").write_text("\\multicolumn{7}{c}{\\pending{runs in progress}}\\\\\n")
        print("loop figure: waiting for results")
        return
    colour = {"poisson": BLUE, "uniform": ORANGE, "4": AQUA, "2": YELLOW, "8": MAGENTA}
    calls = {"poisson": 13.6, "uniform": 14.0}
    lines, points, last = [], [], None
    for size, rule, flat, seed, score in sorted(runs, key=lambda r: (r[2], SIZES[r[0]], r[1], r[3])):  # one table row and one point per run
        fixed, million = rule.isdigit(), 27.9 if flat and size == "x1" else SIZES[size]
        low = None if flat else min(v for k, v in score.items() if 2 <= k <= 10)
        best = "--" if flat else str(min(k for k, v in score.items() if 2 <= k <= 10 and v <= 1.005 * low))
        shown, shade = score[int(rule)] if fixed else low, SOFT if flat else colour.get(rule, AQUA)  # the smallest model has K = 5 in place of 4
        points.append((million, shown, shade, "s" if flat else "o"))
        if last is not None and (size, flat) != last:
            lines.append(r"\midrule")
        last = (size, flat)
        mark = rf"\textcolor[HTML]{{{shade.lstrip('#').upper()}}}{{{'$\\blacksquare$' if flat else r'\raisebox{-.2ex}{\scalebox{1.6}{$\bullet$}}'}}}"
        name = "none (10 blocks)" if flat else f"fixed {rule}" if fixed else rule.capitalize()
        lines.append(f"{mark} & {million:.1f} & {name} & {seed} & {best} & {2 * int(rule) + 2 if fixed else calls[rule]} & {shown:.3f}" + r"\\")
    (PLACES.out / "loop_rows.tex").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.75), constrained_layout=True, width_ratios=[1, 1.45])
    for _, rule, _, _, score in sorted(main, key=lambda r: list(colour).index(r[1])):  # (a) one line per training rule
        k = [x for x in score if x >= 2]
        axes[0].plot(k, [score[x] for x in k], color=colour[rule], lw=1.6, ls=(0, (3, 2)) if rule == "uniform" else "-", marker="o", ms=3, label=f"fixed {rule}" if rule.isdigit() else rule.capitalize())
    axes[0].set(xlabel="Passes K at test time", ylabel="Score (RMSE / IFS-HRES)", yscale="log", yticks=[1.2, 1.5, 2, 3, 4], yticklabels=["1.2", "1.5", "2", "3", "4"], title="(a) Training rule")
    for million, shown, shade, marker in points:  # (b) one point per run
        axes[1].scatter(shown, million, s=26, color=shade, edgecolors="white", marker=marker, linewidths=0.6, zorder=3 if marker == "o" else 2)
    axes[1].set(ylabel="Parameters (millions)", xlabel="Score (RMSE / IFS-HRES), lower is better", yscale="log", ylim=(2.2, 34), yticks=[2.7, 5.3, 9.9, 20], yticklabels=["2.7", "5.3", "9.9", "20"], title="(b) Size")
    handles = axes[0].get_legend_handles_labels()[0] + [plt.Line2D([], [], color=SOFT, marker="s", ls="", ms=4.5, label="separate weights")]
    fig.legend(handles=handles, loc="outside lower center", ncols=6, frameon=False, fontsize=6.8)
    for ax in axes:  # same look in both panels
        ax.minorticks_off()
        ax.grid(color=GRID, lw=0.5)
    fig.savefig(PLACES.out / "loop.pdf")


def k_scores(folder: Path) -> dict:
    """{K: score} from the saved errors: mean RMSE / IFS-HRES over the 19 variables at days 1, 3 and 5."""
    sweep, reference = np.load(folder / "k_sweep.npz"), IFS_2020["hres_rmse"]
    names, leads, kept = sweep["variables"].tolist(), sweep["leads"].tolist(), [v for v in reference if "wind_speed" not in v]
    return {int(k): float(np.mean([[sweep["rmse"][i][leads.index(h)][names.index(v)] / reference[v][str(h)] for v in kept] for h in (24, 72, 120)]))
            for i, k in enumerate(sweep["loops"])}


def passes() -> None:
    """Figure: the main model with other numbers of passes, before and after training at K = 4, and by lead time."""
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5), constrained_layout=True)
    for name, colour, label, at in (("after_k4", ORANGE, "after training at K = 4", (7.3, 2.45)), ("base_full", BLUE, "after training with random K", (4.6, 0.80))):  # one line per model
        score = k_scores(PLACES.loop_dir / name)
        axes[0].plot(list(score), list(score.values()), color=colour, lw=1.8, marker="o", ms=3.5)
        axes[0].text(*at, label, fontsize=7)
    axes[0].axhline(1, color=SOFT, lw=0.7, ls=(0, (4, 3)))
    axes[0].text(12.2, 0.96, "IFS-HRES", fontsize=6.5, color=SOFT, ha="right", va="top")
    axes[0].set(yscale="log", ylim=(0.72, 6), yticks=[1, 2, 3, 5], yticklabels=["1", "2", "3", "5"], xticks=[1, 2, 4, 6, 8, 10, 12], xlabel="Passes K at test time", ylabel="Score (RMSE / IFS-HRES)", title="(a) Training at one K fixes the loop")
    axes[0].minorticks_off()
    sweep = np.load(PLACES.loop_dir / "base_full/k_sweep.npz")
    names, leads, loops = sweep["variables"].tolist(), sweep["leads"].tolist(), sweep["loops"].tolist()
    columns, keep = [names.index(v) for v in SCORED if "wind_speed" not in v], [i for i, k in enumerate(loops) if 2 <= k <= 10]
    for day, shade in ((1, "#a9cbf3"), (3, "#5fa0eb"), (5, "#257de0"), (10, "#0c3a75")):  # one line per lead time
        x = sweep["rmse"][:, leads.index(24 * day)][:, columns]
        axes[1].plot([loops[i] for i in keep], ((x / x[loops.index(4)]).mean(1)[keep] - 1) * 100, color=shade, lw=1.8, marker="o", ms=3.5, label=f"day {day}")
    axes[1].axhline(0, color=SOFT, lw=0.6)
    axes[1].set(xticks=range(2, 11), xlabel="Passes K at test time", ylabel="RMSE compared with K = 4 (%)", title="(b) Random-K model by lead time")
    axes[1].legend(frameon=False, fontsize=6.8)
    for ax in axes:
        ax.grid(color=GRID, lw=0.5)
    fig.savefig(PLACES.out / "passes.pdf")


def coastline(path: Path = COAST):
    """Coastline points (longitude, latitude) from the Natural Earth 1:50m file, read without extra packages."""
    import struct
    if not path.exists():
        raise FileNotFoundError(f"{path}: get ne_50m_coastline.zip from https://www.naturalearthdata.com/downloads/50m-physical-vectors/ and unpack it there")
    raw, at = path.read_bytes(), 100
    while at < len(raw):  # one record per line
        length = struct.unpack(">i", raw[at + 4:at + 8])[0] * 2
        parts, points = struct.unpack("<2i", raw[at + 44:at + 52])
        begin = list(struct.unpack(f"<{parts}i", raw[at + 52:at + 52 + 4 * parts])) + [points]
        xy = np.frombuffer(raw, "<f8", 2 * points, at + 52 + 4 * parts).reshape(-1, 2)
        yield from (xy[a:b] for a, b in zip(begin[:-1], begin[1:]))
        at += 8 + length


def heatwave() -> None:
    """Figure: Pacific Northwest, June 2021. Maps from six days before, and the land mean of the box by starting day."""
    sys.path.insert(0, str(REPO / "experiments/heatwave"))
    from run import EVENTS, box_weights
    name = "pacific_northwest_2021"
    if not (PLACES.heatwave_dir / f"{name}_loocas.npz").exists():
        print("heatwave figure: waiting for results")
        return
    o, ours = np.load(PLACES.heatwave_dir / f"{name}_observed.npz"), np.load(PLACES.heatwave_dir / f"{name}_loocas.npz")["loocas"] - 273.15
    ifs, era5, lat, lon = o["ifs"] - 273.15, o["era5"] - 273.15, o["lat"], o["lon"]
    _, _, south, north, west, east = EVENTS[name]
    fig = plt.figure(figsize=(6.5, 3.9), constrained_layout=True)
    grid = fig.add_gridspec(2, 5, height_ratios=[1, 1.05])
    ramp = LinearSegmentedColormap.from_list("t", ["#fff6ee", "#fbc9a9", "#f47230", "#b23f08", "#4f1a00"])
    signed = LinearSegmentedColormap.from_list("d", ["#0c3a75", "#257de0", "#a9cbf3", "#ffffff", "#fbc9a9", "#f47230", "#8f3407"])
    columns = np.nonzero((lon >= west % 360 - 3) & (lon <= east % 360 + 3))[0]
    rows = np.nonzero((lat >= south - 3) & (lat <= north + 3))[0]
    ahead = {"Loocas": ours[5].mean(0), "IFS-ENS": ifs[5].mean(0)}      # ensemble means of the forecasts from six days before
    maps = [("ERA5", era5), *ahead.items(), *((f"{k} \u2212 ERA5", x - era5) for k, x in ahead.items())]
    axes = [fig.add_subplot(grid[0, i]) for i in range(5)]
    images = []
    for i, (ax, (title, x)) in enumerate(zip(axes, maps)):  # one map each: three temperatures, two errors
        colours = {"cmap": ramp, "vmin": 5, "vmax": 45} if i < 3 else {"cmap": signed, "vmin": -8, "vmax": 8}
        images.append(ax.pcolormesh(lon[columns] - 360, lat[rows], x[np.ix_(columns, rows)].T, shading="nearest", rasterized=True, **colours))
        for xy in coastline():
            ax.plot(xy[:, 0], xy[:, 1], color=INK, lw=0.5)
        ax.plot([west, east, east, west, west], [south, south, north, north, south], color=INK, lw=0.7, ls=(0, (4, 2)))
        ax.set(xlim=(west - 1, east + 1), ylim=(south - 1, north + 1), xticks=[-130, -110], yticks=[40, 50, 60])
        ax.set_title(title, fontsize=7.5)
        ax.tick_params(labelleft=i == 0)
        ax.set_aspect(1 / np.cos(np.deg2rad(52)))
        ax.spines[:].set_visible(True)
    for im, part, label in ((images[0], axes[:3], "2 m temperature (°C)"), (images[3], axes[3:], "Error (°C)")):  # one colour bar below each group
        bar = fig.colorbar(im, ax=part, location="bottom", shrink=0.6, aspect=26, pad=0.02)
        bar.set_label(label)
        bar.outline.set_visible(False)
    w, ax = box_weights(name, lat, lon, o["land"]), fig.add_subplot(grid[1, :])
    truth = (era5 * w).sum()
    for x, colour, shift, label in ((ours, BLUE, -0.16, "Loocas"), (ifs, ORANGE, 0.16, "IFS-ENS")):  # members as a box: 5-95% and middle half
        mean, days = (x * w).sum((-2, -1)), np.arange(1, 11) + shift
        q = np.quantile(mean, [0.05, 0.25, 0.5, 0.75, 0.95], axis=1)
        ax.vlines(days, q[0], q[4], color=colour, lw=1.4)
        ax.vlines(days, q[1], q[3], color=colour, lw=6, label=label)
        ax.scatter(days, q[2], s=9, color="white", zorder=3)
    ax.axhline(truth, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(10.55, truth + 0.15, "ERA5", ha="left", fontsize=7)
    ax.set(xlim=(10.6, 0.4), xticks=range(1, 11), xlabel="Start of the forecast (days before the peak)", ylabel="Land mean in the box (°C)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    fig.savefig(PLACES.out / "heatwave.pdf", dpi=300)


def cyclones() -> None:
    """Figure: tracks of all members for two hurricanes of the main test that kept 34 kt for 120 hours; table: mean errors over all hurricanes."""
    results, tracks = json.loads((PLACES.cyclone_dir / "scores.json").read_text()), np.load(PLACES.cyclone_dir / "tracks.npz")
    storms = json.loads((PLACES.cyclone_dir / "best_tracks_2020.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.9), constrained_layout=True)
    for row, storm in zip(axes, ("DELTA", "EPSILON")):  # one storm per row
        best, start = storms[storm], results["starts"][storm]
        times = [str(np.datetime64(start) + np.timedelta64(h, "h"))[:16] for h in range(0, 121, 6)]
        seen = np.array([best[t][:2] for t in times])
        every = np.concatenate([seen] + [tracks[f"{storm}|{start}|{m}"][..., :2].reshape(-1, 2) for m in ("loocas", "ifs")])
        (south, west), (north, east) = np.nanquantile(every, 0.01, axis=0) - 2, np.nanquantile(every, 0.99, axis=0) + 2
        extra = max(0, 1.45 * (north - south) / np.cos(np.deg2rad((south + north) / 2)) - (east - west)) / 2  # fill the width of the panel
        west, east = west - extra, east + extra
        for ax, model, light, dark, title in zip(row, ("loocas", "ifs"), (BLUE, ORANGE), ("#0c3a75", "#8f3407"), ("Loocas", "IFS-ENS")):  # one map per model
            for line in coastline():
                ax.plot(line[:, 0], line[:, 1], color="#8b8a86", lw=0.5)
            x = np.concatenate([np.full((50, 1, 2), seen[0]), tracks[f"{storm}|{start}|{model}"][..., :2]], 1)
            for member in x:
                ax.plot(member[:, 1] - 360, member[:, 0], color=light, lw=0.6, alpha=0.35)
            ax.plot(seen[:, 1] - 360, seen[:, 0], color=INK, lw=1.5, label="best track")
            mean = np.nanmean(x, 0)[np.isfinite(x[..., 0]).sum(0) >= 20]
            ax.plot(mean[:, 1] - 360, mean[:, 0], color=dark, lw=1.5, ls=(0, (4, 1.5)), label="ensemble mean")
            ax.plot([], [], color=light, lw=0.8, label="members")
            for h, n in ((48, 4), (72, 6), (96, 7), (120, 8)):  # the same time on both tracks
                ax.plot(seen[h // 6, 1] - 360, seen[h // 6, 0], "o", color=INK, ms=4, zorder=5)
                ax.plot(mean[n, 1] - 360, mean[n, 0], "o", mfc="white", mec=dark, mew=1.1, ms=4, zorder=5)
                ax.annotate(f"{h} h", (seen[h // 6, 1] - 360, seen[h // 6, 0]), xytext=(7, -2), textcoords="offset points", fontsize=6.5, zorder=6,
                            bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 0.5})
            ax.plot(seen[0, 1] - 360, seen[0, 0], "*", color="#eda100", mec=INK, mew=0.6, ms=10, zorder=5)
            ax.set(xlim=(west - 360, east - 360), ylim=(south, north), aspect=1 / np.cos(np.deg2rad((south + north) / 2)))
            ax.set_title(f"{storm.capitalize()}: {title}", loc="left")
            ax.grid(color=GRID, lw=0.4)
        row[0].set_ylabel("Latitude (°)")
    axes[1, 0].legend(frameon=True, framealpha=0.85, edgecolor="none", fontsize=6.3, loc="upper left")
    for ax in axes[1]:
        ax.set_xlabel("Longitude (°)")
    fig.savefig(PLACES.out / "cyclones.pdf")
    lines = []
    for test, title in (("one_start", "One start per storm, about 48\\,h before peak wind"), ("all_starts", "All 00\\,UTC starts")):  # two blocks of the table
        e = [results[test][str(h)] for h in (24, 48, 72, 96, 120)]
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}}\\\\")
        for i, name in enumerate(("Loocas", "IFS-ENS")):
            cells = [f"{x['members_mean_km'][i]:.0f} \\pm {x['std_between_storms_km'][i]:.0f}" for x in e]
            lines.append(f"{name} & " + " & ".join(f"$\\mathbf{{{c}}}$" if x["members_mean_km"][i] < x["members_mean_km"][1 - i] else f"${c}$" for c, x in zip(cells, e)) + r"\\")
        lines.append("Storms (starts) & " + " & ".join(f"{x['storms']} ({x['starts']})" for x in e) + r"\\")
        lines += [r"\midrule"] if test == "one_start" else []
    (PLACES.out / "cyclone_rows.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    """Command line, see the top of this file."""
    parts, results = ["frontier", "ssr", "scorecard", "passes", "loop", "heatwave", "cyclones"], REPO / "experiments/other_eval/results"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("parts", nargs="*", help=f"default: all of {' '.join(parts)}")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ref-dir", type=Path, default=REPO / "data/reference", help="from `loocas download reference`")
    p.add_argument("--timing-dir", type=Path, default=results / "a100_80gb", help="output of other_eval/timing.py")
    p.add_argument("--skill-dir", type=Path, default=results / "skill", help="output of other_eval/skill.py")
    p.add_argument("--loop-dir", type=Path, default=REPO / "runs/loop", help="output of loop_ablation/, two-epoch runs and the sweeps of the main model")
    p.add_argument("--heatwave-dir", type=Path, default=REPO / "runs/heatwave", help="output of heatwave/run.py")
    p.add_argument("--cyclone-dir", type=Path, default=REPO / "runs/cyclones", help="output of cyclones/run.py")
    p.parse_args(namespace=PLACES)
    PLACES.out.mkdir(parents=True, exist_ok=True)
    needs = {"frontier": PLACES.timing_dir, "ssr": official(), "scorecard": official(), "passes": PLACES.loop_dir / "after_k4/k_sweep.npz", "loop": PLACES.loop_dir,
             "heatwave": PLACES.heatwave_dir, "cyclones": PLACES.cyclone_dir / "scores.json"}
    for part in PLACES.parts or parts:  # one figure each
        assert part in parts, f"unknown figure {part}"
        if needs[part].exists():
            globals()[part]()
        else:
            print(f"{part}: skipped, {needs[part]} does not exist")


if __name__ == "__main__":
    main()
