"""Figures and tables of the appendix, from the same result files as make_figures.py and a few more.

    uv run --with matplotlib python experiments/paper_figures/appendix.py --out figures --more-dir runs/appendix
    ... appendix.py skill_det maps --out figures --more-dir runs/appendix       # only some

README.md lists where the files in --more-dir come from. A part whose files do not exist is skipped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import make_figures as main_figures
from make_figures import (AQUA, BLUE, DETERMINISTIC, EIGHT, END, GRID, INDEX, INK, MAGENTA, ORANGE, OURS_DET, OURS_ENS, PLACES, REPO, SOFT, YELLOW, coastline, official, score_file, table)
from loocas.evaluation.compare import COUNTED
from loocas.evaluation.compare import scores as read_scores
from loocas.evaluation.grid import SCORED

VIOLET = "#6b4fbb"
SHORT = {"geopotential": "Z", "temperature": "T", "u_component_of_wind": "U", "v_component_of_wind": "V", "specific_humidity": "Q"}
SURFACE = {"2m_temperature": "T2m", "mean_sea_level_pressure": "MSLP", "10m_u_component_of_wind": "U10", "10m_v_component_of_wind": "V10"}
STYLE = {"Loocas": (BLUE, "-", 2.0), "GraphCast": (MAGENTA, "-", 1.1), "Pangu-Weather": (YELLOW, "-", 1.1), "FuXi": (AQUA, "-", 1.1), "Stormer": (VIOLET, "-", 1.1),
         "Sonny": (SOFT, (0, (3, 1.5)), 1.1), "ArchesWeather-Mx4": (INK, (0, (1, 1)), 1.1), "IFS-HRES": (ORANGE, "-", 1.1), "IFS-ENS": (ORANGE, "-", 1.4),
         "GenCast": (MAGENTA, "-", 1.1), "ArchesWeatherGen": (INK, (0, (1, 1)), 1.1), "U-Cast": (AQUA, "-", 1.1), "NeuralGCM-ENS": (VIOLET, "-", 1.1)}
DET_FILES = {"Loocas": OURS_DET, **{k: v[2] for k, v in DETERMINISTIC.items() if "ours" not in k}}
MEMBERS = {"Loocas": OURS_ENS, "GenCast": "official:gencast", "ArchesWeatherGen": "official:arches_weather_gen", "U-Cast": "run:u_cast", "NeuralGCM-ENS": "official:neuralgcm_ens"}
DIVERGING = LinearSegmentedColormap.from_list("d", ["#0c3a75", "#257de0", "#a9cbf3", "#f4f4f4", "#f9c3a5", "#f47230", "#8f3405"])


def symbol(name: str) -> str:
    """geopotential_500 -> Z500."""
    if name in SURFACE:
        return SURFACE[name]
    head, level = name.rsplit("_", 1)
    return SHORT[head] + level


def panels(values: dict, days, ylabel: str, file: str, line=None, ylim=None) -> None:
    """One panel for each of the 19 variables. values: {model: (days, 23)}; models without a variable are left out of its panel."""
    order = [v for head in ("geopotential", "temperature", "specific_humidity", "u_component_of_wind", "v_component_of_wind") for v in (f"{head}_{level}" for level in (500, 700, 850))]
    places = [(r, c) for r in range(5) for c in range(3)] + [(r, 3) for r in range(4)]
    fig, axes = plt.subplots(5, 4, figsize=(6.5, 7.4), sharex=True, constrained_layout=True, sharey=ylim is not None)
    for (r, c), v in zip(places, order + list(SURFACE)):  # the last column holds the surface
        ax = axes[r, c]
        for model, x in values.items():
            colour, dash, width = STYLE[model]
            ax.plot(days, x[:, SCORED.index(v)], color=colour, ls=dash, lw=width, zorder=3 if model == "Loocas" else 2)
        if line is not None:
            ax.axhline(line, color=SOFT, lw=0.7, ls=(0, (4, 3)), zorder=1)
        ax.set_title(symbol(v), loc="left")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set(xticks=[1, 4, 7, 10])
        if ylim:
            ax.set_ylim(*ylim)
    axes[4, 3].axis("off")
    axes[4, 3].legend(handles=[plt.Line2D([], [], color=STYLE[m][0], ls=STYLE[m][1], lw=STYLE[m][2], label=m) for m in values], frameon=False, loc="center", fontsize=7)
    fig.supxlabel("Lead time (days)", fontsize=7.5)
    fig.supylabel(ylabel, fontsize=7.5)
    fig.savefig(PLACES.out / file)
    plt.close(fig)


def skill_det() -> None:
    """RMSE skill against IFS-HRES for 19 variables."""
    days, ref = range(1, 11), table("official:hres", "rmse", range(1, 11))
    panels({m: (1 - table(f, "rmse", days) / ref) * 100 for m, f in DET_FILES.items()}, days, "RMSE skill against IFS-HRES (%)", "skill_det.pdf", line=0)


def skill_ens() -> None:
    """CRPS skill against IFS-ENS for 19 variables."""
    days, ref = range(1, 11), table("official:ens", "crps", range(1, 11))
    panels({m: (1 - table(f, "crps", days) / ref) * 100 for m, f in MEMBERS.items()}, days, "CRPS skill against IFS-ENS (%)", "skill_ens.pdf", line=0)


def spread_ratio(source, days) -> np.ndarray:
    """Spread / error. The correction for the finite ensemble raises this ratio, so a file in which it lowers the value stores error / spread."""
    x, plain = table(source, "unbiased_spread_skill", days), None
    with xr.open_dataset(score_file(source), decode_timedelta=True) as d:
        if any(str(k).startswith("spread_skill.") for k in d.data_vars):
            plain = np.array([read_scores(d, "spread_skill", day) for day in days], dtype=float)
    return 1 / x if plain is not None and np.nanmean(x / plain) < 1 else x


def ssr_all() -> None:
    """Spread-skill ratio for 19 variables."""
    days = range(1, 11)
    chosen = {"Loocas": OURS_ENS, "IFS-ENS": "official:ens", "GenCast": "official:gencast", "ArchesWeatherGen": "official:arches_weather_gen", "U-Cast": "run:u_cast"}
    values = {m: spread_ratio(f, days) for m, f in chosen.items()}
    panels(values, days, "Spread / error", "ssr_all.pdf", line=1, ylim=(0.55, 1.25))
    print("spread / error, mean over 19 variables, days 1, 5, 10:", {m: np.nanmean(x[:, COUNTED], 1)[[0, 4, 9]].round(3).tolist() for m, x in values.items()})


def ranks() -> None:
    """How often ERA5 has each rank among the 50 members."""
    d = np.load(PLACES.more_dir / "ranks_loocas.npz")
    names, leads = d["variables"].tolist(), d["leads"].tolist()
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 2.9), sharex=True, sharey=True, constrained_layout=True)
    for ax, (v, name) in zip(axes.flat, EIGHT.items()):  # one panel per variable
        for day, colour in ((1, "#a9cbf3"), (5, "#257de0"), (10, "#0c3a75")):
            x = d["counts"][leads.index(24 * day), names.index(v)]
            ax.step(np.arange(1, 52), x / x.mean(), where="mid", color=colour, lw=1.2, label=f"day {day}")
        ax.axhline(1, color=SOFT, lw=0.7, ls=(0, (4, 3)))
        ax.set_title(name, loc="left")
        ax.set(ylim=(0, 2.6), xticks=[1, 26, 51])
        ax.grid(axis="y", color=GRID, lw=0.5)
    axes[0, 0].legend(frameon=False, fontsize=6.5, loc="upper center")
    fig.supxlabel("Rank of ERA5 among the 50 members", fontsize=7.5)
    fig.supylabel("Frequency / flat histogram", fontsize=7.5)
    fig.savefig(PLACES.out / "ranks.pdf")


REGIONS = {"global": "Global", "tropics": "Tropics", "northern-hemisphere": "Northern extratropics", "southern-hemisphere": "Southern extratropics", "europe": "Europe", "north-america": "North America",
           "east-asia": "East Asia", "ausnz": "Australia, New Zealand", "arctic": "Arctic", "antarctic": "Antarctic"}


def regions() -> None:
    """Mean change of the error over 19 variables by region and lead time."""
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True, constrained_layout=True)
    for ax, ours, metric, ref, title in ((axes[0], OURS_DET, "rmse", "hres", "(a) Deterministic forecast vs IFS-HRES: RMSE"), (axes[1], OURS_ENS, "crps", "ens", "(b) Ensemble vs IFS-ENS: CRPS")):
        with xr.open_dataset(ours, decode_timedelta=True) as a, xr.open_dataset(official() / (ref + END), decode_timedelta=True) as b:
            x = np.array([[np.mean((read_scores(a, metric, day, r) / read_scores(b, metric, day, r) - 1)[COUNTED]) * 100 for day in range(1, 11)] for r in REGIONS])
        ax.imshow(x, cmap=DIVERGING, norm=TwoSlopeNorm(0, -25, 25), aspect="auto")
        for (i, j), v in np.ndenumerate(x):  # the number in every cell
            ax.text(j, i, f"{v:+.0f}" if metric == "rmse" else f"{v:+.1f}", ha="center", va="center", fontsize=5.6, color="white" if abs(v) > 15 else INK)
        ax.set(xticks=range(10), xticklabels=range(1, 11), yticks=range(len(REGIONS)), yticklabels=REGIONS.values(), xlabel="Lead time (days)")
        ax.set_title(title, fontsize=7.6)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.savefig(PLACES.out / "regions.pdf")


WB2_NAMES = {"FuXi": "FuXi", "Pangu-Weather": "Pangu-Weather", "GraphCast": "GraphCast", "IFS HRES": "IFS-HRES"}


def own_spectra(name: str, kind: str) -> tuple:
    """({(lead, variable): power / ERA5}) of one of our own files, between 30 and 60 degrees latitude."""
    d = np.load(PLACES.more_dir / f"spectra/{name}.npz")
    kinds, leads, names = d["kinds"].tolist(), d["leads"].tolist(), d["variables"].tolist()
    x = d["power"][:, :, d["bands"].tolist().index("30-60")]
    return {(lead, v): x[i, kinds.index(kind), names.index(v)] / x[i, kinds.index("era5"), names.index(v)] for i, lead in enumerate(leads) for v in names}


def spectra() -> None:
    """Power by wavenumber relative to ERA5, deterministic forecasts and ensemble members."""
    shown = {"geopotential_500": "Z500", "temperature_850": "T850", "specific_humidity_700": "Q700", "u_component_of_wind_850": "U850", "2m_temperature": "T2m"}
    deterministic = {"Loocas": own_spectra("loocas_det", "forecast"), "Stormer": own_spectra("stormer", "members")}
    member = {"Loocas": own_spectra("loocas_ens", "members"), "U-Cast": own_spectra("u_cast", "members")}
    waves, report = np.arange(121), {}
    for file, days, ours in (("spectra.pdf", (1, 5, 10), deterministic), ("spectra_ens.pdf", (1, 5, 10), member)):  # one figure each
        fig, axes = plt.subplots(3, 5, figsize=(6.5, 4.4), sharex=True, sharey=True, constrained_layout=True)
        used = {}
        for (i, j), ax in np.ndenumerate(axes):
            v, day = list(shown)[j], days[i]
            curves = {m: (waves[1:101], x[24 * day, v][1:101]) for m, x in ours.items()}
            if file == "spectra.pdf":
                data = json.loads((PLACES.more_dir / f"wb2_spectra/{shown[v]}_{24 * day:03d}h.json").read_text())["response"]["graph"]["figure"]["data"]
                raw = {t["name"]: np.array(t["y"], float)[1:101] for t in data}
                curves.update({name: (waves[1:101], raw[k] / raw["ERA5"]) for k, name in WB2_NAMES.items() if k in raw})
            else:
                curves["Loocas, ensemble mean"] = waves[1:101], own_spectra("loocas_ens", "ensemble_mean")[24 * day, v][1:101]
            for m, (k, y) in curves.items():  # one line per model
                colour, dash, width = STYLE.get(m, (BLUE, (0, (3, 1.5)), 1.1))
                used[m] = ax.plot(k, y, color=colour, ls=dash, lw=width, zorder=3 if m == "Loocas" else 2)[0]
                report[file, m, shown[v], day] = float(np.mean(y[30:60]))
            ax.axhline(1, color=SOFT, lw=0.7, ls=(0, (4, 3)), zorder=1)
            ax.set(xscale="log", yscale="log", ylim=(0.03, 6), yticks=[0.1, 0.3, 1, 3], yticklabels=["0.1", "0.3", "1", "3"], xticks=[1, 10, 100], xticklabels=["1", "10", "100"])
            ax.minorticks_off()
            ax.grid(color=GRID, lw=0.5)
            if i == 0:
                ax.set_title(shown[v], loc="left")
            if j == 0:
                ax.set_ylabel(f"Day {day}")
        fig.supxlabel("Zonal wavenumber", fontsize=7.5)
        fig.supylabel("Power / ERA5", fontsize=7.5)
        fig.legend(used.values(), used.keys(), loc="outside upper center", ncols=6, frameon=False, fontsize=7)
        fig.savefig(PLACES.out / file)
    for key, x in report.items():  # numbers for the text
        print("power / ERA5 at wavenumbers 31-60", *key, round(x, 2))


FIELDS = {"geopotential_500": ("Z500 (dam)", 1 / 98.0665, "RdYlBu_r", 12), "temperature_850": ("T850 (°C)", 1, "RdYlBu_r", 8), "specific_humidity_700": ("Q700 (g/kg)", 1000, "YlGnBu", 4),
          "2m_temperature": ("T2m (°C)", 1, "RdYlBu_r", 8), "10m_u_component_of_wind": ("U10 (m/s)", 1, "PuOr", 8)}


def world(ax, field: np.ndarray, colours, low: float, high: float):
    """A global map with coastlines; longitudes from -180 to 180."""
    im = ax.imshow(np.roll(field, field.shape[1] // 2, 1), origin="lower", extent=(-180, 180, -90, 90), cmap=colours, vmin=low, vmax=high, aspect=1.0, interpolation="nearest", rasterized=True)
    for line in coastline():
        if len(line) > 40:
            ax.plot(line[:, 0], line[:, 1], color=INK, lw=0.25)
    ax.set(xticks=[], yticks=[], xlim=(-180, 180), ylim=(-90, 90))
    ax.spines[:].set_visible(True)
    return im


def colour_bar(fig, im, axes, extend: str = "both") -> None:
    """A small bar to the right of a row."""
    bar = fig.colorbar(im, ax=axes, shrink=0.85, aspect=12, pad=0.01, extend=extend)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=5.8, length=2)


def maps() -> None:
    """Global fields and errors of one forecast of ordinary quality."""
    d = np.load(PLACES.more_dir / "maps_data.npz")
    names, days = d["variables"].tolist(), d["days"].tolist()

    def show(key: str, day: int, v: str) -> np.ndarray:
        """A field in the units of the figure."""
        x = d[key][days.index(day)]
        x = x[..., names.index(v), :, :] * FIELDS[v][1]
        return x - 273.15 if key != "spread" and "temperature" in v else x

    # (1) ERA5, forecast and error of five variables at day 5
    fig, axes = plt.subplots(5, 3, figsize=(6.5, 6.1), constrained_layout=True)
    for row, v in zip(axes, FIELDS):
        label, _, colours, top = FIELDS[v]
        truth, forecast = show("era5", 5, v), show("deterministic", 5, v)
        low, high = (-20, 20) if "wind" in v else (0, np.quantile(truth, 0.995)) if "humid" in v else np.quantile(truth, [0.005, 0.995])
        world(row[0], truth, colours, low, high)
        colour_bar(fig, world(row[1], forecast, colours, low, high), row[:2])
        colour_bar(fig, world(row[2], forecast - truth, DIVERGING, -top, top), row[2])
        row[0].set_ylabel(label)
    for ax, title in zip(axes[0], ("ERA5", "Loocas, day 5", "Loocas minus ERA5")):
        ax.set_title(title)
    fig.savefig(PLACES.out / "maps_single.pdf", dpi=250)

    # (2) growth of the error
    fig, axes = plt.subplots(5, 4, figsize=(6.5, 5.0), constrained_layout=True)
    for row, v in zip(axes, FIELDS):
        for ax, day in zip(row, (1, 3, 5, 10)):  # one lead time each
            im = world(ax, show("deterministic", day, v) - show("era5", day, v), DIVERGING, -FIELDS[v][3], FIELDS[v][3])
        colour_bar(fig, im, row)
        row[0].set_ylabel(FIELDS[v][0])
    for ax, day in zip(axes[0], (1, 3, 5, 10)):
        ax.set_title(f"Day {day}")
    fig.savefig(PLACES.out / "maps_error.pdf", dpi=250)

    # (3) the ensemble: two variables, three lead times
    fig, axes = plt.subplots(6, 4, figsize=(6.5, 6.0), constrained_layout=True)
    heat = LinearSegmentedColormap.from_list("heat", ["#fdf8f3", "#fbd0ae", "#f08a3c", "#c2500d", "#5e1c00"])
    for i, (v, top) in enumerate((("geopotential_500", 16), ("specific_humidity_700", 3))):
        for j, day in enumerate((1, 5, 10)):  # one row each
            row, truth = axes[3 * i + j], show("era5", day, v)
            low, high = (0, 10) if "humid" in v else np.quantile(truth, [0.005, 0.995])
            world(row[0], truth, FIELDS[v][2], low, high)
            colour_bar(fig, world(row[1], show("members", day, v)[0], FIELDS[v][2], low, high), row[:2])
            world(row[2], np.abs(show("mean", day, v) - truth), heat, 0, top)
            colour_bar(fig, world(row[3], show("spread", day, v), heat, 0, top), row[2:], "max")
            row[0].set_ylabel(f"{FIELDS[v][0].split()[0]}, day {day}")
    for ax, title in zip(axes[0], ("ERA5", "One member", "Error of the mean", "Spread")):
        ax.set_title(title)
    fig.savefig(PLACES.out / "maps_ens.pdf", dpi=250)


UNITS = {"Z500": (1, "m$^2$/s$^2$", ".1f"), "T850": (1, "K", ".2f"), "Q700": (1000, "g/kg", ".3f"), "U850": (1, "m/s", ".2f"), "V850": (1, "m/s", ".2f"), "T2m": (1, "K", ".2f"), "U10": (1, "m/s", ".2f"),
         "MSLP": (0.01, "hPa", ".2f")}


def raw_tables() -> None:
    """Raw RMSE and CRPS of all models for eight variables; the best value of each column is bold."""
    days = (1, 3, 5, 7, 10)
    for file, metric, first, models in (("rmse_rows.tex", "rmse", ("IFS-HRES", "official:hres"), DET_FILES), ("crps_rows.tex", "crps", ("IFS-ENS", "official:ens"), MEMBERS)):
        values = {m: table(f, metric, days) for m, f in [first, *models.items()]}
        lines = []
        for k in range(0, 8, 2):  # two variables next to each other
            two = list(EIGHT.values())[k:k + 2]
            heads = [f"\\multicolumn{{5}}{{c}}{{{n} ({UNITS[n][1]})}}" for n in two]
            lines += ([r"\midrule"] if k else []) + [" & " + " & ".join(heads) + r"\\", r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}"]
            for m, x in values.items():
                cells = []
                for i, n in enumerate(two):
                    scale, _, form = UNITS[n]
                    column = INDEX[k + i]
                    for day in range(5):
                        v, best = x[day, column], np.nanmin([y[day, column] for y in values.values()])
                        cells.append("--" if np.isnan(v) else rf"\textbf{{{v * scale:{form}}}}" if format(v * scale, form) == format(best * scale, form) else f"{v * scale:{form}}")
                lines.append(f"{m} & " + " & ".join(cells) + r"\\")
        (PLACES.out / file).write_text("\n".join(lines) + "\n")


def all_variables() -> None:
    """RMSE, CRPS and spread / error of Loocas for all 69 variables on its own grid."""
    from loocas.config import VARIABLES
    one, many, days, lines = np.load(PLACES.more_dir / "native_det.npz"), np.load(PLACES.more_dir / "native_ens.npz"), (1, 3, 5, 10), []
    get = lambda d, metric, day, v: d["scores"][d["metrics"].tolist().index(metric), d["leads"].tolist().index(24 * day), d["variables"].tolist().index(v)]
    for v in VARIABLES:  # one row each
        scale = 1000 if "humidity" in v else 0.01 if "pressure" in v else 1
        head = SHORT.get(v.rsplit("_", 1)[0], "")
        rmse = [np.sqrt(get(one, "mse", day, v)) * scale for day in days]
        crps = [get(many, "crps", day, v) * scale for day in days]
        ratio = [np.sqrt(get(many, "var", day, v) / (get(many, "mse", day, v) - get(many, "var", day, v) / 50)) for day in days]
        digits = lambda x: f"{x:.1f}" if head == "Z" else f"{x:.4f}" if x < 0.1 else f"{x:.3f}" if head == "Q" else f"{x:.2f}"
        if v.endswith("_50"):
            lines.append(r"\midrule")
        lines.append(f"{symbol(v)} & " + " & ".join([digits(x) for x in rmse + crps] + [f"{x:.2f}" for x in ratio]) + r"\\")
    (PLACES.out / "all_variables_rows.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    """Command line, see the top of this file."""
    parts = ["skill_det", "skill_ens", "ssr_all", "ranks", "regions", "spectra", "maps", "raw_tables", "all_variables"]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("parts", nargs="*", help=f"default: all of {' '.join(parts)}")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ref-dir", type=Path, default=REPO / "data/reference")
    p.add_argument("--skill-dir", type=Path, default=REPO / "experiments/other_eval/results/skill")
    p.add_argument("--more-dir", type=Path, default=REPO / "runs/appendix")
    p.parse_args(namespace=main_figures.PLACES)
    PLACES.out.mkdir(parents=True, exist_ok=True)
    for part in PLACES.parts or parts:  # one after the other
        assert part in parts, f"unknown part {part}"
        try:
            globals()[part]()
        except FileNotFoundError as e:
            print(f"{part}: skipped, {e}")


if __name__ == "__main__":
    main()
