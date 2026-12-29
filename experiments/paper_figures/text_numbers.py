"""The scores that the text of the paper quotes, computed from the score files.

    python experiments/paper_figures/text_numbers.py --ref-dir data/reference/scores --skill-dir experiments/other_eval/results/skill

--det and --ens take other score files of Loocas, for example those of its first version. --before compares with such a file.
"""
import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from loocas.evaluation.compare import COUNTED, scores
from loocas.evaluation.grid import SCORED

ROOT = Path(__file__).resolve().parents[2]
EIGHT = [SCORED.index(v) for v in ("geopotential_500", "temperature_850", "specific_humidity_700", "u_component_of_wind_850", "v_component_of_wind_850",
                                   "2m_temperature", "10m_u_component_of_wind", "mean_sea_level_pressure")]
DAYS = range(1, 11)

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--ref-dir", type=Path, required=True, help="official score files of WeatherBench")
p.add_argument("--skill-dir", type=Path, required=True, help="output of other_eval/skill.py")
p.add_argument("--det", type=Path, default=ROOT / "scores/loocas_det_vs_era5_240x121_2020.nc")
p.add_argument("--ens", type=Path, default=ROOT / "scores/loocas_ens_vs_era5_240x121_2020.nc")
p.add_argument("--before", type=Path, nargs=2, metavar=("DET", "ENS"))
a = p.parse_args()


def table(path: Path, metric: str, region: str = "global") -> np.ndarray:
    """(10 days, 23 variables)."""
    with xr.open_dataset(path, decode_timedelta=True) as ds:
        rows = [scores(ds, metric, d, region) for d in DAYS]
    return np.stack([np.full(len(SCORED), np.nan) if r is None else r for r in rows])


def percent(x) -> list:
    """Rounded to 0.1%."""
    return (100 * np.asarray(x)).round(1).tolist()


for title, ours, metric, reference, before in (("Deterministic, RMSE against IFS-HRES", a.det, "rmse", "hres", a.before and a.before[0]),
                                               ("Ensemble, CRPS against IFS-ENS", a.ens, "crps", "ens", a.before and a.before[1])):
    if not ours.exists():
        continue
    print(f"\n{title}\n")
    x, ref = table(ours, metric), a.ref_dir / f"{reference}_vs_era5_240x121_2020.nc"
    ratio = (x / table(ref, metric))[:, COUNTED]
    names = [SCORED[i] for i in COUNTED]
    print("better on, of 19, days 1-10:", (ratio < 1).sum(1).tolist(), f"= {100 * (ratio < 1).mean():.0f}% of {ratio.size}")
    print("mean difference by day (%):", percent(ratio.mean(1) - 1), "| all days", percent(ratio.mean() - 1))
    for d in (1, 2, 3, 5, 10):  # strongest and weakest variables
        order = np.argsort(ratio[d - 1])
        print(f"day {d}: best", [(names[i], percent(ratio[d - 1, i] - 1)) for i in order[:4]], "worst", [(names[i], percent(ratio[d - 1, i] - 1)) for i in order[-4:]])
    others = {f.name.split("_vs_")[0]: f for folder in (a.ref_dir, a.skill_dir) for f in sorted(folder.glob("*_vs_era5_240x121_2020.nc"))}
    for name, path in {"loocas": ours, **others}.items():  # mean skill over 8 variables, and by day
        y = table(path, metric)
        if np.isfinite(y).any():
            skill = 1 - (y / table(ref, metric))[:, EIGHT]
            print(f"8 variables, skill of {name:28s} mean {100 * np.nanmean(skill):+.1f}% by day {percent(np.nanmean(skill, 1)) if np.isfinite(skill).any(1).all() else ''}")
    for region in ("tropics", "northern-hemisphere", "southern-hemisphere", "europe", "north-america"):
        try:
            r = (table(ours, metric, region) / table(ref, metric, region))[:, COUNTED]
            print(f"{region}: mean difference by day (%)", percent(np.nanmean(r, 1) - 1))
        except KeyError:
            print(region, "is not in the files")
    if before:
        r = (x / table(before, metric))[:, COUNTED]
        print("against the other version (%), by day:", percent(r.mean(1) - 1), "better on", (r < 1).sum(1).tolist())
if a.ens.exists():
    print("\nSpread / error of the 8 variables, days 1-10")
    with xr.open_dataset(a.ens, decode_timedelta=True) as ds:
        name = next(k.split(".")[0] for k in ds if "spread_skill" in k)
    y = table(a.ens, name)
    for i in EIGHT:
        print(f"{SCORED[i]:28s}", y[:, i].round(3).tolist())
    print("19 variables", y[:, COUNTED].mean(1).round(3).tolist(), "from day 3, 8 variables:", y[2:, EIGHT].min().round(3), "to", y[2:, EIGHT].max().round(3))
