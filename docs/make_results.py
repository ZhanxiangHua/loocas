"""Writes the numbers of the project page (docs/results.js) and of the README from score files.

    python docs/make_results.py --ref-dir data/reference --skill-dir experiments/other_eval/results/skill

It needs scores/, the official scores (`loocas download reference --scores-only`) and, for the README, our scores of U-Cast, Sonny and
Stormer from experiments/other_eval/skill.py. The README compares with the models of Figure 1 of the paper.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import xarray as xr

from loocas.evaluation.compare import COUNTED, scores
from loocas.evaluation.grid import SCORED

ROOT = Path(__file__).resolve().parents[1]
DAYS = list(range(1, 15))
MAIN_DAYS, README_DAYS = (1, 3, 5, 7, 10, 14), (1, 3, 5, 7, 10)
# name on the page: official file. The first one is the baseline.
ENSEMBLES = {"IFS-ENS": "ens", "GenCast": "gencast", "NeuralGCM-ENS": "neuralgcm_ens", "Sonny-ENS": "sonny_ens"}
DETERMINISTIC = {"IFS-HRES": "hres", "IFS-ENS mean": "ens_mean", "GraphCast": "graphcast", "Pangu-Weather": "pangu", "Stormer": "stormer_ens_mean"}
# the README: the reference and the models of Figure 1, by size; "own:" marks scores from our runs of the released weights
README_ENSEMBLES = {"IFS-ENS": "ens", "GenCast": "gencast", "ArchesWeatherGen": "arches_weather_gen", "U-Cast": "own:u_cast"}
README_DETERMINISTIC = {"IFS-HRES": "hres", "Sonny": "own:sonny", "GraphCast": "graphcast", "Pangu-Weather": "pangu", "ArchesWeather-Mx4": "arches_weather_mx4",
                        "Stormer": "own:stormer", "FuXi": "fuxi"}


def read(path: Path, metric: str) -> np.ndarray:
    """(14 days, 19 variables without wind speeds), nan where a score is missing."""
    with xr.open_dataset(path, decode_timedelta=True) as ds:
        rows = [scores(ds, metric, day) for day in DAYS]
    return np.stack([np.full(len(SCORED), np.nan) if r is None else r for r in rows])[:, COUNTED]


def as_json(x: np.ndarray) -> list:
    """Nested lists with seven significant digits, so that narrow wins do not become ties; nan becomes null."""
    if x.ndim > 1:
        return [as_json(row) for row in x]
    return [None if not np.isfinite(v) else float(f"{v:.7g}") for v in x]


def section(ours: Path, others: Dict[str, str], metric: str, ref_dir: Path, skill_dir: Path | None = None) -> dict:
    """All scores of one kind of model."""
    models = {"Loocas": read(ours, metric)}
    for name, file in others.items():  # models without a file are left out
        folder = skill_dir if file.startswith("own:") else ref_dir / "scores"
        path = folder / f"{file.removeprefix('own:')}_vs_era5_240x121_2020.nc"
        if path.exists():
            models[name] = read(path, metric)
    return models


def table(models: Dict[str, np.ndarray], title: str) -> List[str]:
    """Markdown table: on how many variables Loocas is better, and the mean ratio of the errors."""
    lines = [f"| {title} | " + " | ".join(f"Day {d}" for d in README_DAYS) + " |", "|:--|" + "--:|" * len(README_DAYS)]
    ours = models["Loocas"]
    for name, x in list(models.items())[1:]:  # one row per other model
        cells = []
        for d in README_DAYS:  # one cell per lead time
            a, b = ours[d - 1], x[d - 1]
            both = np.isfinite(a) & np.isfinite(b)
            cells.append(f"{(a < b)[both].sum()} of {both.sum()} ({100 * (np.mean(a[both] / b[both]) - 1):+.1f}%)" if both.any() else "–")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    """Write docs/results.js and the block between the RESULTS markers in README.md."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref-dir", type=Path, required=True)
    p.add_argument("--skill-dir", type=Path, required=True, help="output of experiments/other_eval/skill.py")
    a = p.parse_args()
    ensemble_file, deterministic_file = (ROOT / "scores" / f"loocas_{kind}_vs_era5_240x121_2020.nc" for kind in ("ens", "det"))
    ensemble = section(ensemble_file, ENSEMBLES, "crps", a.ref_dir)
    deterministic = section(deterministic_file, DETERMINISTIC, "rmse", a.ref_dir)
    spread = {"Loocas": read(ensemble_file, "unbiased_spread_skill"), "IFS-ENS": 1 / read(a.ref_dir / "scores/ens_vs_era5_240x121_2020.nc", "unbiased_spread_skill")}  # the official files store error / spread
    data = {"variables": [SCORED[i] for i in COUNTED], "days": DAYS, **{k: {name: as_json(x) for name, x in part.items()} for k, part in (("crps", ensemble), ("rmse", deterministic), ("spread", spread))}}
    (ROOT / "docs/results.js").write_text("// written by docs/make_results.py\nconst RESULTS = " + json.dumps(data, separators=(",", ":")) + ";\n")

    ensemble = section(ensemble_file, README_ENSEMBLES, "crps", a.ref_dir, a.skill_dir)
    deterministic = section(deterministic_file, README_DETERMINISTIC, "rmse", a.ref_dir, a.skill_dir)
    missing = (set(README_ENSEMBLES) | set(README_DETERMINISTIC)) - set(ensemble) - set(deterministic)
    assert not missing, f"no score file for {missing}"  # the README must not lose a model silently
    text = ["Ensemble, 50 members, CRPS:", "", *table(ensemble, "Loocas is better than"), "", "Deterministic forecast, RMSE:", "", *table(deterministic, "Loocas is better than")]
    readme = (ROOT / "README.md").read_text()
    start, end = "<!-- RESULTS -->", "<!-- /RESULTS -->"
    before, rest = readme.split(start)
    (ROOT / "README.md").write_text(before + start + "\n" + "\n".join(text) + "\n" + end + rest.split(end)[1])
    print("\n".join(text))
    print("mean spread-skill ratio on days", MAIN_DAYS, {k: [round(float(np.nanmean(x[d - 1])), 3) for d in MAIN_DAYS] for k, x in spread.items()})


if __name__ == "__main__":
    main()
