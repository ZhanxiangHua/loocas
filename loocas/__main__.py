"""One command for everything: `loocas <command> --help`, or `python -m loocas <command> --help`.

    check      what is installed, which GPU, which data and checkpoints are there
    download   ERA5, the evaluation references and the official scores of other models
    stats      normalisation statistics from the training years
    train      all training stages (on several GPUs: torchrun --nproc_per_node=4 -m loocas train ...)
    forecast   one forecast, written as NetCDF
    evaluate   scores for a whole year in the WeatherBench format
    compare    our scores against the official scores of other models
"""
from __future__ import annotations

import argparse
import importlib
import shutil
import sys
from pathlib import Path

MODULES = {"download": "loocas.data.download", "stats": "loocas.data.compute_stats", "train": "loocas.training.train", "forecast": "loocas.inference.forecast",
           "evaluate": "loocas.evaluation.evaluate", "compare": "loocas.evaluation.compare", "check": "loocas.__main__"}


def check() -> None:
    """Print the state of the installation. It changes nothing and needs no GPU."""
    import torch
    import loocas
    p = argparse.ArgumentParser(prog="loocas check", description=check.__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/era5"))
    p.add_argument("--ref-dir", type=Path, default=Path("data/reference"))
    p.add_argument("--checkpoints", type=Path, default=Path(loocas.__file__).parents[1] / "checkpoints")
    a = p.parse_args()
    print(f"loocas {loocas.__version__}, Python {sys.version.split()[0]}, PyTorch {torch.__version__}")
    for i in range(torch.cuda.device_count()):  # every GPU of this machine
        gpu = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {gpu.name}, {gpu.total_memory / 2**30:.0f} GB")
    if not torch.cuda.is_available():
        print("no GPU: deterministic forecasts work on the CPU, but ensembles, evaluation and training need one")
    here = next(folder for folder in (a.data_dir, *a.data_dir.resolve().parents) if folder.exists())
    print(f"free disk space near {a.data_dir}: {shutil.disk_usage(here).free / 1e9:.0f} GB (one year of ERA5: 13 GB, all 43 years: 570 GB)")
    years = sorted(f.stem for f in a.data_dir.glob("[12]*.npy"))
    print(f"ERA5 in {a.data_dir}: {f'{len(years)} years, {years[0]} to {years[-1]}' if years else 'none; loocas download train'}")
    for path, how in ((a.data_dir / "static.npy", "loocas download train"), (a.data_dir / "stats.npz", "loocas stats")):  # needed for training only
        print(f"{path}: {'ok' if path.exists() else f'missing, only needed for training; {how}'}")
    truth = sorted(f.name for f in a.ref_dir.glob("era5_*.zarr"))
    print(f"evaluation references in {a.ref_dir}: {', '.join(truth) or 'none; loocas download reference'}")
    print(f"checkpoints: {', '.join(str(f) for f in sorted(a.checkpoints.glob('*.safetensors'))) or f'none in {a.checkpoints}'}")


def main() -> None:
    """Hand over to the module of the chosen command."""
    if len(sys.argv) < 2 or sys.argv[1] not in MODULES:
        print(__doc__)
        sys.exit(0 if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help") else 2)
    command = sys.argv.pop(1)
    if command == "check":
        check()
    else:
        importlib.import_module(MODULES[command]).main()


if __name__ == "__main__":
    main()
