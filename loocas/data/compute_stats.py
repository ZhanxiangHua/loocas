"""Computes the mean and standard deviation of every variable, and of its change over 12 and 24 hours, for 1979-2018.

    python -m loocas.data.compute_stats --data-dir data/era5 --out data/era5/stats.npz

The released checkpoints and data/era5/stats.npz already contain these numbers. You need this only for other data or other years.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from loocas.config import TRAIN_YEARS, VARIABLES
from loocas.data.stats import STEP_LENGTHS
from loocas.data.store import ERA5Store

NAMES = ["state"] + [f"diff{dt}" for dt in STEP_LENGTHS]


class Moments:
    """Running mean and variance per variable in float64 (parallel algorithm of Chan et al. 1983)."""

    def __init__(self) -> None:
        """Start with no data."""
        self.count, self.mean, self.m2 = 0, np.zeros(len(VARIABLES)), np.zeros(len(VARIABLES))

    def add(self, x: np.ndarray) -> None:
        """Add the values of (N, 69, H, W)."""
        n = x.shape[0] * x.shape[2] * x.shape[3]
        if n:
            shift = x.mean(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
            centred = (x - shift[None, :, None, None]).astype(np.float64)
            rest = centred.sum(axis=(0, 2, 3)) / n
            self.merge(n, shift + rest, np.square(centred).sum(axis=(0, 2, 3)) - n * rest ** 2)

    def merge(self, count: int, mean: np.ndarray, m2: np.ndarray) -> None:
        """Combine with the moments of another part of the data."""
        total, delta = self.count + count, mean - self.mean
        self.m2 = self.m2 + m2 + delta ** 2 * (self.count * count / total)
        self.mean, self.count = self.mean + delta * (count / total), total

    def result(self) -> List[np.ndarray]:
        """[mean, standard deviation] in float32."""
        return [self.mean.astype(np.float32), np.sqrt(np.maximum(self.m2 / self.count, 1e-12)).astype(np.float32)]


def moments_of_range(store: ERA5Store, start: int, stop: int, chunk: int = 48) -> Dict[str, Moments]:
    """Moments of the states in [start, stop) and of the changes that end there."""
    out, longest = {name: Moments() for name in NAMES}, max(STEP_LENGTHS) // 6
    for a in range(start, stop, chunk):  # 12 days at a time, plus the day before for the changes
        first = max(0, a - longest)
        block = store.read(range(first, min(a + chunk, stop)))
        out["state"].add(block[a - first:])
        for dt in STEP_LENGTHS:  # changes over 12 and 24 hours, from every 6-hourly time
            lag = dt // 6
            begin = max(a - first, lag)
            out[f"diff{dt}"].add(block[begin:] - block[begin - lag:len(block) - lag])
    return out


def compute_stats(data_dir: Path, years: Sequence[int] = TRAIN_YEARS, workers: int = 8) -> Dict[str, np.ndarray]:
    """All statistics by name, as `Normalizer.from_file` expects them."""
    store = ERA5Store(data_dir, years)
    edges = np.linspace(0, len(store), len(years) + 1).astype(int)
    total = {name: Moments() for name in NAMES}
    with ThreadPoolExecutor(workers) as pool:
        for part in pool.map(lambda ab: moments_of_range(store, *ab), zip(edges[:-1], edges[1:])):  # about one year each
            for name, m in part.items():
                total[name].merge(m.count, m.mean, m.m2)
    return {f"{name}_{kind}": value for name, m in total.items() for kind, value in zip(("mean", "std"), m.result())}


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    np.savez(a.out, **compute_stats(a.data_dir, workers=a.workers))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
