"""Reads the prepared ERA5 files: one `YYYY.npy` per year with shape (time, 69, 128, 256), float32, every 6 hours."""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Sequence

import numpy as np

from loocas.config import GRID_LAT, GRID_LON, VARIABLES

FRAME_SHAPE = (len(VARIABLES), GRID_LAT, GRID_LON)
FRAME_BYTES = int(np.prod(FRAME_SHAPE)) * 4


def times_of_year(year: int) -> np.ndarray:
    """All 6-hourly times of one year (UTC), datetime64[h]."""
    return np.arange(np.datetime64(f"{year}-01-01T00", "h"), np.datetime64(f"{year + 1}-01-01T00", "h"), np.timedelta64(6, "h"))


def check_times(needed: Sequence[np.datetime64], available: np.ndarray, place: str) -> None:
    """Raise a ValueError that names the covered period if `available`, the times in `place`, lacks one of the needed times."""
    needed = np.array(needed, dtype="datetime64[h]")
    missing = needed[~np.isin(needed, available.astype("datetime64[h]"))]
    if len(missing):
        period = f"has {np.datetime64(available[0], 'h')} to {np.datetime64(available[-1], 'h')} UTC, every 6 hours" if len(available) else "has no data for this year"
        raise ValueError(f"no ERA5 state for {missing[-1]} UTC: {place} {period}. A forecast needs its start time (00, 06, 12 or 18 UTC) and the 12 hours before it")


class ERA5Store:
    """Several consecutive years as one long series of frames.

    Plain file reads are used instead of a memory map: the pages of a memory map count towards the memory limit of a batch
    job, and 40 years are 530 GB.
    """

    def __init__(self, data_dir: Path | str, years: Sequence[int]) -> None:
        """`years` must be consecutive. Only the file headers are read here."""
        years = [int(y) for y in years]
        assert years == list(range(years[0], years[-1] + 1)), "years must be consecutive"
        self.paths = [Path(data_dir) / f"{y}.npy" for y in years]
        self.times = np.concatenate([times_of_year(y) for y in years])
        self._header, lengths = [], []
        for year, path in zip(years, self.paths):         # check every file and remember where its data starts
            array = np.load(path, mmap_mode="r")
            assert array.dtype == np.dtype("<f4") and array.shape == (len(times_of_year(year)), *FRAME_SHAPE), f"unexpected content in {path}: {array.dtype} {array.shape}"
            self._header.append(int(array.offset))
            lengths.append(len(array))
        self._first = np.concatenate([[0], np.cumsum(lengths)])
        self._pid, self._files = -1, []                  # file handles, opened by each worker process for itself

    def __len__(self) -> int:
        """Number of frames."""
        return len(self.times)

    def __getstate__(self) -> dict:
        """File handles cannot be sent to worker processes."""
        return {**self.__dict__, "_pid": -1, "_files": []}

    def index_of(self, time: np.datetime64) -> int:
        """Position of a time in the series."""
        i = int(np.searchsorted(self.times, np.datetime64(time, "h")))
        assert i < len(self) and self.times[i] == np.datetime64(time, "h"), f"{time} is not in the data"
        return i

    def hours(self, index: int) -> float:
        """Time of a frame in hours since 1970-01-01 00 UTC."""
        return float(self.times[index].astype(np.int64))

    def read(self, indices: Sequence[int]) -> np.ndarray:
        """Frames at `indices`, (len(indices), 69, 128, 256), in physical units."""
        if self._pid != os.getpid():
            self._files, self._pid = [os.open(p, os.O_RDONLY) for p in self.paths], os.getpid()
        out = np.empty((len(indices), *FRAME_SHAPE), dtype=np.float32)
        view = memoryview(out).cast("B")
        for n, index in enumerate(indices):               # one read per frame
            assert 0 <= index < len(self), f"frame {index} is outside the data"
            file = int(np.searchsorted(self._first, index, side="right")) - 1
            offset, done = self._header[file] + (int(index) - int(self._first[file])) * FRAME_BYTES, 0
            while done < FRAME_BYTES:                     # a read may return less than asked for
                got = os.preadv(self._files[file], [view[n * FRAME_BYTES + done:(n + 1) * FRAME_BYTES]], offset + done)
                if got <= 0:
                    raise IOError(f"could not read frame {index} from {self.paths[file]}")
                done += got
            os.posix_fadvise(self._files[file], offset, FRAME_BYTES, os.POSIX_FADV_DONTNEED)    # do not fill the memory with cached pages
        return out


def forecast_starts(store: ERA5Store, year: int, every_hours: int = 12) -> List[int]:
    """Positions of all start times in `year` (00 and 12 UTC by default)."""
    hours = store.times.astype(np.int64)
    inside = (store.times >= np.datetime64(f"{year}-01-01T00", "h")) & (store.times < np.datetime64(f"{year + 1}-01-01T00", "h"))
    return [int(i) for i in np.nonzero(inside & (hours % every_hours == 0))[0]]


class OnlineStore:
    """A few ERA5 states straight from a public archive, with the same methods as `ERA5Store`. For forecasts from a few start times.

    WeatherBench 2 is used if it has all times (1959 to 2021), because the model was trained on it. Otherwise ARCO-ERA5 is used, which
    starts in 1940 and ends about a week ago.
    """

    def __init__(self, times: Sequence[np.datetime64]) -> None:
        """`times`: 6-hourly times in order. A ValueError says so if no archive has them. States are downloaded when `read` is called."""
        from loocas.data.download import ERA5_FINE, open_archive, open_recent, read_recent_states, read_states, recent_times
        self.times = np.array(times, dtype="datetime64[h]")
        self._archive, self._read = open_archive(ERA5_FINE), read_states
        if not np.isin(self.times, self._archive.time.values.astype("datetime64[h]")).all():
            self._archive, self._read = open_recent(), read_recent_states
            available, final = recent_times(self._archive)
            check_times(self.times, available, "the online archive")
            kind = "ERA5" if self.times[-1].astype("datetime64[D]") <= final else "preliminary ERA5, which may still change a little,"
            print(f"starting from {kind} of the ARCO-ERA5 archive", flush=True)

    index_of, hours, __len__ = ERA5Store.index_of, ERA5Store.hours, ERA5Store.__len__

    def read(self, indices: Sequence[int]) -> np.ndarray:
        """Download the states at `indices` and convert them to our grid."""
        return self._read(self._archive, self.times[list(indices)])
