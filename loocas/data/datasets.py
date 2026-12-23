"""Training data: windows of ERA5 states around a start time, and samplers that can continue in the middle of an epoch."""
from __future__ import annotations

from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from loocas.data.store import ERA5Store


class OneStepPairs(Dataset):
    """Samples for one-step training: the states at t0 - dt, t0 and t0 + dt. Addressed by (position of t0, dt in hours)."""

    def __init__(self, store: ERA5Store) -> None:
        """`store`: the training years."""
        self.store = store
        hours = store.times.astype(np.int64)
        self.starts = np.array([i for i in range(4, len(store) - 4) if hours[i] % 12 == 0], dtype=np.int64)  # 00 and 12 UTC

    def __len__(self) -> int:
        """Number of start times."""
        return len(self.starts)

    def __getitem__(self, key: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """(three states, start time in hours since 1970, dt)."""
        i, dt = key
        frames = self.store.read([i - dt // 6, i, i + dt // 6])
        return torch.from_numpy(frames), torch.tensor(self.store.hours(i), dtype=torch.float64), dt


class RolloutWindows(Dataset):
    """Samples for rollouts: a state every 12 hours from t0 - 24 h to t0 + lead. Entry j is at lead time 12 j - 24."""

    def __init__(self, store: ERA5Store, lead_hours: int, starts: Optional[Sequence[int]] = None) -> None:
        """`starts`: positions in the store; default is every 00 and 12 UTC time that has a complete window."""
        self.store, self.frames = store, (24 + lead_hours) // 12 + 1
        hours, last = store.times.astype(np.int64), len(store) - lead_hours // 6
        self.starts = [i for i in range(4, last) if hours[i] % 12 == 0] if starts is None else [int(i) for i in starts]

    def __len__(self) -> int:
        """Number of start times."""
        return len(self.starts)

    def __getitem__(self, k: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """(states, start time in hours since 1970, position of the start)."""
        i = self.starts[int(k)]
        frames = self.store.read(range(i - 4, i - 4 + 2 * self.frames, 2))
        return torch.from_numpy(frames), torch.tensor(self.store.hours(i), dtype=torch.float64), i


def spread_starts(store: ERA5Store, year: int, n: int, lead_hours: int) -> List[int]:
    """`n` start times (00 or 12 UTC) spread evenly over `year` whose forecasts end within the year."""
    first, last = np.datetime64(f"{year}-01-01T00", "h"), np.datetime64(f"{year}-12-31T18", "h") - np.timedelta64(lead_hours, "h")
    ok = np.nonzero((store.times >= first) & (store.times <= last) & (store.times.astype(np.int64) % 12 == 0))[0]
    return [int(ok[j]) for j in np.linspace(0, len(ok) - 1, min(n, len(ok))).round().astype(int)]


class StepLengthBatches(Sampler):
    """Batches for `OneStepPairs`. All samples of a batch, on all GPUs, have the same step length."""

    def __init__(self, data: OneStepPairs, batch: int, rank: int, world: int, probabilities: Sequence[float], seed: int) -> None:
        """`probabilities`: share of batches with 12 h and with 24 h steps. `batch`: samples per GPU."""
        self.starts, self.batch, self.rank, self.world = data.starts, batch, rank, world
        self.probabilities, self.seed, self.epoch, self.skip = np.asarray(probabilities, dtype=np.float64), seed, 0, 0
        self.per_epoch = len(self.starts) // (batch * world)

    def go_to(self, step: int) -> None:
        """Continue as if `step` batches had been used already."""
        self.epoch, self.skip = divmod(step, self.per_epoch)

    def __len__(self) -> int:
        """Batches left in this epoch."""
        return self.per_epoch - self.skip

    def __iter__(self) -> Iterator[List[Tuple[int, int]]]:
        """Shuffle with a seed that depends on the epoch only, so every GPU sees the same order and takes its own part."""
        rng = np.random.Generator(np.random.PCG64([self.seed, self.epoch]))
        order = self.starts[rng.permutation(len(self.starts))][:self.per_epoch * self.batch * self.world].reshape(self.per_epoch, -1)
        dt = rng.choice([12, 24], size=self.per_epoch, p=self.probabilities / self.probabilities.sum())
        for b in range(self.skip, self.per_epoch):  # one list of (start, step length) per batch
            yield [(int(i), int(dt[b])) for i in order[b, self.rank * self.batch:(self.rank + 1) * self.batch]]


class ShuffledStarts(Sampler):
    """Batches for `RolloutWindows`: a new order in every epoch, a separate part for every GPU."""

    def __init__(self, data: RolloutWindows, batch: int, rank: int, world: int, seed: int) -> None:
        """`batch`: samples per GPU."""
        self.n, self.batch, self.rank, self.world, self.seed, self.epoch, self.skip = len(data), batch, rank, world, seed, 0, 0
        self.per_epoch = self.n // world // batch

    def go_to(self, step: int) -> None:
        """Continue as if `step` batches had been used already."""
        self.epoch, self.skip = divmod(step, self.per_epoch)

    def __len__(self) -> int:
        """Batches left in this epoch."""
        return self.per_epoch - self.skip

    def __iter__(self) -> Iterator[List[int]]:
        """Lists of sample numbers."""
        order = torch.randperm(self.n, generator=torch.Generator().manual_seed(self.seed + 10007 * self.epoch)).tolist()
        mine = order[self.rank:self.n // self.world * self.world:self.world]
        for b in range(self.skip, self.per_epoch):  # one list of start numbers per batch
            yield mine[b * self.batch:(b + 1) * self.batch]
