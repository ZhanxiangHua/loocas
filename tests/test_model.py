"""Quick tests that need neither a GPU nor data: python -m unittest tests.test_model"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from loocas.evaluation.evaluate import every_nth
from loocas.config import ATTENTION_ONLY, STEPS, TRAINING_STEPS, ModelConfig, saved_config, steps_to
from loocas.data.download import coarsen_2x, quarter_degree_weights, recent_times
from loocas.data.stats import KEYS, Normalizer
from loocas.data.store import ERA5Store, check_times, forecast_starts, times_of_year
from loocas.evaluation.metrics import fair_crps
from loocas.inference.forecast import open_start
from loocas.model.checkpoint import load_model, save_model
from loocas.model.network import Loocas, count_parameters
from loocas.model.noise import SphereNoise
from loocas.model.sphere import sphere_pad, upsample_2x
from loocas.rollout import past_hours, rollout
from loocas.training.optim import learning_rate

T0 = torch.tensor([438288.0], dtype=torch.float64)


class TestModel(unittest.TestCase):
    """The network and its rollout."""

    @classmethod
    def setUpClass(cls):
        """One small untrained model for all tests."""
        torch.manual_seed(0)
        cls.norm = Normalizer({k: torch.ones(69) if k.endswith("std") else torch.zeros(69) for k in KEYS})
        cls.model = Loocas(ModelConfig(width=64, heads=2, ffn_width=128, loops=2, grid_channels=16, decoder_channels=16, grid_state_channels=24)).eval()
        cls.observed = {h: torch.randn(1, 69, 128, 256).abs() for h in (0, -12, -24)}

    def test_size(self):
        """The released model has 9.9 million parameters."""
        self.assertEqual(count_parameters(Loocas()), 9_919_507)
        self.assertEqual(count_parameters(Loocas(ModelConfig(**ATTENTION_ONLY))), 9_928_019)  # the first version

    def test_untrained_model_predicts_no_change(self):
        """The first forecast of an untrained model is the starting state."""
        with torch.no_grad():
            (_, state, _), = rollout(self.model, self.norm, self.observed, T0, [(12, 12)])
        self.assertLess(float((state - self.observed[0]).abs().max()), 1e-5)

    def test_same_seed_same_ensemble(self):
        """Members differ, and the same seed gives the same forecast."""
        with torch.no_grad():
            self.model.loop_noise.depth_gain.fill_(1.0)
            self.model.coarse_head.linear.weight.normal_(std=0.02)
            run = lambda seed: [x for _, x, _ in rollout(self.model, self.norm, self.observed, T0, [(12, 12)], 2, generator=torch.Generator().manual_seed(seed))][0]
            a, b, c = run(1), run(1), run(2)
            self.model.loop_noise.depth_gain.zero_()
            self.model.coarse_head.linear.weight.zero_()
        self.assertTrue(torch.equal(a, b))
        self.assertGreater(float((a[0] - a[1]).abs().max()), 1e-3)
        self.assertGreater(float((a - c).abs().max()), 1e-3)

    def test_checkpoint_file(self):
        """Saving and loading keeps every weight and the normalisation."""
        with tempfile.TemporaryDirectory() as folder:
            save_model(Path(folder) / "m.safetensors", self.model, self.norm)
            model, norm = load_model(Path(folder) / "m.safetensors", "cpu")
        for (name, x), y in zip(self.model.state_dict().items(), model.state_dict().values(), strict=True):  # every tensor
            self.assertTrue(torch.equal(x, y), name)
        self.assertTrue(torch.equal(norm.std, self.norm.std))

    def test_recomputed_blocks_give_the_same_gradients(self):
        """`checkpoint_blocks` and `recompute_grid` save memory and change no gradient."""
        model = Loocas(ModelConfig(width=64, heads=2, ffn_width=64, loops=2, grid_channels=16, decoder_channels=16, grid_state_channels=24)).train()
        with torch.no_grad():
            for p in model.parameters():  # weights behind a layer that starts at zero would have no gradient
                p.add_(0.01 * torch.randn_like(p))
        parameters, gradients = [p for n, p in model.named_parameters() if "noise" not in n], []
        for model.checkpoint_blocks, model.recompute_grid in ((False, False), (True, True)):
            prediction = model(self.observed[0], self.observed[0] - self.observed[-12], torch.tensor([12.0]), T0)
            gradients.append(torch.autograd.grad(prediction.square().mean(), parameters))
        for a, b in zip(*gradients, strict=True):  # every weight
            self.assertGreater(float(a.abs().max()), 0.0)
            self.assertTrue(torch.allclose(a, b, rtol=1e-4, atol=1e-7))


    def test_files_of_the_first_version(self):
        """Their size does not mention the full-resolution state, and they still load as they were."""
        old = {k: v for k, v in vars(ModelConfig(core_lora_rank=28)).items() if not k.startswith(("grid_state", "embedder"))}
        self.assertEqual(saved_config(old), ModelConfig(**ATTENTION_ONLY))


class TestSphere(unittest.TestCase):
    """Operations on the globe."""

    def test_padding_crosses_the_pole(self):
        """The row beyond a pole is the nearest row on the opposite side."""
        x = torch.arange(32.0).view(1, 1, 4, 8)
        y = sphere_pad(x)[0, 0]
        self.assertTrue(torch.equal(y[0, 1:-1], x[0, 0, 0].roll(4)))
        self.assertTrue(torch.equal(y[1:-1, 0], x[0, 0, :, -1]))

    def test_upsampling_keeps_constants(self):
        """A constant field stays constant."""
        self.assertTrue(torch.allclose(upsample_2x(torch.full((1, 1, 4, 8), 3.0)), torch.tensor(3.0)))

    def test_noise(self):
        """Variance 1 at the equator and near the poles; paired members are exactly opposite."""
        x = SphereNoise(32, 64, 18.0, 2.0)(4, 1, 400, True, torch.Generator().manual_seed(0))
        self.assertTrue(torch.allclose(x[0], -x[1], atol=1e-5))
        for rows in (slice(0, 3), slice(14, 18)):  # near the south pole, at the equator
            self.assertAlmostEqual(float(x[:, :, :, rows].var()), 1.0, delta=0.1)


class TestNumbers(unittest.TestCase):
    """Scores, schedules and data files."""

    def test_fair_crps(self):
        """The fast formula equals the definition."""
        e = torch.randn(5, 100, dtype=torch.float64)
        spread = (e[:, None] - e[None]).abs().sum((0, 1)) / (2 * 5 * 4)
        self.assertTrue(torch.allclose(fair_crps(e), e.abs().mean(0) - spread))

    def test_steps(self):
        """12-hour steps to day 4, then 24-hour steps to day 14; the models were trained with a change at day 3."""
        self.assertEqual((len(STEPS), STEPS[7], STEPS[8], STEPS[-1]), (18, (12, 96), (24, 120), (24, 336)))
        self.assertEqual((len(TRAINING_STEPS), TRAINING_STEPS[5], TRAINING_STEPS[6]), (17, (12, 72), (24, 96)))
        self.assertEqual(past_hours(STEPS), [-12, 0])
        self.assertEqual(steps_to(24), [(12, 12), (12, 24)])

    def test_learning_rate(self):
        """Warm-up, constant part and decay."""
        rate = lambda step: learning_rate(step, 1000, 1.0, 0.1, 100, 0.5)
        self.assertLess(rate(0), 0.05)
        self.assertEqual(rate(300), 1.0)
        self.assertLess(rate(999), 0.2)

    def test_store(self):
        """Reads the right frame across the turn of the year."""
        with tempfile.TemporaryDirectory() as folder:
            for year in (2001, 2002):  # sparse files: only the first and the last frame are written
                x = np.lib.format.open_memmap(Path(folder) / f"{year}.npy", mode="w+", dtype=np.float32, shape=(len(times_of_year(year)), 69, 128, 256))
                x[0], x[-1] = year, year + 0.5
                del x
            store = ERA5Store(folder, [2001, 2002])
            first = store.index_of(np.datetime64("2002-01-01T00"))
            got = store.read([first - 1, first])
            self.assertEqual((got[0, 0, 0, 0], got[1, 68, 127, 255]), (2001.5, 2002.0))
            self.assertEqual(len(forecast_starts(store, 2002)), 730)

    def test_missing_dates(self):
        """A date without data gives an error that names the covered period."""
        times = times_of_year(2021)
        check_times(times[-3:], times, "the archive")
        # after the end, not a 6-hourly time, and before the beginning
        for time in ("2026-12-20T00", "2021-05-01T03", "2020-12-31T18"):
            with self.assertRaisesRegex(ValueError, f"{time}.*2021-01-01T00 to 2021-12-31T18"):
                check_times([np.datetime64(time)], times, "the archive")
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "no data for this year"):
            open_start(np.datetime64("2020-01-01T00"), Path(folder))

    def test_recent_era5(self):
        """The conversion from 0.25 degrees keeps constant fields and positions, and the archive ends where its attributes say."""
        lat, lon = quarter_degree_weights()
        self.assertEqual((lat.shape, lon.shape), ((256, 721), (512, 1440)))
        self.assertTrue(np.allclose(lat.sum(1), 1) and np.allclose(lon.sum(1), 1) and np.allclose(lon.sum(0), 512 / 1440))
        rows, columns = np.deg2rad(-90 + 0.25 * np.arange(721)), np.deg2rad(0.25 * np.arange(1440))
        x = coarsen_2x(lat @ (np.sin(rows)[:, None] + np.cos(rows)[:, None] * np.sin(columns)) @ lon.T)
        rows, columns = np.deg2rad(-90 + (np.arange(128) + 0.5) * 180 / 128), np.deg2rad(np.arange(256) * 360 / 256)
        self.assertLess(np.abs(x - np.sin(rows)[:, None] - np.cos(rows)[:, None] * np.sin(columns))[2:-2].max(), 1e-3)  # at the poles, the mean of a cell is not its centre
        archive = SimpleNamespace(attrs={"valid_time_start": "2026-09-01", "valid_time_stop": "2026-09-30", "valid_time_stop_era5t": "2026-12-19"})
        times, final = recent_times(archive)
        self.assertEqual((times[-1], final), (np.datetime64("2026-12-19T18"), np.datetime64("2026-09-30")))

    def test_every_nth(self):
        """A part of the year has as many 00 UTC as 12 UTC starts."""
        self.assertEqual(every_nth(range(732), 1), list(range(732)))
        picked = every_nth(range(732), 4)
        self.assertEqual((len(picked), sum(i % 2 for i in picked)), (183, 91))


if __name__ == "__main__":
    unittest.main()
