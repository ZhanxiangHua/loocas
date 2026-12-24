"""The turbo engine must give the same forecasts as the plain model. Needs an NVIDIA GPU: python -m unittest tests.test_turbo"""
import unittest
import unittest.mock

import torch

from loocas.data.stats import KEYS, Normalizer
from loocas.model.network import Loocas
from loocas.rollout import rollout

T0 = torch.tensor([438288.0], dtype=torch.float64)


def random_model(device):
    """A model with random weights everywhere, so that no part of the network is switched off, and random statistics and states."""
    torch.manual_seed(0)
    norm = Normalizer({k: torch.rand(69) + 0.5 if k.endswith("std") else 0.01 * torch.randn(69) for k in KEYS}, device)
    model = Loocas()
    model.static_fields.normal_()
    model.set_normalization(norm.arrays["state_mean"], norm.arrays["state_std"])
    with torch.no_grad():
        for p in model.parameters():  # move every weight away from its special initial value
            p.add_(0.02 * torch.randn_like(p))
    observed = {h: norm.denormalize(torch.randn(1, 69, 128, 256, device=device)) for h in (0, -12, -24)}
    return model.to(device).eval(), norm, observed


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestTurbo(unittest.TestCase):
    """Compares forecasts with the same seed."""

    @classmethod
    def setUpClass(cls):
        """Exact float32 on both sides."""
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        cls.model, cls.norm, cls.observed = random_model("cuda:0")

    def compare(self, members, steps, limit, starts=1, **options):
        """Largest difference in standard deviations between the engine and the plain model in float32."""
        from loocas.inference.turbo.engine import TurboEngine
        seeded = lambda: torch.Generator(self.norm.mean.device).manual_seed(1)
        engine = TurboEngine(self.model, self.norm, **options)
        generator = torch.Generator(self.norm.mean.device).manual_seed(2)
        noise = [torch.randn(starts, 69, 1, 1, device=self.norm.mean.device, generator=generator) for _ in self.observed]
        observed = {h: x + 0.1 * self.norm.std * n for (h, x), n in zip(self.observed.items(), noise)} if starts > 1 else self.observed
        t0 = T0.to(self.norm.mean.device)
        fast = engine.run(observed, t0, steps, members, seeded())
        with torch.no_grad():
            with unittest.mock.patch("torch.amp.autocast", lambda *a, **k: torch.autocast("cuda", enabled=False)):
                plain = [(lead, x) for lead, x, _ in rollout(self.model, self.norm, observed, t0.expand(starts), steps, members, generator=seeded())]
        for (lead, x), (lead2, y) in zip(plain, fast, strict=True):  # every lead time
            error = float(((x - y) / self.norm.std).abs().max())
            print(f"members {members} lead {lead} h {options}: {error:.1e}")
            self.assertEqual(lead, lead2)
            self.assertLess(error, limit)

    def test_exact(self):
        """In float32 with PyTorch's attention, both agree to rounding error, with and without noise."""
        # without noise, then two members
        for members in (0, 2):
            self.compare(members, [(12, 12), (24, 36)], 2e-4, dtype=torch.float32, backend="torch", compiled=False, record=False)

    def test_default(self):
        """The default settings: half precision, special attention kernels, torch.compile and CUDA graphs."""
        # without noise, then an even and an odd number of members
        for members in (0, 2, 5):
            self.compare(members, [(12, 12), (12, 24), (24, 48)], 0.5)

    def test_batch(self):
        """Several perturbed initial states in one deterministic batch."""
        self.compare(0, [(12, 12), (12, 24), (24, 48)], 0.5, starts=3)

    @unittest.skipUnless(torch.cuda.device_count() > 1, "needs two GPUs")
    def test_second_gpu(self):
        """The engine also works on a GPU that is not the current one, as in an evaluation on several GPUs."""
        first = self.model, self.norm, self.observed
        try:
            self.model, self.norm, self.observed = random_model("cuda:1")
            self.compare(2, [(12, 12), (24, 36)], 0.5)
        finally:
            self.model, self.norm, self.observed = first


if __name__ == "__main__":
    unittest.main()
