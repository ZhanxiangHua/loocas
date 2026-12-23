"""The turbo engine must give the same forecasts as the plain model. Needs an NVIDIA GPU: python -m unittest tests.test_turbo"""
import unittest
import unittest.mock

import torch

from loocas.data.stats import KEYS, Normalizer
from loocas.model.network import Loocas
from loocas.rollout import rollout

T0 = torch.tensor([438288.0], dtype=torch.float64)


def random_model():
    """A model with random weights everywhere, so that no part of the network is switched off, and random statistics and states."""
    torch.manual_seed(0)
    norm = Normalizer({k: torch.rand(69) + 0.5 if k.endswith("std") else 0.01 * torch.randn(69) for k in KEYS}, "cuda")
    model = Loocas()
    model.static_fields.normal_()
    model.set_normalization(norm.arrays["state_mean"], norm.arrays["state_std"])
    with torch.no_grad():
        for p in model.parameters():  # move every weight away from its special initial value
            p.add_(0.02 * torch.randn_like(p))
    observed = {h: norm.denormalize(torch.randn(1, 69, 128, 256, device="cuda")) for h in (0, -12, -24)}
    return model.cuda().eval(), norm, observed


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestTurbo(unittest.TestCase):
    """Compares forecasts with the same seed."""

    @classmethod
    def setUpClass(cls):
        """Exact float32 on both sides."""
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        cls.model, cls.norm, cls.observed = random_model()

    def compare(self, members, steps, limit, **options):
        """Largest difference in standard deviations between the engine and the plain model in float32."""
        from loocas.inference.turbo.engine import TurboEngine
        seeded = lambda: torch.Generator("cuda").manual_seed(1)
        engine = TurboEngine(self.model, self.norm, **options)
        fast = engine.run(self.observed, T0.cuda(), steps, members, seeded())
        with torch.no_grad():
            with unittest.mock.patch("torch.amp.autocast", lambda *a, **k: torch.autocast("cuda", enabled=False)):
                plain = [(lead, x) for lead, x, _ in rollout(self.model, self.norm, self.observed, T0.cuda(), steps, members, generator=seeded())]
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


if __name__ == "__main__":
    unittest.main()
