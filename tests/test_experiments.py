"""Quick tests of the scripts in experiments/, without a GPU or data: python -m unittest tests.test_experiments"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from loocas.config import ATTENTION_ONLY, ModelConfig
from loocas.data.stats import KEYS, Normalizer
from loocas.model.checkpoint import save_model
from loocas.model.network import Loocas
from loocas.rollout import rollout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/noise_ablation"))
import variants  # noqa: E402

T0 = torch.tensor([438288.0], dtype=torch.float64)
COMMANDS = ["loop_ablation/train.py", "loop_ablation/evaluate.py", "convnext_loop/train.py", "convnext_loop/evaluate.py", "convnext_loop/cost.py",
            "convnext_loop/precision_check.py", "convnext_loop/compare_days.py", "noise_ablation/train.py", "noise_ablation/evaluate.py",
            "heatwave/run.py", "cyclones/run.py", "other_eval/timing.py", "other_eval/skill.py", "other_eval/skill_inputs.py",
            "paper_figures/make_figures.py", "paper_figures/make_design.py", "paper_figures/design_data.py", "paper_figures/appendix.py",
            "paper_figures/appendix_data.py", "paper_figures/maps_data.py", "paper_figures/model_numbers.py", "paper_figures/text_numbers.py",
            "engine_speed/run.py"]    # engine_speed/kernels.py needs Triton, which only the GPU version of PyTorch has


class TestCommands(unittest.TestCase):
    """Every script starts and explains itself, which finds missing files and wrong imports."""

    def test_help(self):
        """All at the same time, because importing PyTorch takes a while."""
        env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
        runs = {c: subprocess.Popen([sys.executable, str(ROOT / "experiments" / c), "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd="/")
                for c in COMMANDS}
        for command, run in runs.items():  # each script is one test
            with self.subTest(command):
                text = run.communicate(timeout=300)[0]
                self.assertEqual(run.returncode, 0, text)
                self.assertIn("usage", text)


class TestCycloneTracker(unittest.TestCase):
    """The tracker of experiments/cyclones on an artificial storm."""

    def test_moving_storm(self):
        """A moving low is followed across the edge of the grid, next to a deeper one that does not move; without a low there is no track."""
        sys.path.insert(0, str(ROOT / "experiments/cyclones"))
        import run
        sys.path.pop(0)
        lat, lon = np.meshgrid(run.LAT, run.LON)
        low = lambda y, x, depth: -depth * np.exp(-(run.distance(lat, lon, y, x) / 2.5) ** 2)
        path = [(20 + h * 0.08, (356 + h * 0.1) % 360) for h in run.LEADS]
        fields = np.stack([101200 + low(y, x, 1500) + low(5.0, 340.0, 3000) for y, x in path])
        got = run.track(fields, 20.0, 356.0)
        self.assertLess(run.distance(got[:, 0], got[:, 1], *np.array(path).T).max(), 0.5)
        self.assertTrue(np.isnan(run.track(np.full_like(fields, 101200.0), 20.0, 356.0)).all())


class TestConvolutionLoop(unittest.TestCase):
    """The networks of experiments/convnext_loop."""

    def test_variants(self):
        """Size, first prediction, a gradient for every weight, and the same gradient when the full-resolution work is recomputed."""
        sys.path.insert(0, str(ROOT / "experiments/convnext_loop"))
        import network
        sys.path.pop(0)
        x = torch.randn(1, 69, 128, 256)
        inputs = x, 0.1 * x, torch.tensor([24.0]), T0
        for variant, size in (("loocas", 9_928_019), ("B", 9_295_945), ("AC", 9_919_507), ("ABC", 9_835_273)):
            with self.subTest(variant):
                self.assertEqual(sum(p.numel() for p in network.build(variant).parameters()), size)
                torch.manual_seed(0)
                model = network.build(variant, width=64, heads=2, ffn_width=64, loops=2, grid_channels=16, decoder_channels=16).train()
                with torch.no_grad():
                    self.assertEqual(float(model(*inputs).abs().max()), 0.0)
                    for p in model.parameters():  # weights behind a layer that starts at zero would have no gradient
                        p.add_(0.01 * torch.randn_like(p))
                parameters, gradients = [p for n, p in model.named_parameters() if "noise" not in n], []
                for model.recompute_grid in (False, True):
                    gradients.append(torch.autograd.grad(model(*inputs).square().mean(), parameters))
                for a, b in zip(*gradients, strict=True):  # every weight
                    self.assertGreater(float(a.abs().max()), 0.0)
                    self.assertTrue(torch.allclose(a, b, rtol=1e-4, atol=1e-7))


class TestNoiseVariants(unittest.TestCase):
    """The variants of the noise ablation are what their names say."""

    def make(self, variant: str) -> Loocas:
        """A small untrained network of the kind used in this study (attention blocks only), with its noise layers switched on."""
        torch.manual_seed(0)
        size = {**ATTENTION_ONLY, "width": 64, "heads": 2, "ffn_width": 128, "loops": 2, "grid_channels": 16, "decoder_channels": 16}
        model = variants.apply(Loocas(ModelConfig(**size)), variant)
        with torch.no_grad():
            model.loop_noise.depth_gain.fill_(1.0)
            model.grid_noise.gain.fill_(1.0)
            model.coarse_head.linear.weight.normal_(std=0.02)
        return model

    def fields(self, model: Loocas) -> torch.Tensor:
        """Noise of the loop for four members: (field, member, row, column, channel)."""
        x, _ = model.loop_noise.draw(4, 1, True, torch.Generator().manual_seed(1), torch.float32)
        return x.unflatten(2, (model.rows, model.columns))

    def test_scales(self):
        """Neighbouring cells are alike in smooth fields, less so at small scales, and unrelated in per-cell noise. The variance is 1."""
        near = {}
        for variant in ("released", "three_scales", "per_cell", "three_scales+memory+per_cell"):  # correlation with the next column near the equator
            x = self.fields(self.make(variant))[:, :, 28:36]
            near[variant] = (x[:, :, :, 1:] * x[:, :, :, :-1]).mean((1, 2, 3, 4)) / x.square().mean((1, 2, 3, 4))
            self.assertLess(float((x.square().mean() - 1).abs()), 0.1)
            self.assertLess(float((x[:, 0] + x[:, 1]).abs().max()), 1e-5)  # pairs cancel
        self.assertLess(float(near["per_cell"].abs().max()), 0.05)
        self.assertLess(float(near["three_scales+memory+per_cell"].abs().max()), 0.05)
        self.assertLess(float(near["released"].max() - near["released"].min()), 0.05)
        self.assertTrue(bool(near["three_scales"][0] > near["three_scales"][1] > near["three_scales"][2]))

    def test_memory(self):
        """With memory, noise is related to that of the step before by 0.6, and asking again for a step gives the same noise."""
        model = self.make("memory")

        def at(hour: float, seed: int):
            """Noise at a time."""
            model.memory.now = hour
            return model.loop_noise.draw(2, 1, True, torch.Generator().manual_seed(seed), torch.float32)
        (a, style_a), (b, style_b), (again, _) = at(0, 1), at(12, 2), at(12, 2)
        self.assertAlmostEqual(float((a * b).mean() / a.square().mean()), 0.6, delta=0.03)
        self.assertTrue(torch.equal(b, again) and torch.equal(style_a, style_b))
        model.memory.clear()
        self.assertLess(abs(float((a * at(24, 3)[0]).mean())), 0.05)

    def test_forecast_and_gradient(self):
        """Every variant makes a forecast of two steps that can be trained, also when steps are recomputed."""
        norm = Normalizer({k: torch.ones(69) if k.endswith("std") else torch.zeros(69) for k in KEYS})
        observed = {h: torch.randn(1, 69, 128, 256).abs() for h in (0, -12, -24)}
        for variant in ("three_scales+memory", "no_gate"):
            with self.subTest(variant):
                model = self.make(variant)
                variants.freeze(model, variant, True)
                grads = []
                for keep in (2, 0):  # keep all activations, then recompute all steps
                    if model.memory is not None:
                        model.memory.clear()
                    model.zero_grad(set_to_none=True)
                    torch.manual_seed(5)
                    states = [x for _, _, x in rollout(model.train(), norm, observed, T0, [(12, 12), (12, 24)], 2, paired=True, keep_last=keep)]
                    states[-1].square().mean().backward()
                    grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
                self.assertEqual("loop_noise.rho" in grads[0], "memory" in variant)
                self.assertEqual("loop_noise.gate_up.weight" in grads[0], variant != "no_gate")
                for name, g in grads[0].items():
                    self.assertLess(float((g - grads[1][name]).norm()), 1e-3 * float(g.norm()) + 1e-9, name)

    def test_file(self):
        """A released file loads as a variant, and a trained variant loads again."""
        norm = Normalizer({k: torch.ones(69) if k.endswith("std") else torch.zeros(69) for k in KEYS})
        with tempfile.TemporaryDirectory() as folder:
            save_model(Path(folder) / "a.safetensors", self.make("released"), norm)
            model, _ = variants.load(Path(folder) / "a.safetensors", "cpu", "memory")
            with torch.no_grad():
                model.loop_noise.rho.fill_(1.0)
            save_model(Path(folder) / "b.safetensors", model, norm)
            again, _ = variants.load(Path(folder) / "b.safetensors", "cpu", "memory")
            self.assertEqual(float(again.loop_noise.rho.detach().min()), 1.0)
            with self.assertRaises(AssertionError):
                variants.load(Path(folder) / "b.safetensors", "cpu", "released")


if __name__ == "__main__":
    unittest.main()
