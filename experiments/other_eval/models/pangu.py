"""Pangu-Weather (Bi et al. 2023, https://arxiv.org/abs/2211.02556, https://github.com/198808xc/Pangu-Weather).

Daily output needs only the network with 24-hour steps: 10 calls to day 10. Released as ONNX, float32. States stay on the GPU between
the calls; the released script copies them through the CPU.
"""
from __future__ import annotations

from pathlib import Path


def load(weights: Path, device: str, compiled: bool):
    """See timing.py."""
    import numpy as np
    import onnxruntime as ort
    assert not compiled, "torch.compile is not possible with ONNX"
    ort.preload_dlls()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(weights / "weights/pangu/pangu_weather_24.onnx"), options,
                                   providers=[("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})])
    assert session.get_providers()[0] == "CUDAExecutionProvider", "ONNX Runtime does not see the GPU"
    draw = np.random.default_rng(0)
    # rough values of the atmosphere: Z, Q, T, U, V at 13 levels and MSLP, U10, V10, T2M
    upper = np.array([5e4, 3e-3, 250.0, 5.0, 0.0], "float32")[:, None, None, None] * np.ones((5, 13, 721, 1440), "float32")
    upper = upper * (1 + 0.01 * draw.standard_normal((5, 13, 721, 1440), "float32"))
    surface = np.array([1e5, 0.0, 0.0, 285.0], "float32")[:, None, None] * np.ones((4, 721, 1440), "float32")
    upper, surface = (ort.OrtValue.ortvalue_from_numpy(x, "cuda", 0) for x in (upper, surface))

    def forecast(members: int):
        """One start at a time: the network has a fixed batch size of one."""
        for _ in range(members):
            state = {"input": upper, "input_surface": surface}
            for _ in range(10):  # one call per day
                binding = session.io_binding()
                for name, value in state.items():
                    binding.bind_ortvalue_input(name, value)
                for name in ("output", "output_surface"):
                    binding.bind_output(name, "cuda", 0)
                session.run_with_iobinding(binding)
                state = dict(zip(("input", "input_surface"), binding.get_outputs()))
                yield state
    # a finished call has waited for the GPU already
    return forecast, {"parameters": None, "networks": 1, "calls": 10, "steps": 10, "grid": "721x1440", "precision": "float32", "onnxruntime": ort.__version__,
                      "wait": lambda: None}
