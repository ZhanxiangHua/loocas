"""FuXi (Chen et al. 2023, https://doi.org/10.1038/s41612-023-00512-1, https://github.com/tpys/ai-models-fuxi).

40 steps of 6 hours to day 10: the first 20 with the network "short", the next 20 with "medium". A third network continues to day 15.
Released as ONNX with float16 weights. States stay on the GPU between the calls; the released script copies them through the CPU.
"""
from __future__ import annotations

from pathlib import Path


def load(weights: Path, device: str, compiled: bool):
    """See timing.py. Both networks are in GPU memory at the same time."""
    import numpy as np
    import onnxruntime as ort
    assert not compiled, "torch.compile is not possible with ONNX"
    ort.preload_dlls()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    provider = [("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})]
    sessions = [ort.InferenceSession(str(weights / f"weights/fuxi/{stage}.onnx"), options, providers=provider) for stage in ("short", "medium")]
    assert all(s.get_providers()[0] == "CUDAExecutionProvider" for s in sessions), "ONNX Runtime does not see the GPU"
    draw = np.random.default_rng(0)
    # rough values of the atmosphere: Z, T, U, V, R at 13 levels and T2M, U10, V10, MSL, TP
    typical = np.array([5e4] * 13 + [250.0] * 13 + [5.0] * 26 + [50.0] * 13 + [285.0, 1.0, 1.0, 1e5, 0.1], "float32")
    start = typical[None, None, :, None, None] * (1 + 0.01 * draw.standard_normal((1, 2, 70, 721, 1440), "float32"))
    times = np.sin(np.linspace(0, 6, 40 * 12, dtype="float32")).reshape(40, 1, 12)
    start, times = ort.OrtValue.ortvalue_from_numpy(start, "cuda", 0), [ort.OrtValue.ortvalue_from_numpy(t, "cuda", 0) for t in times]

    def forecast(members: int):
        """One start at a time: the networks have a fixed batch size of one."""
        for _ in range(members):
            state = start
            for i in range(40):  # one call per 6 hours
                session = sessions[i // 20]
                binding = session.io_binding()
                binding.bind_ortvalue_input("input", state)
                binding.bind_ortvalue_input("temb", times[i])
                binding.bind_output(session.get_outputs()[0].name, "cuda", 0)
                session.run_with_iobinding(binding)
                state = binding.get_outputs()[0]
                yield state
    # a finished call has waited for the GPU already
    return forecast, {"parameters": None, "networks": 2, "calls": 40, "steps": 40, "grid": "721x1440", "precision": "float16", "onnxruntime": ort.__version__,
                      "wait": lambda: None}
