"""Loocas, deterministic model, with the turbo engine."""
from models import loocas_ensemble


def load(weights, device, compiled):
    """See timing.py. The engine compiles by itself."""
    return loocas_ensemble.load(weights, device, False, kind="deterministic", turbo=True)
