"""Loocas, deterministic model."""
from models import loocas_ensemble


def load(weights, device, compiled):
    """See timing.py."""
    return loocas_ensemble.load(weights, device, compiled, kind="deterministic")
