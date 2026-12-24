"""ArchesWeather-Mx4, the deterministic mean of four networks."""
from models import archesweathergen


def load(weights, device, compiled):
    """See timing.py."""
    return archesweathergen.load(weights, device, compiled, generative=False)
