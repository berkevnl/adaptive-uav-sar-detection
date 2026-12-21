"""Synthetic haze (Koschmieder model). Input/output: BGR uint8."""
import numpy as np


def add_haze(img, rng, t=None, a=None):
    """Koschmieder model: I = J*t + A*(1-t), with constant t and A per tile.
    t and a are drawn from rng unless given."""
    t = float(rng.uniform(0.3, 0.8)) if t is None else t
    a = float(rng.uniform(0.8, 1.0)) if a is None else a
    j = img.astype(np.float32) / 255.0
    out = j * t + a * (1.0 - t)
    return _to_uint8(out), {"t": round(t, 3), "A": round(a, 3)}


def _to_uint8(x):
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
