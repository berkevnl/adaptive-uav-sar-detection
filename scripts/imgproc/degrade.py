"""Synthetic haze (Koschmieder model). Input/output: BGR uint8."""
import cv2
import numpy as np


def add_haze(img, rng, t=None, a=None):
    """Koschmieder model: I = J*t + A*(1-t), with constant t and A per tile.
    t and a are drawn from rng unless given."""
    t = float(rng.uniform(0.3, 0.8)) if t is None else t
    a = float(rng.uniform(0.8, 1.0)) if a is None else a
    j = img.astype(np.float32) / 255.0
    out = j * t + a * (1.0 - t)
    return _to_uint8(out), {"t": round(t, 3), "A": round(a, 3)}


def add_varied_haze(img, rng, t_mean):
    """Haze deliberately unlike add_haze, for testing on fog the model was not trained on.

    Differences: transmission varies over the frame (linear ramp + smooth patches), air light is darker
    (0.60-0.80, training used 0.80-1.00) and slightly tinted, distant detail is blurred, sensor noise is added.
    t_mean is the transmission at average fog thickness."""
    h, w = img.shape[:2]
    angle = float(rng.uniform(0, 2 * np.pi))
    y, x = np.mgrid[-1:1:h * 1j, -1:1:w * 1j].astype(np.float32)
    ramp = (x * np.cos(angle) + y * np.sin(angle)) / (abs(np.cos(angle)) + abs(np.sin(angle)))
    patches = cv2.resize(rng.uniform(-1, 1, (4, 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    thickness = np.clip(1 + 0.35 * ramp + 0.35 * patches, 0.2, None)
    t = np.exp(np.log(t_mean) * thickness)[..., None].astype(np.float32)

    a = float(rng.uniform(0.60, 0.80))
    tint = float(rng.uniform(0.0, 0.04))                       # bluish: B up, R down
    air = np.array([a + tint, a, a - tint], np.float32)
    sigma = 2.0 * (1 - t_mean) * w / 4000                      # pixels, scaled with frame width
    noise = float(rng.uniform(2, 5)) / 255

    j = cv2.GaussianBlur(img, (0, 0), sigma).astype(np.float32) / 255
    out = j * t + air * (1 - t) + rng.standard_normal(img.shape, np.float32) * noise
    return _to_uint8(out), {"t_mean": round(t_mean, 3), "t_min": round(float(t.min()), 3), "t_max": round(float(t.max()), 3),
                            "A": round(a, 3), "tint": round(tint, 3), "blur": round(sigma, 2),
                            "noise": round(noise * 255, 2)}


def _to_uint8(x):
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
