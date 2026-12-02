"""Synthetic EEG with two mental states, so the whole pipeline can be demoed without hardware.

  rest: strong 10 Hz alpha (esp. parietal), weak 6 Hz theta
  load: weak alpha, strong 6 Hz theta (esp. frontal)

This mimics the textbook pattern behind theta/alpha workload, it only exercises the code path.
"""
import numpy as np

from .features import is_frontal, is_parietal

DEMO_CHANNELS = ["Fp1", "Fp2", "Fz", "Cz", "Pz", "P3", "P4", "O1"]
STATES = ("rest", "load")


def state_index(samples: np.ndarray, sr: float, block_s: float) -> np.ndarray:
    """0 = rest, 1 = load, alternating every block_s seconds, starting with rest."""
    return ((samples // int(block_s * sr)) % 2).astype(int)


def synth_block(rng, start: int, n: int, sr: float, names, block_s: float = 20.0) -> np.ndarray:
    idx = start + np.arange(n)
    t = idx / sr
    st = state_index(idx, sr, block_s)
    jitter = rng.uniform(0.7, 1.3)                         # varies chunk to chunk
    # How strongly each "load" block shows the effect (0.25-1.0): weak blocks look a lot like rest,
    # so the classifiers cannot reach 100% and the comparison is informative.
    h = (np.sin((idx // int(block_s * sr)) * 12.9898) * 43758.5453) % 1.0
    strength = 0.25 + 0.75 * h
    out = rng.normal(0, 6.0, (n, len(names)))              # broadband noise
    for c, name in enumerate(names):
        a_rest, a_load, t_rest, t_load = 12.0, 4.5, 3.5, 11.0
        if is_parietal(name):
            a_rest *= 1.5
        if is_frontal(name):
            t_load *= 1.4
        alpha = np.where(st == 0, a_rest, a_rest + (a_load - a_rest) * strength) * jitter
        theta = np.where(st == 0, t_rest, t_rest + (t_load - t_rest) * strength) * jitter
        am = 1 + 0.3 * np.sin(2 * np.pi * 0.3 * t + c)     # slow amplitude wobble
        out[:, c] += am * (alpha * np.sin(2 * np.pi * 10 * t + c)
                           + theta * np.sin(2 * np.pi * 6 * t + 2 * c)
                           + 2.0 * np.sin(2 * np.pi * 20 * t + 3 * c))
    return out.astype(np.float32)
