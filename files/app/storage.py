"""Packing of sample blocks into BLOBs. float32 is plenty for EEG (24-bit ADCs)."""
import numpy as np


def pack(samples: np.ndarray) -> bytes:
    return np.ascontiguousarray(samples, dtype="<f4").tobytes()


def unpack(blob: bytes, n_samples: int, n_channels: int) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4").reshape(n_samples, n_channels)
