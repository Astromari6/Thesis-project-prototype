"""Band power features from windows of EEG."""
import re

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import welch

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
FEATURE_SETS = {
    "log_power": "Log band power (5 bands x channels)",
    "relative": "Relative band power (band / total)",
    "ratios": "Band ratios (theta/alpha, beta/alpha, beta/(alpha+theta))",
}


def norm_name(name: str) -> str:
    """'EEG Fp1-LE' / 'Fp1.' / 'fp1' -> 'FP1' so channels can be matched across datasets."""
    n = re.sub(r"^EEG[\s_-]*", "", name.strip(), flags=re.I)
    n = n.split("-")[0].replace(".", "").replace(" ", "")
    return n.upper()


def is_frontal(name: str) -> bool:
    return re.fullmatch(r"(FP|AF|F)(Z|\d+)", norm_name(name)) is not None


def is_parietal(name: str) -> bool:
    return re.fullmatch(r"(P|PO)(Z|\d+)", norm_name(name)) is not None


def pick_regions(names):
    """Indices of frontal and parietal channels (falls back to all channels)."""
    front = [i for i, n in enumerate(names) if is_frontal(n)]
    pari = [i for i, n in enumerate(names) if is_parietal(n)]
    allc = list(range(len(names)))
    return front or allc, pari or allc


def iter_window_batches(arr: np.ndarray, win: int, step: int, batch: int = 256):
    """Yield (start_indices, windows[b, C, win]) over arr[N, C] without building every window."""
    if arr.shape[0] < win:
        return
    view = sliding_window_view(arr, win, axis=0)           # (N-win+1, C, win)
    starts = np.arange(0, arr.shape[0] - win + 1, step)
    for i in range(0, len(starts), batch):
        sel = starts[i:i + batch]
        yield sel, np.array(view[sel])


def band_powers(windows: np.ndarray, sr: float) -> dict:
    """windows (b, C, n) -> {band: (b, C)} absolute power; NaN where a window had gaps."""
    ok = np.isfinite(windows).all(axis=(1, 2))
    clean = np.nan_to_num(windows)
    nper = int(min(windows.shape[-1], max(8, sr * 2)))
    f, psd = welch(clean, fs=sr, nperseg=nper, axis=-1)
    df = f[1] - f[0]
    out = {}
    for band, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        p = psd[..., m].sum(-1) * df if m.any() else np.zeros(psd.shape[:2])
        p = p.astype(float)
        p[~ok] = np.nan
        out[band] = p
    return out


def feature_matrix(bp: dict, feature_set: str = "log_power") -> np.ndarray:
    eps = 1e-12
    if feature_set == "log_power":
        return np.concatenate([np.log10(bp[b] + eps) for b in BANDS], axis=1)
    if feature_set == "relative":
        total = sum(bp[b] for b in BANDS) + eps
        return np.concatenate([bp[b] / total for b in BANDS], axis=1)
    if feature_set == "ratios":
        a, t, b = bp["alpha"] + eps, bp["theta"] + eps, bp["beta"] + eps
        return np.concatenate([np.log10(t / a), np.log10(b / a), np.log10(b / (a + t))], axis=1)
    raise ValueError(f"unknown feature set {feature_set}")
