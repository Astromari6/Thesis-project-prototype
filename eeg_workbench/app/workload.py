"""Cognitive workload from EEG band power.

Method (research proxy, not a clinical measure):
  index      = log10( theta power over frontal channels / alpha power over parietal channels )
  score      = 0-100, the index z-scored against a baseline and squashed with a logistic
  engagement = beta / (alpha + theta)   (Pope et al. engagement index)

Frontal theta rises and parietal alpha falls as mental effort increases, so a higher index
means higher load (relative to the baseline), so compare scores within a person/session, not between strangers.
"""
import numpy as np

from . import features, service

MAX_POINTS = 3000


def _sigmoid(z):
    return 100.0 / (1.0 + np.exp(-1.5 * z))


def _band_series(arr, sr, window_s, step_s):
    win, step = max(8, int(window_s * sr)), max(1, int(step_s * sr))
    starts, parts = [], []
    for sel, w in features.iter_window_batches(arr, win, step):
        starts.append(sel)
        parts.append(features.band_powers(w, sr))
    if not starts:
        return None, None, win
    starts = np.concatenate(starts)
    bp = {b: np.concatenate([p[b] for p in parts]) for b in features.BANDS}
    return starts, bp, win


def compute(conn, sid: int, window_s: float = 4.0, step_s: float = 1.0,
            baseline_s: float | None = None) -> dict:
    sess = service.get_session(conn, sid)
    sr = sess["sample_rate"]
    step_s = max(step_s, sess["duration_s"] / MAX_POINTS)          # keep the payload small
    arr = service.read_array(conn, sid)
    starts, bp, win = _band_series(arr, sr, window_s, step_s)
    if starts is None:
        raise service.Invalid(f"session is shorter than the {window_s}s window")

    front, pari = features.pick_regions(sess["channel_names"])
    eps = 1e-12
    theta_f = bp["theta"][:, front].mean(1)
    alpha_p = bp["alpha"][:, pari].mean(1)
    index = np.log10((theta_f + eps) / (alpha_p + eps))
    engagement = bp["beta"].mean(1) / (bp["alpha"].mean(1) + bp["theta"].mean(1) + eps)

    t = (starts + win / 2) / sr                                    # window centre, seconds
    valid = np.isfinite(index)
    base = valid & (t <= baseline_s) if baseline_s else valid
    if base.sum() < 2:
        base = valid
    mu, sd = index[base].mean(), index[base].std()
    z = (index - mu) / (sd if sd > 1e-9 else 1.0)
    score = _sigmoid(z)

    events = [e for e in service.list_events(conn, sid) if e["duration_samples"] > 0]
    labels = np.full(len(t), "", dtype=object)
    for e in events:
        lo, hi = e["sample_index"] / sr, (e["sample_index"] + e["duration_samples"]) / sr
        labels[(t >= lo) & (t < hi)] = e["label"]
    by_label = {}
    for lab in sorted(set(labels) - {""}):
        m = (labels == lab) & valid
        if m.any():
            by_label[lab] = {"windows": int(m.sum()), "mean_index": float(index[m].mean()),
                             "mean_score": float(score[m].mean())}

    def f(x):
        return None if not np.isfinite(x) else round(float(x), 4)

    return {
        "session_id": sid, "window_s": window_s, "step_s": round(step_s, 3),
        "frontal_channels": [sess["channel_names"][i] for i in front],
        "parietal_channels": [sess["channel_names"][i] for i in pari],
        "points": [{"t": round(float(t[i]), 2), "index": f(index[i]), "score": f(score[i]),
                    "engagement": f(engagement[i]), "label": labels[i] or None}
                   for i in range(len(t))],
        "summary": {"mean_index": f(index[valid].mean()), "mean_score": f(score[valid].mean()),
                    "high_load_fraction": f((score[valid] > 70).mean()),
                    "baseline_mean": f(mu), "baseline_std": f(sd)},
        "by_label": by_label,
        "events": events,
    }
