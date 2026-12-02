"""Load recordings from files / public datasets into the database."""
from pathlib import Path

from . import config, service


def import_raw(conn, raw, *, subject_id, source, notes=None, label=None) -> int:
    """Store an MNE Raw object as a session. `label` adds one event spanning the whole
    recording (e.g. 'rest' / 'arithmetic' for datasets that use one file per condition)."""
    sfreq = float(raw.info["sfreq"])
    data = raw.get_data().T * 1e6                      # MNE stores volts -> microvolts
    sid = service.create_session(conn, subject_id=subject_id, sample_rate=sfreq,
                                 channel_names=raw.ch_names, source=source, units="uV", notes=notes)
    chunk = max(1, int(sfreq))                         # ~1 second per row
    for start in range(0, data.shape[0], chunk):
        service.insert_chunk(conn, sid, start, data[start:start + chunk])
    for a in raw.annotations:
        service.add_event(conn, sid, int(round(a["onset"] * sfreq)), str(a["description"]),
                          int(round(a["duration"] * sfreq)))
    if label:
        service.add_event(conn, sid, 0, label, data.shape[0])
    service.end_session(conn, sid)
    return sid


def read_edf(path: str):
    import mne   # lazy: only needed for imports
    ext = Path(path).suffix.lower()
    reader = mne.io.read_raw_bdf if ext == ".bdf" else mne.io.read_raw_edf
    return reader(path, preload=True, verbose="ERROR")


def import_physionet_eegmmidb(conn, subject: int, run: int, cache_dir=None) -> int:
    """PhysioNet EEG Motor Movement/Imagery. Runs 4, 8, 12 = left/right fist imagery."""
    import mne
    from mne.datasets import eegbci
    cache_dir = cache_dir or (Path(config.DB_PATH).parent / "mne")   # next to the database
    path = eegbci.load_data(subject, [run], path=str(cache_dir))[0]
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    eegbci.standardize(raw)                            # "Fc5." -> "FC5"
    return import_raw(conn, raw, subject_id=f"S{subject:03d}", source="physionet-eegmmidb",
                      notes=f"EEGMMIDB subject {subject} run {run}")


def generate_demo(conn, minutes: float = 3.0, block_s: float = 20.0, seed=None, rate: float = 250.0) -> int:
    """Synthetic rest/load recording with matching events (see app/synth.py)."""
    import numpy as np
    from . import synth
    rng = np.random.default_rng(seed)
    n_total = int(minutes * 60 * rate)
    block_len = int(block_s * rate)
    sid = service.create_session(
        conn, subject_id="DEMO", sample_rate=rate, channel_names=synth.DEMO_CHANNELS,
        source="synthetic", device="demo generator",
        notes=f"synthetic: alternating rest/load every {block_s:g}s (not real EEG)")
    chunk = int(rate)
    for start in range(0, n_total, chunk):
        n = min(chunk, n_total - start)
        service.insert_chunk(conn, sid, start, synth.synth_block(rng, start, n, rate, synth.DEMO_CHANNELS, block_s))
    for b in range(0, -(-n_total // block_len)):
        service.add_event(conn, sid, b * block_len, synth.STATES[b % 2], min(block_len, n_total - b * block_len))
    service.end_session(conn, sid)
    return sid
