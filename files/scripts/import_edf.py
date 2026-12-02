"""Import a public EEG recording (EDF) straight into the database.

Examples:
  # PhysioNet EEG Motor Movement/Imagery: subject 1, run 4 (left/right fist imagery)
  python -m scripts.import_edf --eegbci 1 4

  # any EDF file you already have
  python -m scripts.import_edf --path my_recording.edf --subject S001
"""
import argparse
from pathlib import Path

from app import db, service


def load_raw(args):
    import mne  # imported lazily so the server doesn't need it

    if args.eegbci:
        subject, run = args.eegbci
        from mne.datasets import eegbci
        path = eegbci.load_data(subject, [run], path=str(Path("data/mne")))[0]
        raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
        eegbci.standardize(raw)    # "Fc5." -> "FC5"
        return raw, f"S{subject:03d}", "physionet-eegmmidb", f"EEGMMIDB subject {subject} run {run}"
    raw = mne.io.read_raw_edf(args.path, preload=True, verbose="ERROR")
    return raw, args.subject, "edf-file", f"Imported from {args.path}"


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--eegbci", nargs=2, type=int, metavar=("SUBJECT", "RUN"))
    g.add_argument("--path")
    p.add_argument("--subject", default="unknown")
    args = p.parse_args()

    raw, subject, source, notes = load_raw(args)
    sfreq = raw.info["sfreq"]
    data = raw.get_data().T * 1e6          # (n_samples, n_channels); MNE stores volts -> uV
    chunk = int(sfreq)                     # ~1 second per row

    db.init_db()
    with db.connection() as conn:
        sid = service.create_session(
            conn, subject_id=subject, sample_rate=sfreq, channel_names=raw.ch_names,
            source=source, units="uV", notes=notes)
        for start in range(0, data.shape[0], chunk):
            service.insert_chunk(conn, sid, start, data[start:start + chunk])
        for a in raw.annotations:
            service.add_event(conn, sid, int(round(a["onset"] * sfreq)), a["description"],
                              int(round(a["duration"] * sfreq)))
        service.end_session(conn, sid)
        s = service.get_session(conn, sid)
    print(f"Imported session {sid}: {s['n_channels']} ch @ {sfreq} Hz, {s['duration_s']:.1f} s")


if __name__ == "__main__":
    main()
