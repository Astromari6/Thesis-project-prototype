"""Import a public EEG recording (EDF/BDF) straight into the database.

  python -m scripts.import_edf --eegbci 1 4                       # PhysioNet motor imagery
  python -m scripts.import_edf --path rest.edf --subject S01 --label rest
  python -m scripts.import_edf --path task.edf --subject S01 --label arithmetic
"""
import argparse

from app import db, importers, service


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--eegbci", nargs=2, type=int, metavar=("SUBJECT", "RUN"))
    g.add_argument("--path")
    p.add_argument("--subject", default="unknown")
    p.add_argument("--label", help="tag the whole recording with this event label")
    args = p.parse_args()

    db.init_db()
    with db.connection() as conn:
        if args.eegbci:
            sid = importers.import_physionet_eegmmidb(conn, *args.eegbci)
        else:
            raw = importers.read_edf(args.path)
            sid = importers.import_raw(conn, raw, subject_id=args.subject, source="edf-file",
                                       notes=f"Imported from {args.path}", label=args.label)
        s = service.get_session(conn, sid)
    print(f"Imported session {sid}: {s['n_channels']} ch @ {s['sample_rate']} Hz, {s['duration_s']:.1f} s")


if __name__ == "__main__":
    main()
