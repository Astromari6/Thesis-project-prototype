"""Stream a real EEG board into the backend using BrainFlow (https://brainflow.org).

  pip install brainflow

  # no hardware needed: BrainFlow's built-in synthetic board
  python -m scripts.brainflow_adapter --seconds 30

  # OpenBCI Cyton on a serial port (board id 0); see BrainFlow docs for other boards
  python -m scripts.brainflow_adapter --board-id 0 --serial-port COM3 --subject P01 --seconds 300

Label what the person is doing while recording (needed for the classifiers):
  curl -X POST http://127.0.0.1:8000/sessions/<id>/events -H "Content-Type: application/json" \
       -d '{"sample_index": 1000, "label": "task"}'
or add events from your own experiment script using the same endpoint.
"""
import argparse
import os
import time

import numpy as np
import requests
from brainflow.board_shim import BoardShim, BrainFlowInputParams

MAX_CHUNK = 5000   # backend limit per POST


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--board-id", type=int, default=-1, help="-1 = synthetic board")
    p.add_argument("--serial-port", default="")
    p.add_argument("--subject", default="DEVICE01")
    p.add_argument("--seconds", type=float, default=60)
    args = p.parse_args()

    http = requests.Session()
    if os.environ.get("EEG_API_KEY"):
        http.headers["X-API-Key"] = os.environ["EEG_API_KEY"]

    params = BrainFlowInputParams()
    params.serial_port = args.serial_port
    board = BoardShim(args.board_id, params)
    rows = BoardShim.get_eeg_channels(args.board_id)
    rate = BoardShim.get_sampling_rate(args.board_id)
    try:
        names = BoardShim.get_eeg_names(args.board_id)
    except Exception:
        names = []
    if len(names) != len(rows):
        names = [f"Ch{i + 1}" for i in range(len(rows))]

    sid = None
    board.prepare_session()
    board.start_stream()
    try:
        r = http.post(f"{args.url}/sessions", json={
            "subject_id": args.subject, "sample_rate": rate, "channel_names": names,
            "source": "brainflow", "device": f"brainflow board {args.board_id}", "units": "uV"})
        r.raise_for_status()
        sid = r.json()["id"]
        print(f"session {sid}: {len(rows)} channels @ {rate} Hz. Ctrl-C to stop.")
        sent, t_end = 0, time.time() + args.seconds
        while time.time() < t_end:
            time.sleep(0.25)
            data = board.get_board_data()                      # everything since the last call
            if data.shape[1] == 0:
                continue
            samples = data[rows, :].T                          # (n_samples, n_channels), already in uV
            for i in range(0, len(samples), MAX_CHUNK):
                part = samples[i:i + MAX_CHUNK]
                http.post(f"{args.url}/sessions/{sid}/chunks",
                          json={"start_sample": sent, "samples": part.tolist()}).raise_for_status()
                sent += len(part)
    except KeyboardInterrupt:
        pass
    finally:
        board.stop_stream()
        board.release_session()
        if sid:
            http.post(f"{args.url}/sessions/{sid}/end")
            print(f"stopped after {sent} samples ({sent / rate:.1f} s)")


if __name__ == "__main__":
    main()
