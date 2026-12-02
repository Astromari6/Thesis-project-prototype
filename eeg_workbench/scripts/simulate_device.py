"""Pretend to be an EEG headset: create a session, then POST 0.25 s chunks in real time.

The signal alternates rest / load every --block seconds (see app/synth.py) and the script
posts matching events, so you can try the classifiers and the workload view on it.
A real device adapter (scripts/brainflow_adapter.py) does exactly this with real samples.
"""
import argparse
import os
import time

import numpy as np
import requests

from app import synth


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--rate", type=float, default=250)
    p.add_argument("--block", type=float, default=20, help="seconds per rest/load block")
    args = p.parse_args()

    http = requests.Session()
    if os.environ.get("EEG_API_KEY"):
        http.headers["X-API-Key"] = os.environ["EEG_API_KEY"]

    names = synth.DEMO_CHANNELS
    r = http.post(f"{args.url}/sessions", json={
        "subject_id": "SIM001", "sample_rate": args.rate, "channel_names": names,
        "source": "simulator", "device": "sim-8ch", "units": "uV"})
    r.raise_for_status()
    sid = r.json()["id"]
    print("session", sid, "- open the web app and pick it (Live mode)")

    rng = np.random.default_rng()
    chunk_n = int(args.rate / 4)
    block_len = int(args.block * args.rate)
    start, t0 = 0, time.time()
    while start < args.seconds * args.rate:
        if start % block_len < chunk_n:                      # a new block begins in this chunk
            b = start // block_len
            http.post(f"{args.url}/sessions/{sid}/events",
                      json={"sample_index": b * block_len, "label": synth.STATES[b % 2],
                            "duration_samples": block_len}).raise_for_status()
        samples = synth.synth_block(rng, start, chunk_n, args.rate, names, args.block)
        http.post(f"{args.url}/sessions/{sid}/chunks",
                  json={"start_sample": start, "samples": samples.tolist()}).raise_for_status()
        start += chunk_n
        time.sleep(max(0, t0 + start / args.rate - time.time()))   # stay real-time
    http.post(f"{args.url}/sessions/{sid}/end")
    print("done")


if __name__ == "__main__":
    main()
